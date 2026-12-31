using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Enums;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>During a copy round the VM's newest writes are not on its disk yet.</summary>
public sealed class CopyRoundTests : IAsyncLifetime
{
    private const string VmId = "aac16611-0000-0000-0000-000000000000";
    private readonly string _storage = Directory.CreateTempSubdirectory("copy-round-").FullName;
    private readonly List<string> _run = [];
    private VmRepository _repository = null!;
    private LibvirtVmManager _manager = null!;

    public async Task InitializeAsync()
    {
        var commands = new Mock<ICommandExecutor>();
        commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string arguments, CancellationToken _) =>
            {
                _run.Add(arguments);
                return new CommandResult();
            });
        _repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        await _repository.SaveVmAsync(new VmInstance
        {
            VmId = VmId, Status = VmStatus.Running, Spec = new VmSpec { Id = VmId, Name = "vm" }
        });
        _manager = new LibvirtVmManager(
            commands.Object, Mock.Of<IImageManager>(), Mock.Of<ICloudInitCleaner>(),
            Options.Create(new LibvirtVmManagerOptions
            {
                VmStoragePath = _storage,
                ImageCachePath = Path.Combine(_storage, "images"),
                ReconcileOnStartup = false,
            }),
            _repository, Mock.Of<INodeStateService>(), Mock.Of<IObligationStateService>(), new Lazy<IOrchestratorClient>(Mock.Of<IOrchestratorClient>),
            new GpuProxyService(commands.Object, Mock.Of<IResourceDiscoveryService>(), NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 16),
            NullLogger<LibvirtVmManager>.Instance);
        await _manager.InitializeAsync();
    }

    public Task DisposeAsync()
    {
        _repository.Dispose();
        SqliteConnection.ClearAllPools();
        Directory.Delete(_storage, recursive: true);
        return Task.CompletedTask;
    }

    [Fact]
    public async Task NormalStop_EndsTheRoundBeforeTheVmIsShutDown()
    {
        var round = _manager.BeginCopyRound(VmId, default)!;

        var stop = _manager.StopVmAsync(VmId);

        Assert.True(round.Token.WaitHandle.WaitOne(TimeSpan.FromSeconds(10)));
        await Task.Delay(100);
        Assert.False(stop.IsCompleted);
        Assert.DoesNotContain($"shutdown {VmId}", _run);

        round.Dispose(); // the overlay is merged
        Assert.True((await stop.WaitAsync(TimeSpan.FromSeconds(10))).Success);
        Assert.Contains($"shutdown {VmId}", _run);
        Assert.Null(_manager.BeginCopyRound(VmId, default)); // none while the VM shuts down
    }

    [Fact]
    public async Task NormalStop_AfterTheRoundIsOver_DoesNotWait()
    {
        _manager.BeginCopyRound(VmId, default)!.Dispose();

        await _manager.StopVmAsync(VmId).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.Contains($"shutdown {VmId}", _run);
    }

    /// <summary>The disk of a VM that is shut down is read where it is.</summary>
    [Fact]
    public async Task Start_EndsTheRoundOfAStoppedVmFirst()
    {
        Assert.Null(_manager.BeginCopyRound(VmId, default, stopped: true)); // it runs
        await _manager.StopVmAsync(VmId, force: true);
        var round = _manager.BeginCopyRound(VmId, default, stopped: true)!;

        var start = _manager.StartVmAsync(VmId);

        Assert.True(round.Token.WaitHandle.WaitOne(TimeSpan.FromSeconds(10)));
        await Task.Delay(100);
        Assert.False(start.IsCompleted);
        Assert.DoesNotContain($"start {VmId}", _run);
        round.Dispose();
        Assert.True((await start.WaitAsync(TimeSpan.FromSeconds(10))).Success);
        Assert.Null(_manager.BeginCopyRound(VmId, default, stopped: true));
    }

    /// <summary>A round and an export both freeze the disk, so they take turns. Other VMs don't wait.</summary>
    [Fact]
    public async Task TwoRoundsOfOneVm_TakeTurns()
    {
        var round = _manager.BeginCopyRound(VmId, default)!;
        Assert.Null(_manager.BeginCopyRound(VmId, default));

        var next = _manager.NextCopyRoundAsync(VmId, stopped: false, default);
        Assert.False(next.IsCompleted);

        round.Dispose();
        using (Assert.IsType<CopyRound>(await next.WaitAsync(TimeSpan.FromSeconds(10))))
            Assert.Null(_manager.BeginCopyRound(VmId, default));
        Assert.Null(await _manager.NextCopyRoundAsync(VmId, stopped: true, default)); // it runs
    }

    [Fact]
    public async Task ForcedStop_DoesNotWait()
    {
        using var round = _manager.BeginCopyRound(VmId, default)!;

        await _manager.StopVmAsync(VmId, force: true).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.Contains($"destroy {VmId}", _run);
    }

    /// <summary>
    /// A round can be cut short while the guest is asked to freeze. It may have frozen all
    /// the same, and a frozen guest can't even shut down.
    /// </summary>
    [Fact]
    public async Task FreezeWithoutAnAnswer_IsStillThawed()
    {
        var qmp = new Mock<IQmpClient>();
        qmp.Setup(q => q.GuestAgentPingAsync(VmId, It.IsAny<CancellationToken>())).ReturnsAsync(true);
        qmp.Setup(q => q.FsFreezeAsync(VmId, It.IsAny<CancellationToken>())).ThrowsAsync(new InvalidOperationException("timed out"));
        var freezer = new VmDiskFreezer(
            Mock.Of<ICommandExecutor>(), qmp.Object, Options.Create(new LibvirtVmManagerOptions()), VmDiskLimitsTests.Limits(_storage, 16), NullLogger<VmDiskFreezer>.Instance);

        await freezer.RunUnderGuestFreezeAsync(VmId, () => Task.FromResult(0), default);

        qmp.Verify(q => q.FsThawAsync(VmId, CancellationToken.None), Times.Once);
    }
}
