using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Core.Models.State;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// The node must not act on what it doesn't know: no answer from libvirt is not a
/// stopped VM, VMs that are not loaded yet are not missing, and a VM that could not
/// be stopped is not deleted.
/// </summary>
public sealed class UnknownVmStateTests : IAsyncLifetime
{
    private const string Vm = "0b8a4cdc-8232-4965-8fd7-dcc000000001";
    private static readonly CommandResult TimedOut =
        new() { ExitCode = -1, StandardError = "Command timed out after 30s" };

    private readonly string _storage = Directory.CreateTempSubdirectory("unknown-state-").FullName;
    private readonly Mock<ICommandExecutor> _commands = new();
    private readonly VmRepository _repository;
    private readonly LibvirtVmManager _manager;
    private CommandResult _domstate = new() { StandardOutput = "running\n" };
    private CommandResult _destroy = new();
    private CommandResult _dominfo = new();
    private CommandResult _shutdown = new();

    private string VmDir => Path.Combine(_storage, Vm);

    public UnknownVmStateTests()
    {
        _commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string arguments, CancellationToken _) => arguments.Split(' ')[0] switch
            {
                "list" => new CommandResult { StandardOutput = Vm + "\n" },
                "domstate" => _domstate,
                "destroy" => _destroy,
                "dominfo" => _dominfo,
                "shutdown" => _shutdown,
                "-br" => new CommandResult { StandardOutput = "wg-relay   UNKNOWN  <UP>\nwg-user-0xE5fa5  UNKNOWN  <UP>\n" },
                _ => new CommandResult(),
            });

        _repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        _manager = new LibvirtVmManager(
            _commands.Object, Mock.Of<IImageManager>(), Mock.Of<ICloudInitCleaner>(),
            Options.Create(new LibvirtVmManagerOptions
            {
                VmStoragePath = _storage,
                ImageCachePath = Path.Combine(_storage, "images"),
            }),
            _repository, Mock.Of<INodeStateService>(),
            Mock.Of<IObligationStateService>(), new Lazy<IOrchestratorClient>(Mock.Of<IOrchestratorClient>),
            new GpuProxyService(_commands.Object, Mock.Of<IResourceDiscoveryService>(), NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 16),
            NullLogger<LibvirtVmManager>.Instance);
    }

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(VmDir);
        await _repository.SaveVmAsync(new VmInstance
        {
            VmId = Vm,
            Name = "dht",
            Spec = new VmSpec { Id = Vm, Name = "dht", Role = VmRole.Dht, Category = VmCategory.System, IpAddress = "127.0.0.9" },
            Status = VmStatus.Running,
        });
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
    public void What_earlier_versions_left_in_the_way_of_customers_VMs_is_removed_at_the_start()
    {
        _commands.Verify(c => c.ExecuteAsync("ip", "link delete wg-user-0xE5fa5", It.IsAny<CancellationToken>()), Times.Once);
        _commands.Verify(c => c.ExecuteAsync("ip", It.Is<string>(a => a.Contains("delete") && a.Contains("wg-relay")), It.IsAny<CancellationToken>()), Times.Never);
    }

    [Theory]
    [InlineData(-1, "")]          // timed out, or libvirt is restarting
    [InlineData(0, "no state\n")]
    public async Task Without_an_answer_the_last_known_state_stays(int exitCode, string answer)
    {
        _domstate = new CommandResult { ExitCode = exitCode, StandardOutput = answer };
        await _manager.ReconcileAllWithLibvirtAsync();
        Assert.Equal(VmStatus.Running, _manager.GetAllVms().Single().Status);
    }

    [Fact]
    public async Task A_VM_that_is_shut_off_counts_as_stopped()
    {
        _domstate = new CommandResult { StandardOutput = "shut off\n" };
        await _manager.ReconcileAllWithLibvirtAsync();
        Assert.Equal(VmStatus.Stopped, _manager.GetAllVms().Single().Status);
    }

    [Fact]
    public async Task A_VM_that_runs_already_is_rebooted_even_when_the_last_known_state_is_behind()
    {
        Assert.True((await _manager.RestartVmAsync(Vm)).Success); // now tracked as Provisioning
        _commands.Setup(c => c.ExecuteAsync("virsh", $"start {Vm}", It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 1, StandardError = "error: Domain is already active" });
        Assert.True((await _manager.RestartVmAsync(Vm)).Success);
        _commands.Verify(c => c.ExecuteAsync("virsh", $"reboot {Vm}", It.IsAny<CancellationToken>()), Times.Exactly(2));
    }

    [Fact]
    public async Task The_boot_id_comes_from_inside_the_VM_or_not_at_all()
    {
        CommandResult Answer(string arguments) => new()
        {
            StandardOutput = arguments.Contains("guest-file-open") ? "{\"return\":1000}\n"
                : arguments.Contains("guest-file-read") ? "{\"return\":{\"count\":5,\"buf-b64\":\"YWItMQo=\",\"eof\":true}}\n"
                : "{\"return\":{}}\n"
        };
        var guest = _commands.Setup(c => c.ExecuteAsync(
            "virsh", It.Is<string>(a => a.StartsWith("qemu-agent-command")), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()));
        guest.ReturnsAsync((string _, string arguments, TimeSpan _, CancellationToken _) => Answer(arguments));
        Assert.Equal("ab-1", await _manager.GetBootIdAsync(Vm));

        guest.ReturnsAsync(new CommandResult { ExitCode = 1, StandardError = "error: Guest agent is not responding" });
        Assert.Null(await _manager.GetBootIdAsync(Vm));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_VM_that_could_not_be_stopped_is_not_deleted(bool stateIsKnown)
    {
        if (!stateIsKnown) _domstate = TimedOut;
        _destroy = TimedOut;

        Assert.False((await _manager.DeleteVmAsync(Vm)).Success);
        Assert.Single(_manager.GetAllVms());
        Assert.NotNull(await _repository.LoadVmAsync(Vm));
        Assert.True(Directory.Exists(VmDir));

        _destroy = new CommandResult();
        Assert.True((await _manager.DeleteVmAsync(Vm)).Success);
        Assert.Empty(_manager.GetAllVms());
        Assert.False(Directory.Exists(VmDir));
    }

    [Theory] // what virsh really prints
    [InlineData("error: failed to get domain '" + Vm + "'\n")]
    [InlineData("error: Failed to destroy domain '" + Vm + "'\nerror: Requested operation is not valid: domain is not running\n")]
    public async Task A_VM_that_is_already_gone_can_be_deleted(string error)
    {
        _domstate = TimedOut;
        _destroy = new CommandResult { ExitCode = 1, StandardError = error };
        Assert.True((await _manager.DeleteVmAsync(Vm)).Success);
        Assert.False(Directory.Exists(VmDir));
    }

    [Fact]
    public async Task Without_an_answer_a_stop_fails_and_the_VM_is_not_forgotten()
    {
        _dominfo = _shutdown = TimedOut;
        Assert.False((await _manager.StopVmAsync(Vm)).Success);
        Assert.Equal(VmStatus.Running, _manager.GetAllVms().Single().Status);
        Assert.Equal(VmStatus.Running, (await _repository.LoadVmAsync(Vm))!.Status);

        _dominfo = _shutdown = new CommandResult();
        Assert.True((await _manager.StopVmAsync(Vm)).Success);
        Assert.Equal(VmStatus.Stopping, _manager.GetAllVms().Single().Status);
    }

    [Fact]
    public async Task Stopping_a_VM_that_libvirt_does_not_have_forgets_it()
    {
        _dominfo = new CommandResult { ExitCode = 1, StandardError = "error: failed to get domain '" + Vm + "'\n" };
        Assert.False((await _manager.StopVmAsync(Vm)).Success);
        Assert.Empty(_manager.GetAllVms());
    }

    [Fact]
    public async Task Without_an_answer_the_files_of_an_unknown_VM_are_not_deleted()
    {
        const string other = "0b8a4cdc-8232-4965-8fd7-dcc000000002";
        Directory.CreateDirectory(Path.Combine(_storage, other));
        _dominfo = _domstate = TimedOut;

        Assert.False((await _manager.DeleteVmAsync(other)).Success);
        Assert.True(Directory.Exists(Path.Combine(_storage, other)));
    }

    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 1)]
    public async Task A_missing_system_VM_is_only_created_once_the_VMs_are_loaded(bool loaded, int created)
    {
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.IsVmListComplete).Returns(loaded);
        vms.Setup(v => v.GetAllVms(null, null)).Returns([]);
        vms.Setup(v => v.GetSetAsideVms()).Returns([]);

        var duties = new Mock<IObligationStateService>();
        duties.Setup(o => o.GetObligationsAsync(It.IsAny<CancellationToken>()))
            .ReturnsAsync([new ObligationDescriptor { Role = "dht", Deps = [] }]);
        duties.Setup(o => o.GetTemplateInUseJsonAsync("dht", It.IsAny<CancellationToken>()))
            .ReturnsAsync("""{"cloudInitContent": "", "revision": 1}""");

        var pipeline = new Mock<IVmDeploymentPipeline>();
        pipeline.Setup(p => p.DeployAsync(It.IsAny<VmSpec>(), It.IsAny<IReadOnlyList<TemplateArtifact>>(),
                It.IsAny<string?>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new VmOperationResult { Success = true });

        var reality = new RealityProjection(vms.Object, NullLogger<RealityProjection>.Instance);
        var reconciler = new SystemVmReconciler(
            duties.Object, Mock.Of<ISystemVmService>(),
            new IntentComputation(reality, NullLogger<IntentComputation>.Instance), reality,
            new OutstandingCommands(NullLogger<OutstandingCommands>.Instance),
            pipeline.Object, vms.Object, _repository,
            new SystemVmUpdater(duties.Object, Mock.Of<ISystemVmService>(), vms.Object,
                Mock.Of<IArtifactCacheService>(), Mock.Of<IImageManager>(), Mock.Of<IQmpClient>(), _commands.Object,
                Options.Create(new LibvirtVmManagerOptions()), NullLogger<SystemVmUpdater>.Instance),
            new StartupRepair(), NullLogger<SystemVmReconciler>.Instance);

        await reconciler.RunCycleAsync(default);

        Assert.Equal(created, pipeline.Invocations.Count);
    }
}
