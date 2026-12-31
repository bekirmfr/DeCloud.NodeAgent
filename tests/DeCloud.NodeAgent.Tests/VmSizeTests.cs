using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Starting a VM with another size. libvirt and qemu-img are played by <see cref="Run"/>.</summary>
public sealed class VmSizeTests : IAsyncLifetime
{
    private const string VmId = "aac16611-0000-0000-0000-000000000000";
    private const long Gb = 1024L * 1024 * 1024;
    private const string Definition = """
        <domain type='kvm'>
          <name>vm</name>
          <memory unit='KiB'>1048576</memory>
          <currentMemory unit='KiB'>1048576</currentMemory>
          <vcpu placement='static'>1</vcpu>
          <cputune><shares>100</shares></cputune>
          <devices>
            <disk type='file' device='cdrom'><source file='/vm/cloud-init.iso'/><target dev='sda'/></disk>
            <disk type='file' device='disk'><source file='/vm/disk.qcow2'/><target dev='vda'/></disk>
          </devices>
        </domain>
        """;

    private readonly string _storage = Directory.CreateTempSubdirectory("vm-size-").FullName;
    private readonly List<string> _run = [];
    private string _state = "shut off", _definition = Definition;
    private long _disk = 10 * Gb;
    private bool _failsWhenBigger;
    private VmRepository _repository = null!;
    private LibvirtVmManager _manager = null!;

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(Path.Combine(_storage, VmId));
        var commands = new Mock<ICommandExecutor>();
        commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) => Run(command, arguments));
        _repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        await _repository.SaveVmAsync(new VmInstance
        {
            VmId = VmId, Status = VmStatus.Stopped,
            Spec = new VmSpec { Id = VmId, Name = "vm", VirtualCpuCores = 1, MemoryBytes = Gb, DiskBytes = 10 * Gb, ComputePointCost = 4 }
        });
        _manager = new LibvirtVmManager(
            commands.Object, Mock.Of<IImageManager>(), Mock.Of<ICloudInitCleaner>(),
            Options.Create(new LibvirtVmManagerOptions
            {
                VmStoragePath = _storage,
                ImageCachePath = Path.Combine(_storage, "images"),
                ReconcileOnStartup = false,
            }),
            _repository, 
            Mock.Of<INodeStateService>(n => n.PerformanceEvaluation == new NodePerformanceEvaluation { TotalComputePoints = 40 }),
            Mock.Of<IObligationStateService>(), new Lazy<IOrchestratorClient>(Mock.Of<IOrchestratorClient>),
            new GpuProxyService(commands.Object, Mock.Of<IResourceDiscoveryService>(), NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 40),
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

    private CommandResult Run(string command, string arguments)
    {
        _run.Add(arguments);
        if (arguments == $"domstate {VmId}") return new CommandResult { StandardOutput = _state + "\n" };
        if (arguments.StartsWith("dumpxml")) return new CommandResult { StandardOutput = _definition };
        if (arguments.StartsWith("info")) return new CommandResult { StandardOutput = $$"""{"virtual-size": {{_disk}}}""" };
        if (arguments.StartsWith("resize")) _disk = long.Parse(arguments.Split(' ')[^1]);
        if (arguments.StartsWith("define")) _definition = File.ReadAllText(arguments.Split(' ')[1]);
        if (arguments == $"start {VmId}" && _failsWhenBigger && _definition != Definition)
            return new CommandResult { ExitCode = 1, StandardError = "cannot allocate memory" };
        return new CommandResult();
    }

    private static VmSize Bigger => new() { VirtualCpuCores = 2, MemoryBytes = 3 * Gb, DiskBytes = 20 * Gb, ComputePointCost = 8 };

    [Fact]
    public async Task AStoppedVm_StartsWithItsNewSize()
    {
        Assert.True((await _manager.StartVmAsync(VmId, Bigger)).Success);

        Assert.Contains($"resize -f qcow2 \"/vm/disk.qcow2\" {20 * Gb}", _run);
        Assert.Contains($"<memory unit=\"bytes\">{3 * Gb}</memory>", _definition);
        Assert.Contains("<vcpu placement=\"static\">2</vcpu>", _definition);
        Assert.Contains("<shares>2000</shares>", _definition); // 8 of the node's 40 points
        Assert.DoesNotContain("currentMemory", _definition);
        Assert.Contains("<total_bytes_sec>52428800</total_bytes_sec>", _definition); // at most half of the 100 MB/s
        Assert.Contains("<total_iops_sec>500</total_iops_sec>", _definition);
        var stored = (await _repository.LoadVmAsync(VmId))!.Spec;
        Assert.Equal((2, 3 * Gb, 20 * Gb, 8), (stored.VirtualCpuCores, stored.MemoryBytes, stored.DiskBytes, stored.ComputePointCost));
    }

    [Fact]
    public async Task AVmThatDoesNotStart_HasItsOldSizeAgain()
    {
        _failsWhenBigger = true;

        var result = await _manager.StartVmAsync(VmId, Bigger);

        Assert.False(result.Success);
        Assert.Equal("cannot allocate memory", result.ErrorMessage);
        Assert.Equal(10 * Gb, _disk);
        Assert.Equal(Definition, _definition);
        var stored = (await _repository.LoadVmAsync(VmId))!.Spec;
        Assert.Equal((1, Gb, 10 * Gb, 4), (stored.VirtualCpuCores, stored.MemoryBytes, stored.DiskBytes, stored.ComputePointCost));
        Assert.True((await _manager.StartVmAsync(VmId)).Success);
    }

    [Fact]
    public async Task ARunningVmOrASmallerDisk_IsRefusedAndNothingChanges()
    {
        Assert.False((await _manager.StartVmAsync(VmId, Bigger with { DiskBytes = 5 * Gb })).Success);
        _state = "running";
        Assert.False((await _manager.StartVmAsync(VmId, Bigger)).Success);

        Assert.Equal(10 * Gb, _disk);
        Assert.Equal(Definition, _definition);
        Assert.DoesNotContain($"start {VmId}", _run);
    }
}
