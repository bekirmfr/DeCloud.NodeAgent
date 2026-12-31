using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>qemu-img and virsh are played by <see cref="Run"/>.</summary>
public sealed class VmDiskLimitsTests : IDisposable
{
    private const long Mb = 1024 * 1024;
    private static readonly DiskSpeed Fast = new(400 * Mb, 20000, false, DateTime.UtcNow);

    private readonly string _storage = Directory.CreateTempSubdirectory("disk-limits-").FullName;
    private readonly List<string> _run = [];
    private readonly Queue<CommandResult> _tests = new();
    private long _free = 100L << 30;
    private DiskLimit _defined = DiskLimit.Least;

    private string TestFile => Path.Combine(_storage, "disk-test.raw");

    public void Dispose() => Directory.Delete(_storage, recursive: true);

    /// <summary>The limits of a node whose disk did 100 MB/s and 1,000 operations.</summary>
    internal static VmDiskLimits Limits(string storage, int nodePoints) =>
        Create(storage, nodePoints, new DiskSpeed(100 * Mb, 1000, false, DateTime.UtcNow), Mock.Of<ICommandExecutor>(), Mock.Of<IResourceDiscoveryService>());

    private static VmDiskLimits Create(string storage, int nodePoints, DiskSpeed? speed, ICommandExecutor commands, IResourceDiscoveryService resources)
    {
        if (speed != null) File.WriteAllText(Path.Combine(storage, "disk-speed.json"), JsonSerializer.Serialize(speed));
        return new VmDiskLimits(
            commands,
            Mock.Of<INodeStateService>(n => n.PerformanceEvaluation == new NodePerformanceEvaluation { TotalComputePoints = nodePoints }),
            resources,
            Options.Create(new LibvirtVmManagerOptions { VmStoragePath = storage }),
            NullLogger<VmDiskLimits>.Instance) { LookBefore = TimeSpan.FromMilliseconds(300), Disks = Path.Combine(storage, "sys") };
    }

    private VmDiskLimits Create(DiskSpeed? speed = null)
    {
        var commands = new Mock<ICommandExecutor>();
        commands.Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) => Run(command, arguments));
        commands.Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, TimeSpan _, CancellationToken _) => Run(command, arguments));
        var resources = new Mock<IResourceDiscoveryService>();
        resources.Setup(r => r.GetFreeDiskBytes(_storage)).Returns(() => _free);
        return Create(_storage, 100, speed, commands.Object, resources.Object);
    }

    private CommandResult Run(string command, string arguments)
    {
        _run.Add($"{command} {arguments}");
        if (command == "qemu-img") File.WriteAllText(TestFile, "");
        if (command == "timeout") return _tests.Dequeue();
        if (arguments.EndsWith("vda --config") && !arguments.Contains("--total"))
            return new CommandResult { StandardOutput = $"total_bytes_sec: {_defined.BytesPerSecond}\nread_bytes_sec : 0\ntotal_iops_sec : {_defined.OperationsPerSecond}\ntotal_bytes_sec_max: 7\n" };
        if (arguments == "domstate off") return new CommandResult { StandardOutput = "shut off\n" };
        if (arguments == "domstate gone") return new CommandResult { ExitCode = 1, StandardError = "no domain" };
        return new CommandResult { StandardOutput = "running\n" };
    }

    private static CommandResult Took(string seconds) => new() { StandardOutput = $"Sending 192 write requests\nRun completed in {seconds} seconds.\n" };

    [Theory]
    [InlineData(5, 80, 4000)]    // 4 times its 5%
    [InlineData(12, 192, 9600)]
    [InlineData(13, 200, 10000)] // never more than half
    [InlineData(100, 200, 10000)]
    [InlineData(1, 20, 800)]     // 16 MB/s would be too little to use a VM
    [InlineData(0, 20, 500)]
    public void AVmsPartOfTheDisk_FollowsItsPoints(int points, long mbPerSecond, long operations) =>
        Assert.Equal(new DiskLimit(mbPerSecond * Mb, operations), DiskLimit.For(points, 100, Fast));

    [Fact]
    public void SystemVms_AndADiskNobodyMeasured_HaveNoLimit()
    {
        Assert.Null(Create().For(VmCategory.Tenant, 10));
        Assert.Null(Create(Fast).For(VmCategory.System, 10));
        Assert.NotNull(Create().For(VmCategory.Tenant, 10)); // from the file, as after a restart
    }

    [Fact]
    public async Task TheResult_IsKept_AndTheTestFileIsNot()
    {
        _tests.Enqueue(Took("0.500"));
        _tests.Enqueue(Took("0.250"));

        var speed = await Create().MeasureAsync(default);

        Assert.Equal((384 * Mb, 32768), (speed!.BytesPerSecond, speed.OperationsPerSecond));
        Assert.Equal(speed, Create().Speed);
        Assert.False(File.Exists(TestFile));
    }

    /// <summary>Nobody has to wait for that: the kernel writes what a VM wrote before.</summary>
    [Theory]
    [InlineData("sda", 3000, true)]
    [InlineData("sda", 0, false)]
    [InlineData("loop0", 3000, false)] // a file, not a disk
    public async Task ADiskThatWorkedBeforeTheTest_WasBusy(string name, long worked, bool busy)
    {
        var disk = Directory.CreateDirectory(Path.Combine(_storage, "sys", name)).FullName;
        void Worked(long ms) => File.WriteAllText(Path.Combine(disk, "stat"), $"   91  7 8 9  1 2 3 4  0 {ms} 77 0 0 0 0\n");
        Worked(5000);
        _tests.Enqueue(Took("0.500"));
        _tests.Enqueue(Took("0.250"));

        var test = Create().MeasureAsync(default); // has read the first number when it returns
        Worked(5000 + worked);

        Assert.Equal(busy, (await test)!.WasBusy);
    }

    [Fact]
    public async Task ADiskSlowerThanThePatience_IsMeasuredAsSlow()
    {
        _tests.Enqueue(new CommandResult { ExitCode = 124 });
        _tests.Enqueue(new CommandResult { ExitCode = 124 });

        await Create().MeasureAsync(default);

        Assert.Equal(DiskLimit.Least, Create().For(VmCategory.Tenant, 50));
    }

    [Fact]
    public async Task AFailedTest_OrAFullDisk_LeavesTheEarlierResult()
    {
        var limits = Create(Fast);
        _tests.Enqueue(new CommandResult { ExitCode = 1, StandardError = "I/O error" });
        Assert.Null(await limits.MeasureAsync(default));
        Assert.False(File.Exists(TestFile));

        _run.Clear();
        _free = 500 * Mb;
        Assert.Null(await limits.MeasureAsync(default));

        Assert.Empty(_run);
        Assert.Equal(Fast, limits.Speed);
    }

    [Fact]
    public async Task RunningVms_GetTheirLimitAtOnce_OthersForTheirNextStart()
    {
        VmInstance Vm(string id, VmCategory category = VmCategory.Tenant) =>
            new() { VmId = id, Spec = new VmSpec { Id = id, Category = category, ComputePointCost = 5 } };

        await Create(Fast).ApplyAsync([Vm("on"), Vm("off"), Vm("gone"), Vm("relay", VmCategory.System)], default);

        var limit = $"vda --total-bytes-sec {80 * Mb} --total-iops-sec 4000 --config";
        Assert.Equal(
            [$"virsh blkdeviotune on {limit} --live", $"virsh blkdeviotune off {limit}"],
            _run.Where(c => c.Contains("blkdeviotune")));
        Assert.DoesNotContain(_run, c => c.Contains("relay"));
    }

    [Fact]
    public async Task WhileAVmIsHeldStill_ItHasNoLimit_AlsoWhenThatFails()
    {
        var limits = Create(Fast);
        const string set = "virsh blkdeviotune on vda --total-bytes-sec";

        Assert.Equal(1, await limits.WhileLiftedAsync("on", () => { _run.Add("held"); return Task.FromResult(1); }, default));
        Assert.Equal([$"{set} 0 --total-iops-sec 0 --live", "held", $"{set} {20 * Mb} --total-iops-sec 500 --live"], _run.Skip(1));

        await Assert.ThrowsAsync<IOException>(() => limits.WhileLiftedAsync<int>("on", () => throw new IOException(), default));
        Assert.Equal($"{set} {20 * Mb} --total-iops-sec 500 --live", _run[^1]);

        _run.Clear();
        _defined = new DiskLimit(0, 0); // a system VM
        await limits.WhileLiftedAsync("relay", () => Task.FromResult(1), default);
        Assert.Single(_run);
    }
}
