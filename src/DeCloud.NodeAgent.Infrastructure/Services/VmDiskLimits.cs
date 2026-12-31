using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Keeps one customer's VM from using the whole disk: measures the disk and gives every VM its limit.
/// QEMU enforces it on what the VM itself reads and writes, so copies, snapshots and exports, which
/// read the disk's file from outside, are not slowed down. System VMs have no limit.
/// </summary>
public sealed partial class VmDiskLimits
{
    private const int LargeWrites = 192, LargeSize = 1024 * 1024;
    private const int SmallWrites = 8192, SmallSize = 4096;
    private const long FileSize = (long)LargeWrites * LargeSize;
    /// <summary>From one small write to the next: a prime number of blocks, so that no place comes twice.</summary>
    private const long SmallStep = 4099L * SmallSize;
    private const int PatienceSeconds = 20;
    private const int TimedOut = 124; // timeout(1)
    /// <summary>The part of the time just before the test in which a disk had work.</summary>
    private const double Busy = 0.2;

    private readonly ICommandExecutor _executor;
    private readonly INodeStateService _nodeState;
    private readonly IResourceDiscoveryService _resources;
    private readonly ILogger<VmDiskLimits> _logger;
    private readonly string _folder;
    private readonly SemaphoreSlim _oneTest = new(1, 1);

    public VmDiskLimits(
        ICommandExecutor executor, INodeStateService nodeState, IResourceDiscoveryService resources,
        IOptions<LibvirtVmManagerOptions> options, ILogger<VmDiskLimits> logger)
    {
        (_executor, _nodeState, _resources, _logger) = (executor, nodeState, resources, logger);
        _folder = options.Value.VmStoragePath;
        Speed = Load();
    }

    private string ResultFile => Path.Combine(_folder, "disk-speed.json");
    private string TestFile => Path.Combine(_folder, "disk-test.raw");

    internal TimeSpan LookBefore { get; init; } = TimeSpan.FromSeconds(5);
    internal string Disks { get; init; } = "/sys/block";

    /// <summary>The last result, also from before a restart; null if this disk was never measured.</summary>
    public DiskSpeed? Speed { get; private set; }

    /// <summary>Null for a VM without a limit.</summary>
    public DiskLimit? For(VmCategory category, int points) =>
        category == VmCategory.System || Speed is not { } speed || _nodeState.PerformanceEvaluation is not { } node
            ? null
            : DiskLimit.For(points, node.TotalComputePoints, speed);

    /// <summary>Takes some seconds and writes 224 MB. Null, with the reason in the log, if it couldn't be measured.</summary>
    public async Task<DiskSpeed?> MeasureAsync(CancellationToken ct)
    {
        await _oneTest.WaitAsync(ct);
        try
        {
            if (_resources.GetFreeDiskBytes(_folder) < 5 * FileSize)
            {
                _logger.LogWarning("The disk was not measured: too little free space");
                return null;
            }

            var busy = await WorkingPartAsync(ct) >= Busy;
            var made = await _executor.ExecuteAsync(
                "qemu-img", $"create -q -f raw -o preallocation=falloc \"{TestFile}\" {FileSize}", ct);
            if (!made.Success)
            {
                _logger.LogWarning("The disk was not measured: {Error}", made.StandardError.Trim());
                return null;
            }

            if (await SecondsAsync($"-s {LargeSize} -c {LargeWrites} -d 8 --flush-interval 32", ct) is not { } large ||
                await SecondsAsync($"-s {SmallSize} -c {SmallWrites} -S {SmallStep} -d 32 --flush-interval 256", ct) is not { } small)
                return null;

            Speed = new DiskSpeed((long)(FileSize / large), (long)(SmallWrites / small), busy, DateTime.UtcNow);
            await File.WriteAllTextAsync(ResultFile, JsonSerializer.Serialize(Speed), ct);
            _logger.LogInformation(
                "Disk measured: {MbPerSecond} MB/s, {Operations} small saves per second{Busy}",
                Speed.BytesPerSecond / (1024 * 1024), Speed.OperationsPerSecond, busy ? "; it was busy before the test" : "");
            return Speed;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            _logger.LogWarning(ex, "The disk was not measured");
            return null;
        }
        finally
        {
            if (File.Exists(TestFile)) File.Delete(TestFile);
            _oneTest.Release();
        }
    }

    /// <summary>Gives running VMs their limit at once, and every VM for its next start.</summary>
    public async Task ApplyAsync(IEnumerable<VmInstance> vms, CancellationToken ct)
    {
        foreach (var vm in vms)
        {
            if (For(vm.Spec.Category, vm.Spec.ComputePointCost) is not { } limit) continue;

            var state = await _executor.ExecuteAsync("virsh", $"domstate {vm.VmId}", ct);
            if (!state.Success) continue; // not in libvirt (yet): its definition will have the limit
            var now = state.StandardOutput.Trim() == "shut off" ? "" : " --live";
            var set = await SetAsync(vm.VmId, limit, "--config" + now, ct);
            if (set.Success)
                _logger.LogInformation("VM {VmId} may use the disk with {Limit}", vm.VmId, limit);
            else
                _logger.LogWarning("VM {VmId} got no disk limit: {Error}", vm.VmId, set.StandardError.Trim());
        }
    }

    /// <summary>
    /// Runs <paramref name="hold"/> while the running VM has no limit. A VM is only still once everything it
    /// has in memory is on the disk; with its limit a big VM could need minutes for that. It writes nothing
    /// new meanwhile. If the agent ends before the limit is back, its next start sets it again.
    /// </summary>
    public async Task<T> WhileLiftedAsync<T>(string vmId, Func<Task<T>> hold, CancellationToken ct)
    {
        var defined = await _executor.ExecuteAsync("virsh", $"blkdeviotune {vmId} vda --config", ct);
        long Value(string name) =>
            defined.Success && Regex.Match(defined.StandardOutput, $@"^{name}\s*:\s*(\d+)", RegexOptions.Multiline) is { Success: true } match
                ? long.Parse(match.Groups[1].Value) : 0;
        var limit = new DiskLimit(Value("total_bytes_sec"), Value("total_iops_sec"));
        if (limit == NoLimit) return await hold();

        try
        {
            await SetAsync(vmId, NoLimit, "--live", ct);
            return await hold();
        }
        finally
        {
            var back = await SetAsync(vmId, limit, "--live", CancellationToken.None);
            if (!back.Success)
                _logger.LogWarning("VM {VmId} didn't get its disk limit back: {Error}", vmId, back.StandardError.Trim());
        }
    }

    private static readonly DiskLimit NoLimit = new(0, 0);

    private Task<CommandResult> SetAsync(string vmId, DiskLimit limit, string where, CancellationToken ct) =>
        _executor.ExecuteAsync("virsh",
            $"blkdeviotune {vmId} vda --total-bytes-sec {limit.BytesPerSecond} --total-iops-sec {limit.OperationsPerSecond} {where}", ct);

    /// <summary>
    /// How much of the time the busiest disk had work. Not the host's waiting times: a VM's writes go to
    /// the host's memory first, so nobody waits while the kernel keeps the disk busy with them.
    /// </summary>
    private async Task<double> WorkingPartAsync(CancellationToken ct)
    {
        // The 10th number: milliseconds with work since the start. Devices that are files or memory don't count.
        Dictionary<string, long> Read() => !Directory.Exists(Disks) ? [] : Directory.GetDirectories(Disks)
            .Where(d => !Path.GetFileName(d).StartsWith("loop") && !Path.GetFileName(d).StartsWith("ram"))
            .ToDictionary(d => d, d => long.Parse(File.ReadAllText(Path.Combine(d, "stat"))
                .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)[9]));

        var before = Read();
        var time = Stopwatch.StartNew();
        await Task.Delay(LookBefore, ct);
        return Read().Select(d => (d.Value - before.GetValueOrDefault(d.Key, d.Value)) / time.Elapsed.TotalMilliseconds)
            .DefaultIfEmpty().Max();
    }

    /// <summary>
    /// How long the writes took, past the host's memory and with flushes. A disk that needs longer than
    /// the patience counts as just done then: slower than it, but its VMs get the least limit anyway.
    /// </summary>
    private async Task<double?> SecondsAsync(string writes, CancellationToken ct)
    {
        // timeout ends the test itself; the executor would only stop waiting for it.
        var run = await _executor.ExecuteAsync("timeout",
            $"{PatienceSeconds} qemu-img bench -w -t none -f raw {writes} \"{TestFile}\"", TimeSpan.FromSeconds(PatienceSeconds + 10), ct);
        if (run.ExitCode == TimedOut) return PatienceSeconds;
        if (run.Success && Completed().Match(run.StandardOutput) is { Success: true } match)
            return Math.Max(double.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture), 0.001);

        _logger.LogWarning("The disk was not measured: {Error}", (run.StandardError + run.StandardOutput).Trim());
        return null;
    }

    private DiskSpeed? Load()
    {
        try
        {
            return File.Exists(ResultFile) ? JsonSerializer.Deserialize<DiskSpeed>(File.ReadAllText(ResultFile)) : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException)
        {
            _logger.LogWarning(ex, "The disk's last result can't be read; it is measured again");
            return null;
        }
    }

    [GeneratedRegex(@"Run completed in ([0-9.]+) seconds")]
    private static partial Regex Completed();
}
