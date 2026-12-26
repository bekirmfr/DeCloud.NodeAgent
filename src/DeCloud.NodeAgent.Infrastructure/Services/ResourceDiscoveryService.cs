using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace DeCloud.NodeAgent.Infrastructure.Services;

public class ResourceDiscoveryService : IResourceDiscoveryService
{
    private readonly ICommandExecutor _executor;
    private readonly INodeStateService _nodeState;
    private readonly INodeMetadataService _nodeMetadata;
    private readonly VmRepository _vmRepository;
    private readonly ILogger<ResourceDiscoveryService> _logger;
    private readonly ICpuBenchmarkService _benchmarkService;
    private readonly bool _isWindows;

    // Caching fields
    private HardwareInventory? _cachedInventory;
    private readonly SemaphoreSlim _discoverySemaphore = new(1, 1);
    private DateTime _lastDiscoveryTime = DateTime.MinValue;
    private static readonly TimeSpan DiscoveryCacheDuration = TimeSpan.FromHours(1);
    private int? _cachedBenchmarkScore = null;

    // CPU usage measurement cache — avoids paying the 500ms delta cost on every call
    private double _cachedCpuUsage;
    private DateTime _cpuUsageCachedAt = DateTime.MinValue;
    private static readonly TimeSpan CpuCacheTtl = TimeSpan.FromSeconds(4);

    public ResourceDiscoveryService(
        ICommandExecutor executor,
        INodeStateService nodeState,
        INodeMetadataService nodeMetadata,
        VmRepository vmRepository,
        ILogger<ResourceDiscoveryService> logger,
        ICpuBenchmarkService benchmarkService)
    {
        _executor = executor;
        _nodeState = nodeState;
        _nodeMetadata = nodeMetadata;
        _vmRepository = vmRepository;
        _logger = logger;
        _benchmarkService = benchmarkService;
        _isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
    }

    /// <summary>
    /// Get cached hardware inventory
    /// Returns null if discovery hasn't completed yet
    /// </summary>
    public async Task<HardwareInventory?> GetInventoryCachedAsync(CancellationToken ct = default)
    {
        try
        {
            if (_cachedInventory == null || DateTime.UtcNow - _lastDiscoveryTime > DiscoveryCacheDuration)
            {
                _logger.LogInformation("Cached inventory is stale or not available");
                await DiscoverAllAsync(ct);
            }

            // Push the inventory to NodeMetadataService here — this is the one point
            // where discovery is known to have produced one, and both callers funnel
            // through it. Previously only OrchestratorClient.RegisterWithPendingAuthAsync
            // called UpdateInventory, so Inventory was null for the whole lifetime of any
            // restarted (already-registered) node, and percent→bytes allocation
            // resolution silently fell back to platform defaults for operators who
            // configured absolute values. NodeMetadataService had a pull-based priming
            // task for this that could never run: its _resourceDiscovery field was never
            // assigned, because this class depends on INodeMetadataService and the
            // reverse constructor dependency would close a DI cycle. Pushing from here
            // has the dependency pointing the way it already does.
            //
            // Idempotent: UpdateInventory's Resolve* methods guard on HasValue, so values
            // already loaded by NodeMetadataService.InitializeAsync are left alone.
            if (_cachedInventory != null)
            {
                _nodeMetadata.UpdateInventory(_cachedInventory);
            }

            _nodeState.SetDiscoveryComplete();
            return _cachedInventory;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Resource discovery failed");
            return null;
        }
    }

    /// <summary>
    /// Perform full hardware discovery with CPU benchmark
    /// This operation takes 15-30 seconds and caches the result
    /// </summary>
    public async Task<HardwareInventory> DiscoverAllAsync(CancellationToken ct = default)
    {
        // Prevent concurrent discoveries
        await _discoverySemaphore.WaitAsync(ct);
        try
        {
            _logger.LogInformation("Starting full resource discovery (Platform: {Platform})",
                _isWindows ? "Windows" : "Linux");

            var cpu = await GetCpuInfoAsync(ct);
            var memory = await GetMemoryInfoAsync(ct);
            var storage = await GetStorageInfoAsync(ct);
            var gpus = await GetGpuInfoAsync(ct, forceRecheck: true); // Force GPU recheck during full discovery
            var supportsGpu = gpus.Any();
            var network = await GetNetworkInfoAsync(ct);

            // Detect container runtimes and GPU container support
            var containerRuntimes = await DetectContainerRuntimesAsync(ct);
            var hasNvidiaRuntime = await DetectNvidiaContainerRuntimeAsync(ct);
            var supportsGpuContainers = supportsGpu && containerRuntimes.Count > 0 && hasNvidiaRuntime;

            // Update GPU container sharing flags
            if (supportsGpuContainers)
            {
                foreach (var gpu in gpus)
                {
                    gpu.IsAvailableForContainerSharing = true;
                }
            }

            // Fix passthrough availability: WSL2 cannot do VFIO passthrough
            var isWsl = await IsWslEnvironmentAsync(ct);
            if (isWsl)
            {
                foreach (var gpu in gpus)
                {
                    gpu.IsAvailableForPassthrough = false;
                }
                _logger.LogInformation(
                    "WSL2 detected: GPU passthrough disabled (no IOMMU), container sharing {Status}",
                    supportsGpuContainers ? "enabled" : "disabled");
            }

            // GPU proxy mode: per-GPU evaluation, not node-wide.
            // A GPU that is not reserved for VFIO passthrough can serve proxied workloads
            // regardless of whether other GPUs on the same node have passthrough.
            // Windows hosts cannot run vsock — excluded entirely.
            if (!_isWindows)
            {
                foreach (var gpu in gpus)
                {
                    if (!gpu.IsAvailableForPassthrough)
                        gpu.IsAvailableForProxiedSharing = true;
                }
            }

            // Derive the node-level flag from the per-GPU results.
            // Referenced by the HardwareInventory constructor below and by GpuProxyService.EnsureStartedAsync.
            var supportsGpuProxy = gpus.Any(g => g.IsAvailableForProxiedSharing);

            var proxiedCount = gpus.Count(g => g.IsAvailableForProxiedSharing);
            if (proxiedCount > 0)
                _logger.LogInformation(
                    "GPU proxy mode available: {Count}/{Total} GPU(s) accessible via virtio-vsock proxy",
                    proxiedCount, gpus.Count);

            var isWsl2 = await IsWslEnvironmentAsync(ct);

            // KVM availability — /dev/kvm exists only when kernel module is loaded
            // and hypervisor exposes hardware virtualization to this guest.
            var isKvmAvailable = File.Exists("/dev/kvm");

            var inventory = new HardwareInventory
            {
                Cpu = cpu,
                Memory = memory,
                Storage = storage,
                SupportsGpu = supportsGpu,
                Gpus = gpus,
                Network = network,
                ContainerRuntimes = containerRuntimes,
                SupportsGpuContainers = supportsGpuContainers,
                SupportsGpuProxy = supportsGpuProxy,
                IsWsl2 = isWsl2,
                CollectedAt = DateTime.UtcNow,
                KvmAvailable = isKvmAvailable
            };

            // Update cache
            _cachedInventory = inventory;
            _lastDiscoveryTime = DateTime.UtcNow;

            _logger.LogInformation(
                "✓ Discovery complete: {Cores} cores, {Memory}GB RAM, {Storage}GB disk, {Gpus} GPUs, Benchmark: {Score}",
                inventory.Cpu.LogicalCores,
                inventory.Memory.TotalBytes / 1024 / 1024 / 1024,
                inventory.Storage.Sum(s => s.TotalBytes) / 1024 / 1024 / 1024,
                inventory.Gpus.Count,
                inventory.Cpu.BenchmarkScore);

            return inventory;
        }
        finally
        {
            _discoverySemaphore.Release();
        }
    }

    public async Task<CpuInfo> GetCpuInfoAsync(CancellationToken ct = default, bool runBenchmark = true)
    {
        return _isWindows
            ? await GetCpuInfoWindowsAsync(ct, runBenchmark)
            : await GetCpuInfoLinuxAsync(ct, runBenchmark);
    }

    /// <summary>
    /// Enhanced Windows CPU detection with architecture
    /// </summary>
    private async Task<CpuInfo> GetCpuInfoWindowsAsync(CancellationToken ct, bool runBenchmark = true)
    {
        var info = new CpuInfo { Flags = new List<string>() };

        // Detect architecture first
        info.Architecture = GetArchitecture();
        // Debug, not Information: this runs on every resource snapshot (~10s) and
        // the value is fixed for the process lifetime.
        _logger.LogDebug("Detected CPU architecture: {Architecture}", info.Architecture);

        try
        {
            var result = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, VirtualizationFirmwareEnabled | ConvertTo-Json\"",
                ct);

            if (result.Success && !string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var json = result.StandardOutput.Trim();
                info.Model = ExtractJsonValue(json, "Name") ?? "Unknown";
                info.PhysicalCores = int.TryParse(ExtractJsonValue(json, "NumberOfCores"), out var cores) ? cores : Environment.ProcessorCount;
                info.LogicalCores = int.TryParse(ExtractJsonValue(json, "NumberOfLogicalProcessors"), out var logical) ? logical : Environment.ProcessorCount;
                info.FrequencyMhz = double.TryParse(ExtractJsonValue(json, "MaxClockSpeed"), out var freq) ? freq : 0;
                info.SupportsVirtualization = ExtractJsonValue(json, "VirtualizationFirmwareEnabled")?.ToLower() == "true";
            }
            else
            {
                // Fallback
                info.LogicalCores = Environment.ProcessorCount;
                info.PhysicalCores = Environment.ProcessorCount;
            }

            // Get current CPU usage
            var usageResult = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"(Get-CimInstance Win32_Processor).LoadPercentage\"",
                ct);

            if (usageResult.Success && double.TryParse(usageResult.StandardOutput.Trim(), out var usage))
            {
                info.UsagePercent = usage;
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to get Windows CPU info, using fallback");
            info.LogicalCores = Environment.ProcessorCount;
            info.PhysicalCores = Environment.ProcessorCount;
        }

        info.AvailableVCpus = Math.Max(1, info.LogicalCores);

        // Only run benchmark if requested (avoid repeated benchmarks)
        if (runBenchmark)
        {
            try
            {
                _logger.LogInformation("Running CPU benchmark for node performance evaluation...");
                var benchmarkResult = await _benchmarkService.RunBenchmarkAsync(ct);
                info.BenchmarkScore = benchmarkResult.Score;
                _cachedBenchmarkScore = benchmarkResult.Score;

                _logger.LogInformation(
                    "CPU Benchmark: {Score} score via {Method} ({Details})",
                    benchmarkResult.Score,
                    benchmarkResult.Method,
                    benchmarkResult.Details);
            }
            catch (Exception ex)
            {
                // No made-up score: 0 means "not measured", and an evaluation refuses it.
                _logger.LogError(ex, "CPU benchmark failed; this node has no new score");
                info.BenchmarkScore = 0;
            }
        }
        else
        {
            // Use cached benchmark score
            info.BenchmarkScore = _cachedBenchmarkScore ?? 0;
        }

        return info;
    }

    /// <summary>
    /// Enhanced Linux CPU detection with architecture
    /// </summary>
    private async Task<CpuInfo> GetCpuInfoLinuxAsync(CancellationToken ct, bool runBenchmark = true)
    {
        var info = new CpuInfo { Flags = new List<string>() };

        // Detect architecture
        info.Architecture = GetArchitecture();
        _logger.LogDebug("Detected CPU architecture: {Architecture}", info.Architecture);

        var cpuinfoResult = await _executor.ExecuteAsync("cat", "/proc/cpuinfo", ct);
        if (cpuinfoResult.Success)
        {
            foreach (var line in cpuinfoResult.StandardOutput.Split('\n'))
            {
                if (line.StartsWith("model name"))
                {
                    info.Model = line.Split(':').LastOrDefault()?.Trim() ?? "";
                }
                else if (line.StartsWith("cpu MHz") && info.FrequencyMhz == 0)
                {
                    double.TryParse(line.Split(':').LastOrDefault()?.Trim(), out var mhz);
                    info.FrequencyMhz = mhz;
                }
                else if (line.StartsWith("flags"))
                {
                    info.Flags = line.Split(':').LastOrDefault()?.Trim().Split(' ').ToList() ?? new();
                    info.SupportsVirtualization = info.Flags.Contains("vmx") || info.Flags.Contains("svm");
                }
                // ARM-specific CPU info
                else if (line.StartsWith("CPU implementer") || line.StartsWith("CPU architecture"))
                {
                    // ARM processors show model differently
                    if (string.IsNullOrEmpty(info.Model))
                    {
                        info.Model = line.Split(':').LastOrDefault()?.Trim() ?? "";
                    }
                }
            }
        }

        var lscpuResult = await _executor.ExecuteAsync("lscpu", "", ct);
        if (lscpuResult.Success)
        {
            foreach (var line in lscpuResult.StandardOutput.Split('\n'))
            {
                if (line.StartsWith("CPU(s):"))
                {
                    if (int.TryParse(line.Split(':').LastOrDefault()?.Trim(), out var cores))
                    {
                        info.LogicalCores = cores;
                    }
                }
                else if (line.StartsWith("Core(s) per socket:"))
                {
                    if (int.TryParse(line.Split(':').LastOrDefault()?.Trim(), out var coresPerSocket))
                    {
                        info.PhysicalCores = coresPerSocket;
                    }
                }
                else if (line.StartsWith("Socket(s):"))
                {
                    if (int.TryParse(line.Split(':').LastOrDefault()?.Trim(), out var sockets))
                    {
                        if (info.PhysicalCores > 0)
                        {
                            info.PhysicalCores *= sockets;
                        }
                    }
                }
                else if (line.StartsWith("Architecture:") && string.IsNullOrEmpty(info.Architecture))
                {
                    // Fallback if runtime detection failed
                    info.Architecture = line.Split(':').LastOrDefault()?.Trim() ?? "unknown";
                }
            }
        }

        // Fallback only if lscpu completely failed
        if (info.LogicalCores == 0) info.LogicalCores = Environment.ProcessorCount;
        if (info.PhysicalCores == 0) info.PhysicalCores = info.LogicalCores;
        info.AvailableVCpus = info.LogicalCores;

        // Measure actual CPU usage via /proc/stat delta (two 500ms samples)
        info.UsagePercent = await MeasureCpuUsageAsync(ct);

        // Only run benchmark if requested (avoid repeated benchmarks)
        if (runBenchmark)
        {
            try
            {
                _logger.LogInformation("Running CPU benchmark for node performance evaluation...");
                var benchmarkResult = await _benchmarkService.RunBenchmarkAsync(ct);
                info.BenchmarkScore = benchmarkResult.Score;
                _cachedBenchmarkScore = benchmarkResult.Score;

                _logger.LogInformation(
                    "CPU Benchmark: {Score} score via {Method} ({Details})",
                    benchmarkResult.Score,
                    benchmarkResult.Method,
                    benchmarkResult.Details);
            }
            catch (Exception ex)
            {
                // No made-up score: 0 means "not measured", and an evaluation refuses it.
                _logger.LogError(ex, "CPU benchmark failed; this node has no new score");
                info.BenchmarkScore = 0;
            }
        }
        else
        {
            // Use cached benchmark score
            info.BenchmarkScore = _cachedBenchmarkScore ?? 0;
        }

        return info;
    }

    // =========================================================================
    // CPU Usage Measurement — /proc/stat delta
    // =========================================================================

    /// <summary>
    /// Reads the aggregate "cpu" line from /proc/stat and returns (total, idle) jiffies.
    /// Format: cpu  user nice system idle iowait irq softirq steal guest guest_nice
    /// Reads the file directly without spawning a shell process.
    /// </summary>
    private static async Task<(long Total, long Idle)> ParseProcStatLineAsync(CancellationToken ct)
    {
        try
        {
            await using var fs = new FileStream("/proc/stat", FileMode.Open, FileAccess.Read,
                                                FileShare.Read, bufferSize: 512, useAsync: true);
            using var reader = new StreamReader(fs);

            var line = await reader.ReadLineAsync(ct);
            if (line == null || !line.StartsWith("cpu "))
                return (0, 0);

            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            // parts[0]="cpu" [1]=user [2]=nice [3]=system [4]=idle [5]=iowait
            // [6]=irq [7]=softirq [8]=steal
            if (parts.Length < 5) return (0, 0);

            long user = long.TryParse(parts[1], out var u) ? u : 0;
            long nice = long.TryParse(parts[2], out var n) ? n : 0;
            long system = long.TryParse(parts[3], out var s) ? s : 0;
            long idle = long.TryParse(parts[4], out var id) ? id : 0;
            long iowait = parts.Length > 5 && long.TryParse(parts[5], out var io) ? io : 0;
            long irq = parts.Length > 6 && long.TryParse(parts[6], out var ir) ? ir : 0;
            long softirq = parts.Length > 7 && long.TryParse(parts[7], out var si) ? si : 0;
            long steal = parts.Length > 8 && long.TryParse(parts[8], out var st) ? st : 0;

            long totalIdle = idle + iowait;
            long total = user + nice + system + idle + iowait + irq + softirq + steal;

            return (total, totalIdle);
        }
        catch
        {
            return (0, 0);
        }
    }

    /// <summary>
    /// Measures host CPU usage % by sampling /proc/stat twice 500ms apart
    /// and computing the delta. This correctly reflects instantaneous CPU
    /// activity rather than the since-boot average (which is always near 0%
    /// on a stable server).
    ///
    /// Returns a cached value if the last measurement is within CpuCacheTtl
    /// so that rapid back-to-back callers (heartbeat + dashboard snapshot)
    /// don't each independently pay the 500ms delay.
    /// </summary>
    private async Task<double> MeasureCpuUsageAsync(CancellationToken ct)
    {
        if (DateTime.UtcNow - _cpuUsageCachedAt < CpuCacheTtl)
            return _cachedCpuUsage;

        var (total1, idle1) = await ParseProcStatLineAsync(ct);
        if (total1 == 0) return 0;

        await Task.Delay(500, ct);

        var (total2, idle2) = await ParseProcStatLineAsync(ct);
        if (total2 == 0) return 0;

        var deltaTotal = total2 - total1;
        var deltaIdle = idle2 - idle1;

        if (deltaTotal <= 0) return 0;

        var usage = Math.Round((1.0 - (double)deltaIdle / deltaTotal) * 100.0, 1);

        _cachedCpuUsage = usage;
        _cpuUsageCachedAt = DateTime.UtcNow;

        return usage;
    }

    public async Task<MemoryInfo> GetMemoryInfoAsync(CancellationToken ct = default)
    {
        return _isWindows
            ? await GetMemoryInfoWindowsAsync(ct)
            : await GetMemoryInfoLinuxAsync(ct);
    }

    private async Task<MemoryInfo> GetMemoryInfoWindowsAsync(CancellationToken ct)
    {
        var info = new MemoryInfo { ReservedBytes = 2L * 1024 * 1024 * 1024 };

        try
        {
            var result = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize, FreePhysicalMemory | ConvertTo-Json\"",
                ct);

            if (result.Success && !string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var totalKb = long.TryParse(ExtractJsonValue(result.StandardOutput, "TotalVisibleMemorySize"), out var t) ? t : 0;
                var freeKb = long.TryParse(ExtractJsonValue(result.StandardOutput, "FreePhysicalMemory"), out var f) ? f : 0;

                info.TotalBytes = totalKb * 1024;
                info.AvailableBytes = freeKb * 1024;
                info.UsedBytes = info.TotalBytes - info.AvailableBytes;
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to get Windows memory info");
        }

        return info;
    }

    private async Task<MemoryInfo> GetMemoryInfoLinuxAsync(CancellationToken ct)
    {
        var info = new MemoryInfo { ReservedBytes = 2L * 1024 * 1024 * 1024 };

        var result = await _executor.ExecuteAsync("cat", "/proc/meminfo", ct);
        if (result.Success)
        {
            foreach (var line in result.StandardOutput.Split('\n'))
            {
                var parts = line.Split(':', StringSplitOptions.TrimEntries);
                if (parts.Length < 2) continue;

                var value = ParseMemoryValue(parts[1]);
                if (parts[0] == "MemTotal") info.TotalBytes = value;
                else if (parts[0] == "MemAvailable") info.AvailableBytes = value;
            }
            info.UsedBytes = info.TotalBytes - info.AvailableBytes;
        }

        return info;
    }

    public async Task<List<StorageInfo>> GetStorageInfoAsync(CancellationToken ct = default)
    {
        return _isWindows
            ? await GetStorageInfoWindowsAsync(ct)
            : await GetStorageInfoLinuxAsync(ct);
    }

    public long GetFreeDiskBytes(string path) => new DriveInfo(path).AvailableFreeSpace;

    private async Task<List<StorageInfo>> GetStorageInfoWindowsAsync(CancellationToken ct)
    {
        var storageList = new List<StorageInfo>();

        try
        {
            var result = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Select-Object DeviceID, Size, FreeSpace, FileSystem | ConvertTo-Json\"",
                ct);

            if (result.Success && !string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var json = result.StandardOutput.Trim();
                var items = json.TrimStart().StartsWith("[") ? SplitJsonArray(json) : new List<string> { json };

                foreach (var item in items)
                {
                    var deviceId = ExtractJsonValue(item, "DeviceID");
                    if (string.IsNullOrEmpty(deviceId)) continue;

                    var size = long.TryParse(ExtractJsonValue(item, "Size"), out var s) ? s : 0;
                    var free = long.TryParse(ExtractJsonValue(item, "FreeSpace"), out var f) ? f : 0;

                    storageList.Add(new StorageInfo
                    {
                        DevicePath = deviceId,
                        MountPoint = deviceId + "\\",
                        FileSystem = ExtractJsonValue(item, "FileSystem") ?? "NTFS",
                        TotalBytes = size,
                        AvailableBytes = free,
                        UsedBytes = size - free,
                        Type = StorageType.SSD
                    });
                }
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to get Windows storage info");
        }

        return storageList;
    }

    private async Task<List<StorageInfo>> GetStorageInfoLinuxAsync(CancellationToken ct)
    {
        var storageList = new List<StorageInfo>();

        var dfResult = await _executor.ExecuteAsync("df", "-B1 --output=source,target,fstype,size,used,avail", ct);
        if (dfResult.Success)
        {
            foreach (var line in dfResult.StandardOutput.Split('\n').Skip(1))
            {
                var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length < 6 || !parts[0].StartsWith("/dev/")) continue;

                storageList.Add(new StorageInfo
                {
                    DevicePath = parts[0],
                    MountPoint = parts[1],
                    FileSystem = parts[2],
                    TotalBytes = long.TryParse(parts[3], out var total) ? total : 0,
                    UsedBytes = long.TryParse(parts[4], out var used) ? used : 0,
                    AvailableBytes = long.TryParse(parts[5], out var avail) ? avail : 0,
                    Type = parts[0].Contains("nvme") ? StorageType.NVMe : StorageType.SSD
                });
            }
        }

        return storageList;
    }

    // Cache GPU detection result to avoid repeated failures and slow nvidia-smi calls
    private bool? _hasGpuSupport = null;
    private List<GpuInfo>? _cachedGpuList = null;
    private readonly SemaphoreSlim _gpuCheckLock = new(1, 1);

    public async Task<List<GpuInfo>> GetGpuInfoAsync(CancellationToken ct = default, bool forceRecheck = false)
    {
        var gpus = new List<GpuInfo>();

        try
        {
            // Check cached result first to avoid repeated nvidia-smi failures
            // But allow forced recheck during full discovery
            if (!forceRecheck)
            {
                if (_hasGpuSupport == false)
                {
                    return gpus; // No GPU support, return empty list
                }
                if (_cachedGpuList != null)
                {
                    return _cachedGpuList; // Return cached GPU list
                }
            }

            // Find nvidia-smi path first (important for WSL and systemd services)
            string nvidiaSmiPath = await FindNvidiaSmiPathAsync(ct);

            if (string.IsNullOrEmpty(nvidiaSmiPath))
            {
                // Cache the negative result
                await _gpuCheckLock.WaitAsync(ct);
                try
                {
                    _hasGpuSupport = false;
                }
                finally
                {
                    _gpuCheckLock.Release();
                }
                _logger.LogDebug("nvidia-smi not found in PATH - no GPU detected");
                return gpus;
            }

            _logger.LogDebug("Found nvidia-smi at: {Path}", nvidiaSmiPath);

            // Try nvidia-smi (works on both Windows, Linux, and WSL)
            var nvidiaSmi = await _executor.ExecuteAsync(nvidiaSmiPath,
            "--query-gpu=name,pci.bus_id,memory.total,memory.used,driver_version,utilization.gpu,utilization.memory,temperature.gpu --format=csv,noheader,nounits",
            ct);

            if (!nvidiaSmi.Success)
            {
                // Cache the negative result
                await _gpuCheckLock.WaitAsync(ct);
                try
                {
                    _hasGpuSupport = false;
                }
                finally
                {
                    _gpuCheckLock.Release();
                }
                _logger.LogDebug("No NVIDIA GPUs detected");
                return gpus;
            }

            if (nvidiaSmi.Success && !string.IsNullOrWhiteSpace(nvidiaSmi.StandardOutput))
            {
                foreach (var line in nvidiaSmi.StandardOutput.Split('\n', StringSplitOptions.RemoveEmptyEntries))
                {
                    var parts = line.Split(',').Select(p => p.Trim()).ToArray();
                    if (parts.Length < 8) continue;

                    var gpu = new GpuInfo
                    {
                        Vendor = "NVIDIA",
                        Model = parts[0],
                        PciAddress = parts[1],
                        MemoryBytes = long.TryParse(parts[2], out var mem) ? mem * 1024 * 1024 : 0,
                        MemoryUsedBytes = long.TryParse(parts[3], out var used) ? used * 1024 * 1024 : 0,
                        DriverVersion = parts[4],
                        GpuUsagePercent = double.TryParse(parts[5], out var gpuUsage) ? gpuUsage : 0,
                        MemoryUsagePercent = double.TryParse(parts[6], out var memUsage) ? memUsage : 0,
                        TemperatureCelsius = int.TryParse(parts[7], out var temp) ? temp : null,
                        IsAvailableForPassthrough = false // Will be set by IOMMU detection below
                    };

                    // Detect IOMMU group for VFIO passthrough readiness (Linux only)
                    if (!_isWindows)
                    {
                        DetectIommuGroup(gpu);
                    }

                    gpus.Add(gpu);
                }

                // Cache successful detection
                if (gpus.Count > 0)
                {
                    await _gpuCheckLock.WaitAsync(ct);
                    try
                    {
                        _hasGpuSupport = true;
                        _cachedGpuList = gpus;
                    }
                    finally
                    {
                        _gpuCheckLock.Release();
                    }
                }
            }

            // Fallback for non-NVIDIA or if nvidia-smi failed
            if (gpus.Count == 0 && _isWindows)
            {
                var wmicResult = await _executor.ExecuteAsync("powershell",
                    "-NoProfile -Command \"Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion | ConvertTo-Json\"",
                    ct);

                if (wmicResult.Success && !string.IsNullOrWhiteSpace(wmicResult.StandardOutput))
                {
                    var name = ExtractJsonValue(wmicResult.StandardOutput, "Name") ?? "Unknown GPU";
                    var vendor = name.Contains("NVIDIA") ? "NVIDIA" : name.Contains("AMD") ? "AMD" : "Intel";

                    gpus.Add(new GpuInfo
                    {
                        Vendor = vendor,
                        Model = name,
                        DriverVersion = ExtractJsonValue(wmicResult.StandardOutput, "DriverVersion") ?? "",
                        MemoryBytes = long.TryParse(ExtractJsonValue(wmicResult.StandardOutput, "AdapterRAM"), out var ram) ? ram : 0
                    });
                }
            }

            return gpus;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "GPU detection failed (this is normal if no GPU installed)");
            return gpus;
        }
    }

    public async Task<NetworkInfo> GetNetworkInfoAsync(CancellationToken ct = default)
    {
        var info = new NetworkInfo { Interfaces = new List<NetworkInterface>() };

        // Public IP: the operator's setting when there is one, the same address the
        // node registers with, so the NAT verdict below is about the address the
        // orchestrator actually uses. Otherwise ask ipify (works on both platforms).
        if (_nodeMetadata.ConfiguredPublicIp is { } configuredPublicIp)
        {
            info.PublicIp = configuredPublicIp;
        }
        else
        {
            try
            {
                var cmd = _isWindows ? "curl.exe" : "curl";
                var publicIpResult = await _executor.ExecuteAsync(cmd, "-s --max-time 5 https://api.ipify.org", ct);
                if (publicIpResult.Success)
                    info.PublicIp = publicIpResult.StandardOutput.Trim();
            }
            catch { /* Optional */ }
        }

        if (_isWindows)
        {
            var ipResult = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notlike '*Loopback*' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -First 1).IPAddress\"",
                ct);
            if (ipResult.Success)
                info.PrivateIp = ipResult.StandardOutput.Trim();

            // Query all active adapters with link speeds (.Speed returns bps as long)
            var speedResult = await _executor.ExecuteAsync("powershell",
                "-NoProfile -Command \"Get-NetAdapter | Where-Object Status -eq 'Up' | Select-Object Name, MacAddress, @{N='SpeedBps';E={$_.Speed}} | ConvertTo-Json\"",
                ct);

            if (speedResult.Success && !string.IsNullOrWhiteSpace(speedResult.StandardOutput))
            {
                long maxSpeedBps = 0;
                var adapters = SplitJsonArray(speedResult.StandardOutput);

                // Handle single adapter (PowerShell returns object, not array)
                if (adapters.Count == 0 && speedResult.StandardOutput.TrimStart().StartsWith("{"))
                    adapters.Add(speedResult.StandardOutput);

                foreach (var adapter in adapters)
                {
                    var name = ExtractJsonValue(adapter, "Name") ?? "Ethernet";
                    var mac = ExtractJsonValue(adapter, "MacAddress") ?? "";
                    var speedBpsStr = ExtractJsonValue(adapter, "SpeedBps");
                    long speedBps = 0;

                    if (!string.IsNullOrEmpty(speedBpsStr))
                        long.TryParse(speedBpsStr, out speedBps);

                    info.Interfaces.Add(new NetworkInterface
                    {
                        Name = name,
                        MacAddress = mac,
                        IpAddress = info.PrivateIp,
                        SpeedMbps = speedBps / 1_000_000,
                        IsUp = true
                    });

                    if (speedBps > maxSpeedBps)
                        maxSpeedBps = speedBps;
                }

                if (maxSpeedBps > 0)
                {
                    info.BandwidthBitsPerSecond = maxSpeedBps;
                    _logger.LogInformation(
                        "Network bandwidth: {SpeedMbps} Mbps (from fastest active adapter)",
                        maxSpeedBps / 1_000_000);
                }
            }
        }
        else
        {
            var ipResult = await _executor.ExecuteAsync("hostname", "-I", ct);
            if (ipResult.Success)
                info.PrivateIp = ipResult.StandardOutput.Trim().Split(' ').FirstOrDefault() ?? "";

            // Discover network interfaces and link speeds from sysfs
            await DiscoverLinuxNetworkInterfacesAsync(info, ct);
        }

        // Determine NAT type by comparing public and private IPs
        if (!string.IsNullOrEmpty(info.PublicIp) && !string.IsNullOrEmpty(info.PrivateIp))
        {
            // Check if public IP matches any of the private IPs (for multi-interface systems)
            var privateIps = info.PrivateIp.Split(' ', StringSplitOptions.RemoveEmptyEntries);

            if (privateIps.Contains(info.PublicIp))
            {
                // Public IP matches one of the private IPs = direct connection, no NAT
                info.NatType = NatType.None;
                _logger.LogInformation(
                    "✓ NAT detection: Public IP {PublicIp} matches private IP - NatType.None (direct internet connection)",
                    info.PublicIp);
            }
            else
            {
                // Public IP differs from all private IPs = behind NAT
                // For now, mark as Unknown (could be enhanced with STUN for specific NAT type)
                info.NatType = NatType.Unknown;
                _logger.LogInformation(
                    "⚠ NAT detection: Public IP {PublicIp} != Private IP {PrivateIp} - behind NAT/CGNAT (NatType.Unknown)",
                    info.PublicIp, info.PrivateIp);
            }
        }
        else
        {
            info.NatType = NatType.Unknown;
            _logger.LogWarning(
                "⚠ NAT detection: Could not determine NAT type (PublicIP: {PublicIp}, PrivateIP: {PrivateIp})",
                info.PublicIp ?? "null",
                info.PrivateIp ?? "null");
        }

        return info;
    }

    /// <summary>
    /// Discover Linux network interfaces and their link speeds from /sys/class/net.
    /// Sets BandwidthBitsPerSecond to the fastest non-loopback interface speed.
    /// Falls back to ethtool when sysfs speed is unavailable (common on VPS/virtio-net).
    /// </summary>
    private async Task DiscoverLinuxNetworkInterfacesAsync(NetworkInfo info, CancellationToken ct)
    {
        try
        {
            // List network interfaces from /sys/class/net (excludes virtual/loopback by checking type)
            var listResult = await _executor.ExecuteAsync("ls", "/sys/class/net", ct);
            if (!listResult.Success)
                return;

            long maxSpeedBps = 0;
            bool hasActiveInterfaceWithoutSpeed = false;

            foreach (var iface in listResult.StandardOutput.Trim().Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                var ifaceName = iface.Trim();

                // Skip loopback and virtual/tunnel interfaces that don't expose sysfs speed
                if (ifaceName == "lo" || ifaceName.StartsWith("vnet") ||
                    ifaceName.StartsWith("virbr") || ifaceName.StartsWith("docker") ||
                    ifaceName.StartsWith("br-") || ifaceName.StartsWith("veth") ||
                    ifaceName.StartsWith("wg-"))   // WireGuard tunnels — no /speed sysfs entry
                    continue;

                // Check if interface is up: read /sys/class/net/<iface>/operstate
                var statePath = $"/sys/class/net/{ifaceName}/operstate";
                var stateResult = await _executor.ExecuteAsync("cat", statePath, ct);
                var isUp = stateResult.Success &&
                           stateResult.StandardOutput.Trim().Equals("up", StringComparison.OrdinalIgnoreCase);

                // Read link speed in Mbps from /sys/class/net/<iface>/speed
                // Returns -1 if interface is down or speed is unknown (common on VPS/virtio-net)
                long speedMbps = 0;
                var speedPath = $"/sys/class/net/{ifaceName}/speed";
                var speedResult = await _executor.ExecuteAsync("cat", speedPath, ct);
                if (speedResult.Success && long.TryParse(speedResult.StandardOutput.Trim(), out var parsedSpeed) && parsedSpeed > 0)
                {
                    speedMbps = parsedSpeed;
                }

                // Fallback: try ethtool when sysfs reports -1 or 0 (VPS/cloud instances)
                if (speedMbps == 0 && isUp)
                {
                    speedMbps = await GetEthtoolSpeedAsync(ifaceName, ct);
                }

                // Read MAC address
                var macPath = $"/sys/class/net/{ifaceName}/address";
                var macResult = await _executor.ExecuteAsync("cat", macPath, ct);
                var mac = macResult.Success ? macResult.StandardOutput.Trim() : "";

                // Read IP address for this interface
                var addrResult = await _executor.ExecuteAsync(
                    "ip", $"-4 -o addr show {ifaceName}", ct);
                var ifaceIp = "";
                if (addrResult.Success)
                {
                    // Format: "2: eth0    inet 192.168.1.5/24 brd ..."
                    var match = Regex.Match(
                        addrResult.StandardOutput, @"inet\s+(\d+\.\d+\.\d+\.\d+)");
                    if (match.Success)
                        ifaceIp = match.Groups[1].Value;
                }

                info.Interfaces.Add(new NetworkInterface
                {
                    Name = ifaceName,
                    MacAddress = mac,
                    IpAddress = ifaceIp,
                    SpeedMbps = speedMbps,
                    IsUp = isUp
                });

                if (isUp && speedMbps > 0)
                {
                    var speedBps = speedMbps * 1_000_000L;
                    if (speedBps > maxSpeedBps)
                        maxSpeedBps = speedBps;
                }
                else if (isUp && !string.IsNullOrEmpty(ifaceIp))
                {
                    hasActiveInterfaceWithoutSpeed = true;
                }
            }

            if (maxSpeedBps > 0)
            {
                info.BandwidthBitsPerSecond = maxSpeedBps;
                _logger.LogInformation(
                    "Network bandwidth: {SpeedMbps} Mbps (from fastest active interface)",
                    maxSpeedBps / 1_000_000);
            }
            else if (hasActiveInterfaceWithoutSpeed)
            {
                // VPS/cloud instances with virtio-net often don't report link speed.
                // Use a conservative 1 Gbps default — virtually all modern servers
                // have at least this, and it prevents null bandwidth from blocking
                // orchestrator features like relay eligibility.
                const long defaultBps = 1_000_000_000L; // 1 Gbps
                info.BandwidthBitsPerSecond = defaultBps;

                // Also update the first active interface that had no speed
                var activeIface = info.Interfaces.FirstOrDefault(i => i.IsUp && i.SpeedMbps == 0);
                if (activeIface != null)
                    activeIface.SpeedMbps = 1000;

                _logger.LogWarning(
                    "Network interfaces do not report link speed (VPS/virtio-net). " +
                    "Using conservative default: 1000 Mbps");
            }
            else
            {
                _logger.LogWarning("Could not determine network bandwidth — no active interfaces with reported speed");
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to discover Linux network interfaces");
        }
    }

    /// <summary>
    /// Try to get interface speed via ethtool. Works on some VPS where sysfs doesn't.
    /// Parses "Speed: 10000Mb/s" or similar from ethtool output.
    /// </summary>
    private async Task<long> GetEthtoolSpeedAsync(string ifaceName, CancellationToken ct)
    {
        try
        {
            var result = await _executor.ExecuteAsync("ethtool", ifaceName, ct);
            if (!result.Success)
                return 0;

            // Parse "Speed: 1000Mb/s" or "Speed: 10000Mb/s"
            var match = Regex.Match(result.StandardOutput, @"Speed:\s*(\d+)\s*Mb/s");
            if (match.Success && long.TryParse(match.Groups[1].Value, out var speedMbps) && speedMbps > 0)
            {
                _logger.LogDebug("ethtool reports {Speed} Mbps for {Interface}", speedMbps, ifaceName);
                return speedMbps;
            }
        }
        catch { /* ethtool may not be installed */ }

        return 0;
    }

    /// <summary>
    /// Find the full path to nvidia-smi by checking common locations and using 'which'
    /// Returns the full path if found, empty string otherwise
    /// </summary>
    private async Task<string> FindNvidiaSmiPathAsync(CancellationToken ct)
    {
        // Common paths for nvidia-smi
        var commonPaths = new[]
        {
            "/usr/bin/nvidia-smi",
            "/usr/local/bin/nvidia-smi",
            "/usr/local/cuda/bin/nvidia-smi",
            "/opt/cuda/bin/nvidia-smi",
            "/usr/lib/wsl/lib/nvidia-smi",  // WSL-specific path
            "C:\\Windows\\System32\\nvidia-smi.exe",
            "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"
        };

        // First, check common paths
        foreach (var path in commonPaths)
        {
            if (File.Exists(path))
            {
                return path;
            }
        }

        // If not found in common paths, try using 'which' (Linux/WSL) or 'where' (Windows)
        try
        {
            var whichCommand = _isWindows ? "where" : "which";
            var result = await _executor.ExecuteAsync(whichCommand, "nvidia-smi", ct);

            if (result.Success && !string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var path = result.StandardOutput.Trim().Split('\n')[0].Trim();
                if (!string.IsNullOrEmpty(path) && File.Exists(path))
                {
                    return path;
                }
            }
        }
        catch
        {
            // Ignore errors from which/where command
        }

        return string.Empty;
    }

    /// <summary>
    /// Detect CPU architecture using platform APIs
    /// Returns: x86_64, aarch64, arm64, etc.
    /// </summary>
    public static string GetArchitecture()
    {
        // Use .NET's built-in architecture detection
        var runtimeArch = RuntimeInformation.ProcessArchitecture;

        return runtimeArch switch
        {
            Architecture.X64 => "x86_64",
            Architecture.Arm64 => "aarch64",
            Architecture.X86 => "i686",
            Architecture.Arm => "armv7l",
            _ => "unknown"
        };
    }

    public static string GetArchitectureNormalised() => GetArchitecture() switch
    {
        "aarch64" or "arm64" => "arm64",
        _ => "amd64"
    };

    public async Task<ResourceSnapshot> GetCurrentSnapshotAsync(CancellationToken ct = default)
    {
        // Skip benchmarking during snapshots - only run during full discovery
        var cpu = await GetCpuInfoAsync(ct, runBenchmark: false);
        var memory = await GetMemoryInfoAsync(ct);
        var storage = await GetStorageInfoAsync(ct);
        var gpus = await GetGpuInfoAsync(ct);

        // ✅ Get compute points from performance evaluation
        var performanceEval = _nodeState.PerformanceEvaluation;
        var totalComputePoints = performanceEval?.TotalComputePoints ?? 0;

        // Operator ceiling for memory: if configured, report it as TotalMemoryBytes
        // so heartbeat discrepancy checks align with orchestrator's TotalResources.
        // Falls back to platform default (90% of physical) if not configured.
        var allocatedMemory = _nodeMetadata.AllocatedMemoryBytes
            ?? (long)(memory.TotalBytes * AllocatedResources.DefaultPercent);
        // Never exceed physical
        allocatedMemory = Math.Min(allocatedMemory, memory.TotalBytes);

        var totalStorageBytes = storage.Sum(s => s.TotalBytes);
        var allocatedStorageBytes = _nodeMetadata.AllocatedStorageBytes;

        // One repository read per snapshot, shared by both consumers below.
        // GetUsedComputePoints and GetGpuUsageFromRepository each used to load the
        // full table themselves, so every snapshot ran two `SELECT *` scans with
        // per-row JSON deserialisation to answer two questions about the same rows —
        // measured at ~17 loads/minute on an idle 3-VM node.
        // Synchronous for the same reason the helpers were: GetCurrentSnapshotAsync
        // can run inside the discovery semaphore and awaiting here risks deadlock.
        List<VmInstance> vms;
        try
        {
            vms = _vmRepository.LoadAllVmsAsync().GetAwaiter().GetResult();
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to read VmRepository for resource snapshot — reporting zero usage");
            vms = new List<VmInstance>();
        }

        // GPU accounting
        var totalGpuVramBytes = gpus.Sum(g => g.MemoryBytes);
        var usedGpuVramBytes = gpus.Sum(g => g.MemoryUsedBytes);
        var allocatedGpus = _nodeMetadata.AllocatedGpuCount ?? gpus.Count;
        var (usedGpus, passthroughVramBytes, proxiedVramBytes) = GetGpuUsageFromRepository(gpus, vms);
        var allocatedGpuVramBytes = passthroughVramBytes + proxiedVramBytes;

        return new ResourceSnapshot
        {
            TotalPhysicalCores = cpu.PhysicalCores,
            TotalVirtualCpuCores = cpu.LogicalCores,
            UsedVirtualCpuCores = cpu.LogicalCores - cpu.AvailableVCpus,
            VirtualCpuUsagePercent = cpu.UsagePercent,

            TotalComputePoints = (int)totalComputePoints,
            AllocatedComputePoints = _nodeMetadata.AllocatedComputePoints ?? 0,
            UsedComputePoints = GetUsedComputePoints(vms),

            TotalMemoryBytes = memory.TotalBytes,
            AllocatedMemoryBytes = allocatedMemory,
            UsedMemoryBytes = memory.UsedBytes,
            HostFreeMemoryBytes = memory.TotalBytes > 0 ? memory.AvailableBytes : null,
            Pressure = HostPressureReader.Read(),

            TotalStorageBytes = totalStorageBytes,
            AllocatedStorageBytes = allocatedStorageBytes ?? 0L,
            UsedStorageBytes = storage.Sum(s => s.UsedBytes),

            TotalGpus = gpus.Count,
            AllocatedGpus = allocatedGpus,
            UsedGpus = usedGpus,

            TotalGpuVramBytes = totalGpuVramBytes,
            AllocatedGpuVramBytes = allocatedGpuVramBytes,
            UsedGpuVramBytes = usedGpuVramBytes,

            SupportsGpuProxy = gpus.Any(g => g.IsAvailableForProxiedSharing),
            SupportsGpuPassthrough = gpus.Any(g => g.IsAvailableForPassthrough),
        };
    }

    private static long ParseMemoryValue(string value)
    {
        var parts = value.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0 || !long.TryParse(parts[0], out var num)) return 0;
        var unit = parts.Length > 1 ? parts[1].ToLower() : "kb";
        return unit switch
        {
            "kb" => num * 1024,
            "mb" => num * 1024 * 1024,
            "gb" => num * 1024 * 1024 * 1024,
            _ => num * 1024
        };
    }

    private static string? ExtractJsonValue(string json, string key)
    {
        var pattern = $"\"{key}\"\\s*:\\s*\"?([^,\"\\}}\\]]+)\"?";
        var match = Regex.Match(json, pattern, RegexOptions.IgnoreCase);
        return match.Success ? match.Groups[1].Value.Trim() : null;
    }

    private static List<string> SplitJsonArray(string json)
    {
        var items = new List<string>();
        var depth = 0;
        var start = -1;

        for (var i = 0; i < json.Length; i++)
        {
            if (json[i] == '{') { if (depth++ == 0) start = i; }
            else if (json[i] == '}') { if (--depth == 0 && start >= 0) { items.Add(json.Substring(start, i - start + 1)); start = -1; } }
        }

        return items;
    }

    /// <summary>
    /// Sum compute points from non-deleted VMs in the local SQLite database.
    /// Uses VmRepository (lightweight SQLite) instead of IVmManager (requires
    /// libvirt connection) to avoid initialization deadlock — IVmManager is
    /// not safe to resolve during early DI construction.
    /// </summary>
    private static int GetUsedComputePoints(IReadOnlyList<VmInstance> vms)
        => vms
            .Where(v => v.Status != VmStatus.Deleted)
            .Sum(v => v.Spec.ComputePointCost);

    /// <summary>
    /// Single VmRepository query that produces the PCI-address → VM-ID map
    /// for all currently active Passthrough GPU assignments.
    /// Both GetGpuUsageFromRepository (snapshot) and GetActivePassthroughAssignments
    /// (interface) delegate here so the query is never duplicated.
    /// </summary>
    private IReadOnlyDictionary<string, string> LoadActivePassthroughAssignments()
    {
        try
        {
            var vms = _vmRepository.LoadAllVmsAsync().GetAwaiter().GetResult();
            return vms
                .Where(v =>
                    v.Spec.GpuMode == GpuMode.Passthrough
                    && !string.IsNullOrEmpty(v.Spec.GpuPciAddress)
                    && v.Status is not (VmStatus.Deleted or VmStatus.Stopped or VmStatus.Error))
                .ToDictionary(
                    v => v.Spec.GpuPciAddress!,
                    v => v.VmId,
                    StringComparer.OrdinalIgnoreCase);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "Failed to load active passthrough GPU assignments from VmRepository");
            return new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        }
    }

    // Interface implementation — consumed by CommandProcessorService on startup.
    public IReadOnlyDictionary<string, string> GetActivePassthroughAssignments()
        => LoadActivePassthroughAssignments();

    /// <summary>
    /// Single VmRepository query covering both Passthrough and Proxied GPU VMs.
    /// Returns UsedGpus (physical GPUs in passthrough), PassthroughVramBytes
    /// (full GPU VRAM per assigned address), and ProxiedVramBytes (sum of
    /// GpuVramBytes quotas across active proxied VMs).
    /// Called from GetCurrentSnapshotAsync — synchronous to avoid deadlock
    /// with the discovery semaphore, consistent with GetUsedComputePoints.
    /// </summary>
    private static (int UsedGpus, long PassthroughVramBytes, long ProxiedVramBytes)
        GetGpuUsageFromRepository(List<GpuInfo> gpus, IReadOnlyList<VmInstance> vms)
    {
        var active = vms
            .Where(v => v.Status is not
                (VmStatus.Deleted or VmStatus.Stopped or VmStatus.Error))
            .ToList();

        // Passthrough: full GPU VRAM for each physically assigned GPU.
        var assignedPci = active
            .Where(v => v.Spec.GpuMode == GpuMode.Passthrough
                     && !string.IsNullOrEmpty(v.Spec.GpuPciAddress))
            .Select(v => v.Spec.GpuPciAddress!)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        var passthroughVram = gpus
            .Where(g => assignedPci.Contains(g.PciAddress))
            .Sum(g => g.MemoryBytes);

        // Proxied: sum of operator-set VRAM quotas carried on VmSpec.
        var proxiedVram = active
            .Where(v => v.Spec.GpuMode == GpuMode.Proxied
                     && v.Spec.GpuVramBytes > 0)
            .Sum(v => v.Spec.GpuVramBytes!.Value);

        return (assignedPci.Count, passthroughVram, proxiedVram);
    }

    // =========================================================================
    // Container Runtime Detection
    // =========================================================================

    /// <summary>
    /// Detect available container runtimes (docker, podman)
    /// </summary>
    private async Task<List<string>> DetectContainerRuntimesAsync(CancellationToken ct)
    {
        var runtimes = new List<string>();

        if (_isWindows) return runtimes;

        try
        {
            var dockerResult = await _executor.ExecuteAsync("docker", "info --format '{{.ServerVersion}}'", ct);
            if (dockerResult.Success && !string.IsNullOrWhiteSpace(dockerResult.StandardOutput))
            {
                runtimes.Add("docker");
                _logger.LogInformation("Docker detected: version {Version}",
                    dockerResult.StandardOutput.Trim().Trim('\''));
            }
        }
        catch
        {
            _logger.LogDebug("Docker not available");
        }

        return runtimes;
    }

    /// <summary>
    /// Detect NVIDIA Container Toolkit (nvidia-docker / nvidia runtime)
    /// </summary>
    private async Task<bool> DetectNvidiaContainerRuntimeAsync(CancellationToken ct)
    {
        if (_isWindows) return false;

        try
        {
            // Check if docker has nvidia runtime
            var result = await _executor.ExecuteAsync(
                "docker", "info --format '{{.Runtimes}}'", ct);

            if (result.Success && result.StandardOutput.Contains("nvidia"))
            {
                _logger.LogInformation("NVIDIA Container Toolkit detected (nvidia runtime available)");
                return true;
            }

            // Fallback: check if nvidia-container-toolkit is installed
            var toolkitResult = await _executor.ExecuteAsync(
                "which", "nvidia-container-runtime", ct);

            if (toolkitResult.Success)
            {
                _logger.LogInformation("NVIDIA Container Runtime found at: {Path}",
                    toolkitResult.StandardOutput.Trim());
                return true;
            }

            // Fallback: try running a test container
            var testResult = await _executor.ExecuteAsync(
                "docker", "run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi",
                TimeSpan.FromSeconds(30), ct);

            if (testResult.Success)
            {
                _logger.LogInformation("NVIDIA GPU container support verified via test container");
                return true;
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "NVIDIA container runtime detection failed");
        }

        return false;
    }

    /// <summary>
    /// Detect IOMMU group for a GPU by reading sysfs.
    /// Sets IsIommuEnabled, IommuGroup, and IsAvailableForPassthrough on the GpuInfo.
    /// </summary>
    private void DetectIommuGroup(GpuInfo gpu)
    {
        try
        {
            // Normalize PCI address: nvidia-smi may return "00000000:01:00.0",
            // sysfs uses "0000:01:00.0" (4-char domain prefix)
            var pciAddr = NormalizePciAddress(gpu.PciAddress);

            var iommuGroupPath = $"/sys/bus/pci/devices/{pciAddr}/iommu_group";

            if (!Directory.Exists(iommuGroupPath) && !File.Exists(iommuGroupPath))
            {
                // No IOMMU group symlink → IOMMU not enabled for this device
                _logger.LogDebug(
                    "GPU {Model} ({PciAddr}): No IOMMU group found (IOMMU may not be enabled in BIOS/kernel)",
                    gpu.Model, pciAddr);
                return;
            }

            // The iommu_group is a symlink like:
            // /sys/bus/pci/devices/0000:01:00.0/iommu_group -> ../../../../kernel/iommu_groups/1
            // Resolve the symlink to get the group number from the target path
            var linkTarget = Directory.ResolveLinkTarget(iommuGroupPath, returnFinalTarget: true);
            var groupNumber = linkTarget != null
                ? Path.GetFileName(linkTarget.FullName)
                : Path.GetFileName(new DirectoryInfo(iommuGroupPath).FullName);

            gpu.IsIommuEnabled = true;
            gpu.IommuGroup = groupNumber;

            // Check if vfio-pci kernel module is available
            var vfioAvailable = Directory.Exists("/sys/module/vfio_pci")
                             || File.Exists("/sys/module/vfio_pci");

            gpu.IsAvailableForPassthrough = vfioAvailable;

            _logger.LogInformation(
                "GPU {Model} ({PciAddr}): IOMMU group {Group}, VFIO passthrough {Status}",
                gpu.Model, pciAddr, groupNumber,
                gpu.IsAvailableForPassthrough ? "available" : "unavailable (vfio-pci module not loaded)");
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "IOMMU detection failed for GPU {Model} ({PciAddr})",
                gpu.Model, gpu.PciAddress);
        }
    }

    /// <summary>
    /// Normalize a PCI address to the sysfs 4-char domain format (0000:XX:XX.X).
    /// nvidia-smi sometimes returns 8-char domains (00000000:XX:XX.X).
    /// </summary>
    internal static string NormalizePciAddress(string pciAddress)
    {
        if (string.IsNullOrEmpty(pciAddress))
            return pciAddress;

        var trimmed = pciAddress.Trim();

        // nvidia-smi format: "00000000:01:00.0" → sysfs expects "0000:01:00.0"
        // Standard format is domain:bus:device.function where domain is 4 hex chars
        var colonIdx = trimmed.IndexOf(':');
        if (colonIdx > 4)
        {
            // Domain is longer than 4 chars, take last 4
            trimmed = trimmed[(colonIdx - 4)..];
        }

        return trimmed;
    }

    /// <summary>
    /// Synchronous WSL detection — safe to call from static or non-async contexts.
    /// Reads /proc/version and checks for /dev/dxg.
    /// </summary>
    public static bool IsWsl()
    {
        try
        {
            if (File.Exists("/proc/version"))
            {
                var version = File.ReadAllText("/proc/version");
                if (version.Contains("microsoft", StringComparison.OrdinalIgnoreCase) ||
                    version.Contains("WSL", StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return File.Exists("/dev/dxg");
        }
        catch { return false; }
    }

    /// <summary>
    /// Detect if running inside WSL2 (Windows Subsystem for Linux)
    /// </summary>
    private async Task<bool> IsWslEnvironmentAsync(CancellationToken ct)
    {
        if (_isWindows) return false;

        try
        {
            // Check /proc/version for WSL indicators
            if (File.Exists("/proc/version"))
            {
                var version = await File.ReadAllTextAsync("/proc/version", ct);
                if (version.Contains("microsoft", StringComparison.OrdinalIgnoreCase) ||
                    version.Contains("WSL", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }

            // Check for WSL-specific device
            if (File.Exists("/dev/dxg"))
            {
                return true;
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "WSL detection check failed");
        }

        return false;
    }
}