using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Reports configured hardware (Sim:CpuCores, Sim:MemoryGb, ...) instead of probing
/// the machine. KVM is reported available, the node is reported directly reachable
/// on its configured public IP (Node:PublicIp), and nothing runs a benchmark.
///
/// The snapshot follows the real ResourceDiscoveryService.GetCurrentSnapshotAsync:
/// compute points come from the orchestrator's performance evaluation, allocations
/// from node metadata, used compute points from the VM repository. Memory and
/// storage "used" are derived from the simulated VMs' specs.
/// </summary>
public sealed class SimulatedResourceDiscovery : IResourceDiscoveryService
{
    private readonly SimOptions _sim;
    private readonly INodeStateService _nodeState;
    private readonly INodeMetadataService _nodeMetadata;
    private readonly IServiceProvider _services;
    private HardwareInventory? _inventory;

    public SimulatedResourceDiscovery(
        IOptions<SimOptions> sim, INodeStateService nodeState,
        INodeMetadataService nodeMetadata, IServiceProvider services)
    {
        _sim = sim.Value;
        _nodeState = nodeState;
        _nodeMetadata = nodeMetadata;
        _services = services;   // IVmManager resolved lazily: it depends on this service's consumers
    }

    private const long Gb = 1024L * 1024 * 1024;

    public Task<HardwareInventory?> GetInventoryCachedAsync(CancellationToken ct = default)
    {
        _inventory ??= Build();
        _nodeMetadata.UpdateInventory(_inventory);
        _nodeState.SetDiscoveryComplete();
        return Task.FromResult<HardwareInventory?>(_inventory);
    }

    public async Task<HardwareInventory> DiscoverAllAsync(CancellationToken ct = default)
    {
        _inventory = Build();
        return (await GetInventoryCachedAsync(ct))!;
    }

    private HardwareInventory Build() => new()
    {
        NodeId = _nodeMetadata.NodeId,
        Cpu = Cpu(),
        Memory = Memory(),
        Storage = Storage(),
        Network = Network(),
        Gpus = new List<GpuInfo>(),
        SupportsGpu = false,
        KvmAvailable = true,
        IsWsl2 = false,
        CollectedAt = DateTime.UtcNow,
    };

    private CpuInfo Cpu() => new()
    {
        Model = "DeCloud Simulated CPU",
        Architecture = "x86_64",
        PhysicalCores = _sim.CpuCores,
        LogicalCores = _sim.CpuCores,
        FrequencyMhz = 3000,
        Flags = new List<string> { "vmx" },
        SupportsVirtualization = true,
        AvailableVCpus = _sim.CpuCores,
        BenchmarkScore = _sim.BenchmarkScore,
    };

    private MemoryInfo Memory()
    {
        var used = ActiveVms().Sum(v => v.Spec.MemoryBytes);
        return new MemoryInfo
        {
            TotalBytes = _sim.MemoryGb * Gb,
            UsedBytes = used,
            AvailableBytes = Math.Max(0, _sim.MemoryGb * Gb - used),
        };
    }

    private List<StorageInfo> Storage()
    {
        var used = ActiveVms().Sum(v => v.Spec.DiskBytes);
        return new List<StorageInfo>
        {
            new()
            {
                DevicePath = "/dev/simdisk",
                MountPoint = "/var/lib/decloud",
                FileSystem = "ext4",
                Type = StorageType.SSD,
                TotalBytes = _sim.StorageGb * Gb,
                UsedBytes = used,
                AvailableBytes = Math.Max(0, _sim.StorageGb * Gb - used),
            },
        };
    }

    private NetworkInfo Network()
    {
        var ip = _nodeMetadata.PublicIp ?? "127.0.0.1";
        return new NetworkInfo
        {
            PublicIp = ip,
            PrivateIp = ip,
            NatType = NatType.None,                      // public == private: directly reachable
            BandwidthBitsPerSecond = _sim.BandwidthMbps * 1_000_000,
            IsInternetReachable = true,
            IsOrchestratorReachable = true,
            Interfaces = new List<DeCloud.Shared.Models.NetworkInterface>
            {
                new() { Name = "eth0", IpAddress = ip, SpeedMbps = _sim.BandwidthMbps, IsUp = true },
            },
        };
    }

    public Task<CpuInfo> GetCpuInfoAsync(CancellationToken ct = default, bool runBenchmark = true) => Task.FromResult(Cpu());
    public Task<MemoryInfo> GetMemoryInfoAsync(CancellationToken ct = default) => Task.FromResult(Memory());
    public Task<List<StorageInfo>> GetStorageInfoAsync(CancellationToken ct = default) => Task.FromResult(Storage());
    public long GetFreeDiskBytes(string path) => Storage().Sum(s => s.AvailableBytes);
    public Task<List<GpuInfo>> GetGpuInfoAsync(CancellationToken ct = default, bool forceRecheck = false) => Task.FromResult(new List<GpuInfo>());
    public Task<NetworkInfo> GetNetworkInfoAsync(CancellationToken ct = default) => Task.FromResult(Network());
    public IReadOnlyDictionary<string, string> GetActivePassthroughAssignments() => new Dictionary<string, string>();

    public Task<ResourceSnapshot> GetCurrentSnapshotAsync(CancellationToken ct = default)
    {
        var vms = ActiveVms();
        var memory = Memory();
        var storage = Storage();
        var allocatedMemory = Math.Min(
            _nodeMetadata.AllocatedMemoryBytes ?? (long)(memory.TotalBytes * AllocatedResources.DefaultPercent),
            memory.TotalBytes);
        var usedVcpus = vms.Sum(v => v.Spec.VirtualCpuCores);

        return Task.FromResult(new ResourceSnapshot
        {
            TotalPhysicalCores = _sim.CpuCores,
            TotalVirtualCpuCores = _sim.CpuCores,
            UsedVirtualCpuCores = Math.Min(usedVcpus, _sim.CpuCores),
            VirtualCpuUsagePercent = 0,

            TotalComputePoints = (int)(_nodeState.PerformanceEvaluation?.TotalComputePoints ?? 0),
            AllocatedComputePoints = _nodeMetadata.AllocatedComputePoints ?? 0,
            UsedComputePoints = vms.Sum(v => v.Spec.ComputePointCost),

            TotalMemoryBytes = memory.TotalBytes,
            AllocatedMemoryBytes = allocatedMemory,
            UsedMemoryBytes = memory.UsedBytes,
            HostFreeMemoryBytes = memory.AvailableBytes,

            TotalStorageBytes = storage.Sum(s => s.TotalBytes),
            AllocatedStorageBytes = _nodeMetadata.AllocatedStorageBytes ?? 0L,
            UsedStorageBytes = storage.Sum(s => s.UsedBytes),
        });
    }

    private List<VmInstance> ActiveVms() =>
        _services.GetRequiredService<IVmManager>().GetAllVms()
            .Where(v => v.Status != VmStatus.Deleted)
            .ToList();
}
