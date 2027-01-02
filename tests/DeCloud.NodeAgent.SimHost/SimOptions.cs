namespace DeCloud.NodeAgent.SimHost;

/// <summary>
/// Settings for one simulated node, bound from the "Sim" configuration section
/// (environment variables Sim__OperatorPrivateKey, Sim__CpuCores, ...).
/// Everything else (OrchestratorClient:BaseUrl, Node:PublicIp, Node:Name,
/// Libvirt:VmStoragePath, ...) is the real NodeAgent's own configuration.
/// </summary>
public sealed class SimOptions
{
    /// <summary>
    /// Throwaway operator key. The sim host signs the node declaration with it,
    /// exactly as an operator does with `decloud register`. Required.
    /// </summary>
    public string OperatorPrivateKey { get; set; } = string.Empty;

    // Fake hardware reported by SimulatedResourceDiscovery.
    public int CpuCores { get; set; } = 4;
    public int MemoryGb { get; set; } = 8;
    public int StorageGb { get; set; } = 80;
    // What the orchestrator's speed test measures too (SimulatedLine).
    // 40 Mbps keeps a simulated node below the orchestrator's relay threshold
    // (ObligationEligibility.RelayMinBandwidthBps = 50 Mbps). A relay needs a real
    // WireGuard server inside a real VM, which the simulated stack cannot provide.
    // Raise it only when testing relay assignment itself.
    public long BandwidthMbps { get; set; } = 40;

    /// <summary>Seconds a simulated VM spends in Provisioning before it is Running and ready.</summary>
    public int VmBootSeconds { get; set; } = 3;

    // Disk replication (SimulatedReplication). Used only when StorageGb is 100 or more,
    // the orchestrator's threshold for the BlockStore obligation.
    /// <summary>Different 1 MB blocks on the disk of each replicated VM.</summary>
    public int VmDiskBlocks { get; set; } = 100;
    /// <summary>Time from a VM being ready to its blocks being reported: the first copy takes a while.</summary>
    public int FirstSyncSeconds { get; set; } = 30;
    /// <summary>Invented peers that the DHT names for every block, on top of the other nodes.</summary>
    public int BlockCopies { get; set; } = 5;
    /// <summary>Time until a new VM has its disk from a snapshot: longer than from one heartbeat to the next.</summary>
    public int DiskBuildSeconds { get; set; } = 25;
    /// <summary>Time a block store that replaced an earlier one stays empty before it has all blocks again.</summary>
    public int RefillSeconds { get; set; } = 60;

    /// <summary>VM ids whose next create should fail, comma-separated (failure injection for tests).</summary>
    public string FailCreateFor { get; set; } = string.Empty;

    /// <summary>A VM never starts with exactly this many CPU cores as its new size (failure injection for tests). 0: off.</summary>
    public int FailResizeToCores { get; set; }
}
