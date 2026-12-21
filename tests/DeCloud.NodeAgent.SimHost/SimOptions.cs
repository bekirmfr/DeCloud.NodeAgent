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
    public int BenchmarkScore { get; set; } = 1000;
    public int MemoryGb { get; set; } = 8;
    public int StorageGb { get; set; } = 80;
    // 40 Mbps keeps a simulated node below the orchestrator's relay threshold
    // (ObligationEligibility.RelayMinBandwidthBps = 50 Mbps). A relay needs a real
    // WireGuard server inside a real VM, which the simulated stack cannot provide.
    // Raise it only when testing relay assignment itself.
    public long BandwidthMbps { get; set; } = 40;

    /// <summary>Seconds a simulated VM spends in Provisioning before it is Running and ready.</summary>
    public int VmBootSeconds { get; set; } = 3;

    /// <summary>VM ids whose next create should fail, comma-separated (failure injection for tests).</summary>
    public string FailCreateFor { get; set; } = string.Empty;
}
