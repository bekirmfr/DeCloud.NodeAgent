using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Core.Interfaces;

/// <summary>
/// Handles node registration with the orchestrator
/// </summary>
public interface INodeRegistrationService
{
    Task<RegistrationResult> RegisterAsync(CancellationToken ct = default);
}

public class RegistrationResult
{
    public bool IsSuccess { get; init; }
    public string? NodeId { get; init; }
    public string? ApiKey { get; init; }
    public AgentSchedulingConfig? SchedulingConfig { get; init; }
    public string? Error { get; init; }

    public static RegistrationResult Success(string nodeId, string apiKey) =>
        new() { IsSuccess = true, NodeId = nodeId, ApiKey = apiKey};

    public static RegistrationResult Failure(string error) =>
        new() { IsSuccess = false, Error = error };
}

/// <summary>
/// Discovers and monitors local hardware resources
/// </summary>
public interface IResourceDiscoveryService
{
    Task<HardwareInventory?> GetInventoryCachedAsync(CancellationToken ct = default);
    Task<HardwareInventory> DiscoverAllAsync(CancellationToken ct = default);
    Task<CpuInfo> GetCpuInfoAsync(CancellationToken ct = default);
    Task<MemoryInfo> GetMemoryInfoAsync(CancellationToken ct = default);
    Task<List<StorageInfo>> GetStorageInfoAsync(CancellationToken ct = default);
    /// <summary>Free bytes on the disk that holds <paramref name="path"/>.</summary>
    long GetFreeDiskBytes(string path);
    Task<List<GpuInfo>> GetGpuInfoAsync(CancellationToken ct = default, bool forceRecheck = false);
    Task<NetworkInfo> GetNetworkInfoAsync(CancellationToken ct = default);
    Task<ResourceSnapshot> GetCurrentSnapshotAsync(CancellationToken ct = default);
    /// <summary>
    /// Returns the PCI-address → VM-ID map of GPUs currently assigned to
    /// active Passthrough VMs, derived from VmRepository.
    /// Shared between ResourceDiscoveryService (snapshot GPU accounting)
    /// and CommandProcessorService (assignment pool hydration on startup)
    /// to avoid duplicate VmRepository queries for the same data.
    /// </summary>
    IReadOnlyDictionary<string, string> GetActivePassthroughAssignments();
}

/// <summary>
/// Manages VM lifecycle via libvirt/virsh
/// </summary>
public interface IVmManager
{
    Task<VmOperationResult> CreateVmAsync(VmSpec spec, string? password = null, CancellationToken ct = default);
    Task<VmOperationResult> StartVmAsync(string vmId, CancellationToken ct = default);

    /// <summary>
    /// Changes a VM that is off to this size and starts it. If it doesn't start, it has its
    /// old size again and stays off.
    /// </summary>
    Task<VmOperationResult> StartVmAsync(string vmId, VmSize size, CancellationToken ct = default);

    /// <summary>Starts a VM that is off with the disk that <c>VmSnapshots</c> built. If that fails, it keeps its own.</summary>
    Task<VmOperationResult> StartVmFromSnapshotAsync(string vmId, string snapshotId, CancellationToken ct = default) =>
        Task.FromResult(VmOperationResult.Fail(vmId, "This VM can't go back to a snapshot", "NOT_SUPPORTED"));
    Task<VmOperationResult> StopVmAsync(string vmId, bool force = false, CancellationToken ct = default);
    Task<VmOperationResult> RestartVmAsync(string vmId, bool force = false, CancellationToken ct = default);
    Task<VmOperationResult> DeleteVmAsync(string vmId, CancellationToken ct = default);
    Task<VmOperationResult> PauseVmAsync(string vmId, CancellationToken ct = default);
    Task<VmOperationResult> ResumeVmAsync(string vmId, CancellationToken ct = default);
    
    Task<VmInstance?> GetVmAsync(string vmId, CancellationToken ct = default);
    /// <summary>
    /// The random id Linux gives itself at every boot, read through the VM's guest agent.
    /// Null when the VM doesn't answer or doesn't allow it.
    /// </summary>
    Task<string?> GetBootIdAsync(string vmId, CancellationToken ct = default);
    /// <summary>Every VM of this node, except those set aside (see VmInstance.IsSetAside).</summary>
    IReadOnlyCollection<VmInstance> GetAllVms(VmRole? vmRole = null, Shared.Enums.VmStatus? vmState = null);
    IReadOnlyCollection<VmInstance> GetSetAsideVms();
    /// <summary>Set a system VM aside, or make it the one of its role again.</summary>
    Task SetAsideAsync(string vmId, bool aside, CancellationToken ct = default);
    /// <summary>
    /// True once the manager has loaded every VM this node owns, so GetAllVms is the
    /// complete list. Before that (just after an agent restart) an empty list means
    /// "not loaded yet", not "no VMs".
    /// </summary>
    bool IsVmListComplete { get; }
    IReadOnlyCollection<VmInstance> GetSystemVms(Shared.Enums.VmStatus? vmState = null);
    IReadOnlyCollection<VmInstance> GetRunningVms();
    VmInstance? GetRunningSystemVm(VmRole? vmRole = null);
    Task<VmResourceUsage> GetVmUsageAsync(string vmId, CancellationToken ct = default);
    Task ReconcileAllWithLibvirtAsync(CancellationToken ct = default);
    /// <summary>
    /// False only when the hypervisor says that it has no such VM. Without a clear
    /// answer this is true, because callers forget a VM that doesn't exist.
    /// </summary>
    Task<bool> VmExistsAsync(string vmId, CancellationToken ct = default);

    /// <summary>
    /// Enable or disable libvirt autostart for a VM's domain (persisted). Held VMs get
    /// autostart disabled so a host/libvirtd restart does not bring them back up while
    /// the orchestrator is unavailable to re-enforce the hold.
    /// </summary>
    Task<bool> SetAutostartAsync(string vmId, bool enabled, CancellationToken ct = default);

    /// <summary>
    /// Set/clear the persisted compliance hold. Held VMs are refused by Start/Restart and
    /// have libvirt autostart disabled, so neither a background actor nor a host restart
    /// can revive them. Released VMs get autostart restored.
    /// </summary>
    Task<bool> SetComplianceHoldAsync(string vmId, bool held, CancellationToken ct = default);
    Task<string?> GetVmIpAddressAsync(string vmId, CancellationToken ct = default);
    /// <summary>
    /// Apply CPU quota cap to a running VM
    /// </summary>
    Task<bool> ApplyQuotaCapAsync(
        VmInstance vm,
        int quotaMicroseconds,
        int periodMicroseconds = 100000,
        CancellationToken ct = default);
}

/// <summary>
/// Result of <see cref="IImageManager.EnsureImageAvailableAsync"/>. Carries
/// the local file path AND the SHA256 of the cached bytes so the caller can
/// record the hash back into <c>VmSpec.BaseImageHash</c> for the
/// orchestrator heartbeat round-trip. See BASE_IMAGE_DESIGN.md §4.3/§4.5.
/// </summary>
/// <param name="LocalPath">Path to the cached base image on disk
///   (content-addressed: <c>{cache}/{Sha256}.img</c>).</param>
/// <param name="Sha256">Lower-case hex SHA256 of the cached bytes.</param>
public sealed record EnsureImageResult(string LocalPath, string Sha256);

/// <summary>
/// Manages base VM images (download, cache, verify)
/// </summary>
public interface IImageManager
{
    Task<EnsureImageResult> EnsureImageAvailableAsync(string imageUrl, string expectedHash, CancellationToken ct = default);
    Task<bool> VerifyImageAsync(string imagePath, string expectedHash, CancellationToken ct = default);
    Task<string> CreateOverlayDiskAsync(string baseImagePath, string vmId, long sizeBytes, CancellationToken ct = default);
    Task DeleteDiskAsync(string diskPath, CancellationToken ct = default);
    Task<List<CachedImage>> GetCachedImagesAsync(CancellationToken ct = default);
    Task PruneUnusedImagesAsync(TimeSpan maxAge, CancellationToken ct = default);

    /// <summary>Active image downloads. Empty when idle.</summary>
    IReadOnlyDictionary<string, ImageDownloadProgress> ActiveDownloads { get; }

    /// <summary>Associate a VM ID with an upcoming download for progress tracking.</summary>
    void TrackDownload(string vmId, string imageUrl);
}

public record ImageDownloadProgress(
    string VmId,
    string ImageUrl,
    long DownloadedBytes,
    long TotalBytes,
    int PercentComplete);

public class CachedImage
{
    public string Url { get; set; } = string.Empty;
    public string LocalPath { get; set; } = string.Empty;
    public string Hash { get; set; } = string.Empty;
    public long SizeBytes { get; set; }
    public DateTime DownloadedAt { get; set; }
    public DateTime LastUsedAt { get; set; }
}

/// <summary>
/// Manages WireGuard overlay network
/// </summary>
public interface INetworkManager
{
    /// <summary>
    /// Get the node's WireGuard public key
    /// </summary>
    Task<string> GetWireGuardPublicKeyAsync(CancellationToken ct = default);

    /// <summary>
    /// Add a peer to a specific WireGuard interface
    /// </summary>
    /// <param name="interfaceName">WireGuard interface name (e.g., wg-relay, wg-hub, wg-relay-server)</param>
    /// <param name="publicKey">Peer's WireGuard public key</param>
    /// <param name="endpoint">Peer's endpoint (IP:port)</param>
    /// <param name="allowedIps">Comma-separated list of allowed IPs</param>
    Task AddPeerAsync(
        string interfaceName,
        string publicKey,
        string endpoint,
        string allowedIps,
        CancellationToken ct = default);

    /// <summary>
    /// Remove a peer from a specific WireGuard interface
    /// </summary>
    /// <param name="interfaceName">WireGuard interface name (e.g., wg-relay, wg-hub, wg-relay-server)</param>
    /// <param name="publicKey">Peer's WireGuard public key</param>
    Task RemovePeerAsync(
        string interfaceName,
        string publicKey,
        CancellationToken ct = default);

    /// <summary>
    /// Get all peers from a specific WireGuard interface
    /// </summary>
    /// <param name="interfaceName">WireGuard interface name (e.g., wg-relay, wg-hub, wg-relay-server)</param>
    Task<List<WireGuardPeer>> GetPeersAsync(
        string interfaceName,
        CancellationToken ct = default);

    /// <summary>
    /// Create network interface for a VM
    /// </summary>
    Task<string> CreateVmNetworkAsync(
        string vmId,
        VmNetworkConfig config,
        CancellationToken ct = default);

    /// <summary>
    /// Delete network interface for a VM
    /// </summary>
    Task DeleteVmNetworkAsync(
        string vmId,
        CancellationToken ct = default);

    /// <summary>
    /// Start a WireGuard interface using wg-quick
    /// </summary>
    /// <param name="interfaceName">Interface name to start (e.g., wg-relay, wg-hub)</param>
    Task<bool> StartWireGuardInterfaceAsync(
        string interfaceName,
        CancellationToken ct = default);
}

public class WireGuardPeer
{
    public string PublicKey { get; set; } = string.Empty;
    public string Endpoint { get; set; } = string.Empty;
    public string AllowedIps { get; set; } = string.Empty;
    public DateTime? LastHandshake { get; set; }
    public long TransferRx { get; set; }
    public long TransferTx { get; set; }
}

/// <summary>
/// What the orchestrator holds of a VM's block list. ConfirmedVersion is the one a lost
/// VM is rebuilt from: 0 if there is none, null if the orchestrator is too old to say.
/// </summary>
public record ManifestReceipt(int Version, int? ConfirmedVersion);

/// <summary>
/// Communication with the orchestration layer
/// </summary>
public interface IOrchestratorClient
{
    /// <summary>Reads who this node is and its login, from this machine only.</summary>
    Task InitializeAsync(CancellationToken ct = default);
    /// <summary>
    /// Gets the evaluation, scheduling settings and allocation that the orchestrator holds. Takes
    /// minutes when it doesn't answer, so nothing may wait for it: until then, what is on disk counts.
    /// </summary>
    Task FetchStateAsync(CancellationToken ct = default);
    string? NodeId { get; }

    string? WalletAddress { get; }
    /// <summary>
    /// Push resource allocation percentages to orchestrator.
    /// Endpoint: POST /api/nodes/{id}/allocate
    /// </summary>
    Task<NodeAllocateResponse?> AllocateAsync(
        NodeAllocateRequest request,
        CancellationToken ct = default);

    Task<RegistrationResult> RegisterWithPendingAuthAsync(CancellationToken ct = default);
    Task<RegistrationResult> RegisterNodeAsync(NodeRegistrationRequest registration, CancellationToken ct = default);
    Task<bool> SendHeartbeatAsync(Heartbeat heartbeat, CancellationToken ct = default);

    Task<List<PendingCommand>> GetPendingCommandsAsync(CancellationToken ct = default);
    /// <summary>
    /// Fetch pending commands from orchestrator via dedicated endpoint
    /// Used by hybrid push-pull command delivery system
    /// </summary>
    Task<List<PendingCommand>> FetchPendingCommandsAsync(CancellationToken ct = default);
    Task<bool> AcknowledgeCommandAsync(string commandId, bool success, string? errorMessage, string? data = null, CancellationToken ct = default);
    HeartbeatDto? GetLastHeartbeat();
    Task ReloadCredentialsAsync(CancellationToken ct = default);
    /// <summary>
    /// Get node summary information from orchestrator.
    /// Endpoint: GET /api/nodes/me
    /// </summary>
    /// <remarks>
    /// Returns node status, region, public IP, registration date, and agent version.
    /// Useful for verifying orchestrator's view of this node matches local state.
    /// </remarks>
    Task<NodeSummaryResponse?> GetNodeSummaryAsync(CancellationToken ct = default);

    /// <summary>
    /// Get current scheduling configuration from orchestrator.
    /// Endpoint: GET /api/nodes/me/config
    /// </summary>
    /// <remarks>
    /// Returns the authoritative scheduling config including:
    /// - Baseline benchmark score
    /// - Overcommit ratios per tier
    /// - Tier configurations
    /// Use this for on-demand config refresh outside heartbeat cycle.
    /// </remarks>
    Task<AgentSchedulingConfig?> GetSchedulingConfigAsync(CancellationToken ct = default);

    /// <summary>
    /// Get node performance evaluation and tier eligibility.
    /// Endpoint: GET /api/nodes/me/performance
    /// </summary>
    /// <remarks>
    /// Returns orchestrator's evaluation of this node including:
    /// - The processor's score, as the orchestrator measured it
    /// - Points per core calculation
    /// - Eligible tiers and their capabilities
    /// - Highest eligible tier
    /// </remarks>
    Task<NodePerformanceEvaluation?> GetPerformanceEvaluationAsync(CancellationToken ct = default);

    /// <summary>
    /// Get node capacity and current allocation status.
    /// Endpoint: GET /api/nodes/me/capacity
    /// </summary>
    /// <remarks>
    /// Returns detailed capacity information including:
    /// - Physical resources (cores, memory, storage)
    /// - Total compute points available
    /// - Current allocations and availability
    /// - Per-VM breakdown
    /// </remarks>
    Task<NodeCapacityResponse?> GetCapacityAsync(CancellationToken ct = default);

    /// <summary>
    /// Get the orchestrator's stored allocation for this node.
    /// Endpoint: GET /api/nodes/me/allocation
    /// </summary>
    /// <remarks>
    /// Returns the operator-configured percentages and resolved absolute
    /// values. Called at startup to re-hydrate AllocationResolvedAt and
    /// AllocatedResources from authoritative orchestrator state — the local
    /// cache at /etc/decloud/allocation-resolved.json is now a fallback,
    /// not the source of truth.
    /// </remarks>
    Task<NodeAllocateResponse?> GetAllocationAsync(CancellationToken ct = default);

    /// <summary>
    /// Evaluate node: let the orchestrator measure it, receive obligations, persist all state.
    /// Primary lifecycle step between register and login.
    /// Endpoint: POST /api/nodes/me/evaluate
    /// </summary>
    Task<EvaluateNodeResponse?> EvaluateNodeAsync(CancellationToken ct = default);

    /// <summary>
    /// Synchronize all node state from orchestrator.
    /// Calls multiple /api/nodes/me endpoints to refresh local state.
    /// </summary>
    /// <remarks>
    /// This is a convenience method that fetches:
    /// 1. Scheduling configuration
    /// 2. Performance evaluation
    /// 3. Node summary
    /// 
    /// Use on startup or after extended disconnection to ensure
    /// local state matches orchestrator's authoritative view.
    /// </remarks>
    Task<NodeSyncResult> SyncWithOrchestratorAsync(CancellationToken ct = default);

    Task<bool> IsOrchestratorReachableAsync(CancellationToken ct = default);

    /// <summary>
    /// Call POST /api/nodes/{id}/login to set SchedulingReady = true.
    /// Returns true on success.
    /// </summary>
    Task<bool> LoginAsync(CancellationToken ct = default);

    /// <summary>
    /// Call POST /api/nodes/{id}/logout to set SchedulingReady = false.
    /// Returns true on success.
    /// </summary>
    Task<bool> LogoutAsync(CancellationToken ct = default);

    /// <summary>
    /// Report a new version of a VM's block list. Returns what the orchestrator holds
    /// afterwards, or null when the call failed. It ignores a version that is not
    /// higher than its own, so a result above <paramref name="version"/> means this
    /// report was not stored.
    /// </summary>
    Task<ManifestReceipt?> RegisterManifestAsync(
        string vmId,
        string rootCid,
        int version,
        List<string> changedBlockCids,
        int blockCount,
        int blockSizeKb,
        long totalBytes,
        bool isSeeding = false,
        int replicationFactor = 3,
        Dictionary<long, string>? chunkMap = null,
        CopyReaders readers = CopyReaders.Holders,
        CancellationToken ct = default);

    /// <summary>
    /// Pass on the confirmations of this node's block store (the answer of its GET
    /// /confirmations, as it is). Returns the block lists that the orchestrator lacks to
    /// rebuild a VM from them; none when the call failed.
    /// </summary>
    Task<IReadOnlyList<string>> ReportConfirmationsAsync(byte[] confirmations, CancellationToken ct = default);

    /// <summary>Send one of the block lists that the orchestrator asked for.</summary>
    Task SendBlockListAsync(byte[] list, CancellationToken ct = default);

    /// <summary>
    /// Who has to be able to open the copies of a VM. Null if the orchestrator doesn't want them
    /// encrypted, as one of an earlier release. Throws if it can't be asked.
    /// </summary>
    Task<CopyLocks?> GetCopyLocksAsync(string vmId, CancellationToken ct = default);

    /// <summary>
    /// Has the key of a VM's copies opened, to rebuild the VM on this node. Null if the
    /// orchestrator can't do that and waits for the VM's owner.
    /// </summary>
    Task<CopyKey?> OpenCopyKeyAsync(string vmId, LockedCopyKey locked, CancellationToken ct = default);

    /// <summary>
    /// Fetch ingress public URLs for all VMs on this node from the orchestrator.
    /// Endpoint: GET /api/nodes/me/vm-ingress
    ///
    /// Returns a vmId → publicUrl map for VMs that have an active ingress route.
    /// VMs without a route are omitted. Returns empty dict on failure.
    /// </summary>
    Task<Dictionary<string, string>> GetVmIngressUrlsAsync(CancellationToken ct = default);

    /// <summary>
    /// Fetch SystemVmObligations for this node from the orchestrator.
    /// Endpoint: GET /api/nodes/me/obligations
    /// Returns null on failure (dashboard falls back to cached data).
    /// </summary>
    Task<List<SystemVmObligationDto>?> GetObligationsAsync(CancellationToken ct = default);

    /// <summary>
    /// VM IDs the orchestrator has administratively held, from the latest heartbeat
    /// response. Informational — surfaced on the node dashboard. Empty until first set.
    /// </summary>
    IReadOnlyCollection<string> HeldVmIds { get; }

    /// <summary>
    /// VMs on this node that are moving to another one, from the latest heartbeat response.
    /// Null before the first one.
    /// </summary>
    IReadOnlySet<string>? MovingVmIds { get; }

    /// <summary>
    /// By VM id, the private lines that the VMs on this node are to have, from the latest
    /// heartbeat response. Null before the first one, and with an older orchestrator.
    /// </summary>
    IReadOnlyDictionary<string, VmLines>? VmLines { get; }

    /// <summary>
    /// How to share this node's line among its VMs, from the latest heartbeat response. Null
    /// before the first one, and with an older orchestrator.
    /// </summary>
    NodeNetwork? Network { get; }

    /// <summary>The orchestrator's host name or address.</summary>
    string Host { get; }

    /// <summary>
    /// By VM id, the id of the upgrade that a VM on this node is in, from the latest heartbeat
    /// response. Null before the first one, and with an older orchestrator.
    /// </summary>
    IReadOnlyDictionary<string, string>? VmUpgrades { get; }

    /// <summary>What to do in a VM's upgrade. Null if it isn't in one any more.</summary>
    Task<VmUpgradeJob?> GetVmUpgradeAsync(string vmId, CancellationToken ct = default);
}

/// <summary>
/// DTO for a single system VM obligation, returned by GET /api/nodes/me/obligations.
/// Mirrors the orchestrator's SystemVmObligation model without introducing a dependency
/// on the Orchestrator project from the Core layer.
/// </summary>
public class SystemVmObligationDto
{
    public int Role { get; set; }
    public string RoleName { get; set; } = "";
    public string? VmId { get; set; }
    public int Status { get; set; }
    public string StatusName { get; set; } = "";
    public int FailureCount { get; set; }
    public string? LastError { get; set; }
    public string? DeployedAt { get; set; }
    public string? ActiveAt { get; set; }

    /// <summary>
    /// Binary version the VM is actively running (from /diagnostics heartbeat).
    /// Null until the first post-boot diagnostics cycle completes.
    /// </summary>
    public string? RunningBinaryVersion { get; set; }

    /// <summary>
    /// Latest binary/template hash on disk on the node agent.
    /// Differs from RunningBinaryVersion when a binary update is staged but
    /// the VM has not yet been redeployed.
    /// </summary>
    public string? CurrentBinaryVersion { get; set; }

    /// <summary>
    /// Monotonic identity-state version (WireGuard / Ed25519 keys).
    /// 0 means the orchestrator has not yet generated state for this obligation.
    /// </summary>
    public int StateVersion { get; set; }
}

/// <summary>
/// Response from GET /api/nodes/me
/// </summary>
public class NodeSummaryResponse
{
    public string NodeId { get; set; } = string.Empty;
    public NodeStatus Status { get; set; }
    public string? Region { get; set; }
    public string? PublicIp { get; set; }
    public DateTime RegisteredAt { get; set; }
    public DateTime LastHeartbeat { get; set; }
    public string AgentVersion { get; set; } = string.Empty;
    public int? SchedulingConfigVersion { get; set; }
}

/// <summary>
/// Response from GET /api/nodes/me/capacity
/// </summary>
public class NodeCapacityResponse
{
    public string NodeId { get; set; } = string.Empty;

    // Physical resources
    public int PhysicalCores { get; set; }
    public long PhysicalMemoryBytes { get; set; }
    public long PhysicalStorageBytes { get; set; }

    // Point-based capacity
    public double PointsPerCore { get; set; }
    public int TotalComputePoints { get; set; }
    public int AllocatedComputePoints { get; set; }
    public int AvailableComputePoints => TotalComputePoints - AllocatedComputePoints;
    public double UtilizationPercent => TotalComputePoints > 0
        ? (double)AllocatedComputePoints / TotalComputePoints * 100
        : 0;

    // Memory
    public long AllocatedMemoryBytes { get; set; }
    public long AvailableMemoryBytes { get; set; }

    // Storage
    public long AllocatedStorageBytes { get; set; }
    public long AvailableStorageBytes { get; set; }

    // VM information
    public int ActiveVmCount { get; set; }
    public List<VmAllocationSummary> VmBreakdown { get; set; } = new();
}

/// <summary>
/// VM allocation summary within capacity response
/// </summary>
public class VmAllocationSummary
{
    public string VmId { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public string Tier { get; set; } = string.Empty;
    public int VCpus { get; set; }
    public int Points { get; set; }
    public long MemoryBytes { get; set; }
    public VmStatus Status { get; set; }
}

/// <summary>
/// Result of full node synchronization
/// </summary>
public class NodeSyncResult
{
    public bool Success { get; set; }
    public string? Error { get; set; }

    public bool ConfigSynced { get; set; }
    public bool PerformanceSynced { get; set; }
    public bool SummarySynced { get; set; }

    public int? ConfigVersion { get; set; }
    public QualityTier? HighestTier { get; set; }
    public int? TotalComputePoints { get; set; }

    public DateTime SyncedAt { get; set; } = DateTime.UtcNow;

    public static NodeSyncResult Failed(string error) => new()
    {
        Success = false,
        Error = error,
        SyncedAt = DateTime.UtcNow
    };
}

/// <summary>
/// Manages iptables NAT rules for relay VM port forwarding
/// </summary>
public interface INatRuleManager
{
    /// <summary>
    /// Adds port forwarding NAT rule for a VM
    /// </summary>
    Task<bool> AddPortForwardingAsync(
        string vmIp,
        int port,
        string protocol = "udp",
        CancellationToken ct = default);

    /// <summary>
    /// Removes port forwarding NAT rule for a VM
    /// </summary>
    Task<bool> RemovePortForwardingAsync(
        string vmIp,
        int port,
        string protocol = "udp",
        CancellationToken ct = default);

    /// <summary>
    /// Checks if NAT rule exists for a VM
    /// </summary>
    Task<bool> RuleExistsAsync(
        string vmIp,
        int port,
        string protocol = "udp",
        CancellationToken ct = default);

    /// <summary>
    /// Asynchronously determines whether any rules are defined for the specified virtual machine IP address.
    /// </summary>
    /// <param name="vmIp">The IP address of the virtual machine to check for associated rules. Cannot be null or empty.</param>
    /// <returns>A task that represents the asynchronous operation. The task result contains <see langword="true"/> if one or
    /// more rules exist for the specified virtual machine; otherwise, <see langword="false"/>.</returns>
    Task<bool> HasRulesForVmAsync(string vmIp, CancellationToken ct = default);

    /// <summary>
    /// Saves iptables rules persistently
    /// </summary>
    Task<bool> SaveRulesAsync(CancellationToken ct = default);

    /// <summary>
    /// Removes all relay NAT rules (cleanup)
    /// </summary>
    Task<bool> RemoveAllRelayNatRulesAsync(CancellationToken ct = default);

    /// <summary>
    /// Gets list of existing NAT rules
    /// </summary>
    Task<List<string>> GetExistingRulesAsync(CancellationToken ct = default);
}

/// <summary>
/// Node-agent internal representation of a command to be processed.
/// Type uses the shared NodeCommandType so integer values align with
/// what the orchestrator serialises over the wire.
/// </summary>
public class PendingCommand
{
    public string CommandId { get; set; } = string.Empty;
    public NodeCommandType Type { get; set; }
    public string Payload { get; set; } = string.Empty;
    public bool RequiresAck { get; set; } = true;
    public DateTime IssuedAt { get; set; }
}

/// <summary>
/// Executes shell commands (virsh, wg, etc.)
/// </summary>
public interface ICommandExecutor
{
    Task<CommandResult> ExecuteAsync(string command, string arguments, CancellationToken ct = default);
    Task<CommandResult> ExecuteAsync(string command, string arguments, TimeSpan timeout, CancellationToken ct = default);
}

public class CommandResult
{
    public int ExitCode { get; set; }
    public string StandardOutput { get; set; } = string.Empty;
    public string StandardError { get; set; } = string.Empty;
    public TimeSpan Duration { get; set; }
    public bool Success => ExitCode == 0;
}
