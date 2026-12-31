using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Core.Models;

/// <summary>
/// Specification for creating a new VM
/// </summary>
public class VmSpec
{
    public string Id { get; set; } = Guid.NewGuid().ToString();
    public string Name { get; set; } = string.Empty;
    public VmCategory Category { get; set; } = VmCategory.Tenant;
    public VmRole Role { get; set; } = VmRole.General;
    public string NodeId { get; set; } = string.Empty; // Target node ID

    // Resource allocation
    public int VirtualCpuCores { get; set; } = 1;

    public int VcpuQuotaMicroseconds { get; set; } = -1;
    public int VcpuPeriodMicroseconds { get; set; } = -1;
    /// <summary>
    /// Timestamp when CPU quota was applied (for Burstable tier)
    /// </summary>
    public DateTime? VcpuQuotaAppliedAt { get; set; } = null;
    public long MemoryBytes { get; set; } = 1024 * 1024 * 1024; // 1GB default
    public long DiskBytes { get; set; } = 10L * 1024 * 1024 * 1024; // 10GB default

    /// <summary>
    /// Size of a second disk that belongs to the role, not to this VM: it stays when the
    /// VM is deleted, and the next VM of the role gets it. 0 = no such disk.
    /// </summary>
    public long DataDiskBytes { get; set; }

    // Quality tier and point cost
    public QualityTier QualityTier { get; set; } = QualityTier.Standard;  // 0=Guaranteed, 1=Standard, 3=Balanced, 3=Burstable
    public int ComputePointCost { get; set; } = 0; // Total points (vCPUs � pointsPerVCpu)

    // Image source
    public string BaseImageUrl { get; set; } = string.Empty;  // URL to download base image
    public string BaseImageHash { get; set; } = string.Empty; // SHA256 for verification

    // GPU
    public string? GpuPciAddress { get; set; }

    /// <summary>
    /// How GPU access is provided to this VM.
    /// None = no GPU, Passthrough = VFIO (dedicated), Proxied = GPU proxy daemon (shared).
    /// Set by the orchestrator as a scheduling parameter — the orchestrator picks the mode
    /// based on node capabilities (IOMMU, GPU availability) during scheduling.
    /// </summary>
    public GpuMode GpuMode { get; set; } = GpuMode.None;

    /// <summary>
    /// VRAM quota for Proxied GPU access, in bytes.
    /// Set by the orchestrator at scheduling time from the VM template's GPU
    /// memory requirement. Enforced by the GPU proxy daemon via the token
    /// registry — applied to the connection at GPU_CMD_HELLO time so the tenant
    /// cannot override it. Null = no quota (unlimited). Not used for Passthrough
    /// (the entire GPU is dedicated).
    /// </summary>
    public long? GpuVramBytes { get; set; }

    /// <summary>
    /// Vsock context ID (CID) assigned to this VM for host↔guest communication.
    /// Used by the GPU proxy daemon to identify which VM is making requests.
    /// CID 0 = hypervisor, 1 = reserved, 2 = host, 3+ = guests.
    /// Set automatically by LibvirtVmManager when GpuMode is Proxied.
    /// Null on WSL2 (vsock unavailable).
    /// </summary>
    public uint? VsockCid { get; set; }

    /// <summary>
    /// Per-VM auth token for GPU proxy TCP connections.
    /// 32-byte hex string generated at VM creation, injected via cloud-init.
    /// Used when vsock is unavailable (WSL2) to authenticate TCP connections
    /// from the guest shim to the host GPU proxy daemon.
    /// </summary>
    public string? GpuProxyToken { get; set; }

    // Deployment mode (VM or Container)
    public DeploymentMode DeploymentMode { get; set; } = DeploymentMode.VirtualMachine;

    // Container-specific fields (used when DeploymentMode = Container)
    public string? ContainerImage { get; set; }
    public Dictionary<string, string>? EnvironmentVariables { get; set; }

    // Network configuration
    public string IpAddress { get; set; } = string.Empty;  // Within overlay network
    public string MacAddress { get; set; } = string.Empty;

    // Bandwidth limiting (enforced via libvirt QoS)
    public BandwidthTier BandwidthTier { get; set; } = BandwidthTier.Unmetered;

    // Cloud-init configuration (optional)
    public string? CloudInitUserData { get; set; }
    public string? SshPublicKey { get; set; }
    
    /// <summary>
    /// Wallet-encrypted password (stored permanently)
    /// Format: base64(iv):base64(ciphertext):base64(tag)
    /// SECURITY: Only store encrypted passwords, never plaintext
    /// </summary>
    public string? WalletEncryptedPassword { get; set; }     // Wallet-encrypted (persistent)

    // Billing and ownership
    public string? OwnerId { get; set; } = string.Empty;      // Tenant/user ID
    public Dictionary<string, string>? Labels { get; set; }
    // =========================================================================
    // REPLICATION
    // =========================================================================

    /// <summary>
    /// Number of block store providers that must hold the VM's overlay chunks
    /// before a lazysync version is considered confirmed.
    ///
    /// Supported values:
    ///   0 — Ephemeral. Lazysync skipped entirely. VM data is lost on node failure.
    ///       Use for stateless workloads, batch jobs, CI runners.
    ///   1 — Single replica. Survives if ≥1 block store provider holds the blocks.
    ///   3 — Standard (default). Survives loss of 2 provider nodes simultaneously.
    ///   5 — High availability. Survives loss of 4 provider nodes simultaneously.
    ///       Use for databases, ML checkpoints, critical stateful services.
    ///
    /// Immutable after VM creation. Default: 3 for tenant VMs, 0 for system VMs.
    /// Affects scheduling: replicationFactor > 0 requires an Active BlockStore
    /// on the target node.
    /// </summary>
    public int ReplicationFactor { get; set; } = 0;

    /// <summary>
    /// Authoritative node ID for this VM. Set at CreateVm time, updated on migration.
    /// NodeAgent compares against its own node ID on startup and each reconciliation
    /// cycle — mismatch means this VM is a zombie and must be destroyed.
    /// Null on VMs created before this field was introduced (safe — skipped by check).
    /// </summary>
    public string? TargetNodeId { get; set; }

    /// <summary>
    /// Non-null when this CreateVm is a migration, not a fresh deployment.
    /// The confirmed manifest root CID — used only for logging/diagnostics.
    /// Disk reconstruction uses DiskChunkMap.
    /// </summary>
    public string? DiskRootCid { get; set; }

    /// <summary>
    /// Offset→CID map from the confirmed manifest. Phase I: identifies the
    /// full-disk snapshot captured by lazysync — base + overlay merged into
    /// a single coherent point-in-time image at the QMP snapshot point.
    ///
    /// When non-null, LibvirtVmManager fetches each block from the local
    /// BlockStore (which bitswap-fetches from DHT providers) and writes it
    /// at the correct byte offset to reconstruct the disk before boot.
    /// No backing-file dependency on reconstruction; the resulting qcow2 is
    /// self-contained.
    /// </summary>
    public Dictionary<long, string>? DiskChunkMap { get; set; }

    /// <summary>What a new VM's disk is built from. DiskChunkMap is then read from the block store.</summary>
    public SnapshotSource? Snapshot { get; set; }
}

public class VmNetworkConfig
{
    public string MacAddress { get; set; } = string.Empty;
    public string IpAddress { get; set; } = string.Empty;  // Within overlay network
}

/// <summary>
/// Runtime state of a VM
/// </summary>
public class VmInstance
{
    public string VmId { get; set; } = string.Empty;
    public string Name { get; set; } = string.Empty;
    public VmCategory Category { get; set; } = VmCategory.Tenant;
    public VmRole Role { get; set; } = VmRole.General;
    public VmStatus Status { get; set; }
    /// <summary>
    /// Administrative compliance hold, mirrored from the orchestrator's HeldVmIds.
    /// Persisted so it survives node restarts and is known before the first heartbeat.
    /// While true the VM manager refuses to start/restart this VM.
    /// </summary>
    public bool ComplianceHold { get; set; }
    /// <summary>
    /// The version that has the disk of this VM as it is now that the VM is shut down. Only
    /// made for a VM that is moving to another node. Not persisted: LazysyncDaemon knows it.
    /// </summary>
    public int? StoppedVersion { get; set; }
    /// <summary>How the VM's private lines were when last looked at. Not persisted.</summary>
    public VmLinesReport? Lines { get; set; }
    /// <summary>How far the VM's upgrade was when last looked at. Not persisted: the VM itself keeps it.</summary>
    public VmUpgradeReport? Upgrade { get; set; }
    /// <summary>
    /// A second VM of a system VM's role, only during an update: the new one until it takes
    /// over, then the old one until the new one has proved healthy. It doesn't count as the
    /// role's VM, so IVmManager lists it only in GetSetAsideVms. A label, so that it outlives
    /// a restart of the agent.
    /// </summary>
    public bool IsSetAside => Spec.Labels?.ContainsKey(SetAsideLabel) == true;
    public const string SetAsideLabel = "system-vm-set-aside";
    /// <summary>
    /// A VM set aside asked for the identity of its role and was told to wait: it has
    /// booted, and its program runs. Not persisted.
    /// </summary>
    public bool AskedForIdentity { get; set; }
    public VmSpec Spec { get; set; } = new();

    /// <summary>
    /// Per-service readiness statuses.
    /// "System" (cloud-init) always first. Additional services from template.
    /// Checked via qemu-guest-agent by VmReadinessMonitor.
    /// </summary>
    public List<VmServiceModel> Services { get; set; } = new();
    // GuestAgentPing is a transport diagnostic, not a service-readiness signal.
    // A virtio-channel hiccup must not flip a serving VM to not-ready and drive
    // SystemVmReconciler to delete+redeploy it. Readiness is the real service
    // checks; for system VMs a genuinely dead stack is still caught because the
    // host-side dashboard probe in VmReadinessMonitor drives those services to
    // Failed when the dashboard port is unreachable over virbr0.
    public bool IsFullyReady =>
        Services.Any(s => s.CheckType != CheckType.GuestAgentPing) &&
        Services.Where(s => s.CheckType != CheckType.GuestAgentPing)
                .All(s => s.Status == ServiceStatus.Ready);

    public string? NetworkInterface { get; set; }  // e.g., "vnet0"

    // Runtime info
    public int? Pid { get; set; }  // QEMU process ID
    public int? VncPort { get; set; }

    // Resource usage
    public VmResourceUsage CurrentUsage { get; set; } = new();

    // Paths
    public string DiskPath { get; set; } = string.Empty;
    public string ConfigPath { get; set; } = string.Empty;

    // Timestamps
    public DateTime CreatedAt { get; set; }
    public DateTime? StartedAt { get; set; }
    public DateTime? StoppedAt { get; set; }
    public DateTime LastHeartbeat { get; set; }

    /// <summary>
    /// Since when the VM has given no sign of life. The time before its last start doesn't count:
    /// a VM that was off for hours, or hung and was started again, is not silent while it boots.
    /// </summary>
    public DateTime SilentSince => StartedAt is { } started && started > LastHeartbeat ? started : LastHeartbeat;
}

/// <summary>
/// Bandwidth tier for VM network rate limiting.
/// Enforced via libvirt QoS on the VM's virtio network interface.
/// </summary>
public enum BandwidthTier
{
    /// <summary>10 Mbps average, 20 Mbps burst - Light browsing, text</summary>
    Basic = 0,

    /// <summary>50 Mbps average, 100 Mbps burst - General browsing, streaming</summary>
    Standard = 1,

    /// <summary>200 Mbps average, 400 Mbps burst - HD video, downloads</summary>
    Performance = 2,

    /// <summary>No artificial cap - limited only by host NIC</summary>
    Unmetered = 3
}

public class VmResourceUsage
{
    public double CpuPercent { get; set; }
    public long MemoryUsedBytes { get; set; }
    public long DiskReadBytes { get; set; }
    public long DiskWriteBytes { get; set; }
    public long NetworkRxBytes { get; set; }
    public long NetworkTxBytes { get; set; }
    public DateTime MeasuredAt { get; set; } = DateTime.UtcNow;
}

/// <summary>
/// Result of a VM operation
/// </summary>
public class VmOperationResult
{
    public bool Success { get; set; }
    public string VmId { get; set; } = string.Empty;
    public VmStatus? NewState { get; set; }
    public string? ErrorMessage { get; set; }
    public string? ErrorCode { get; set; }

    public static VmOperationResult Ok(string vmId, VmStatus state) => new()
    {
        Success = true,
        VmId = vmId,
        NewState = state
    };

    public static VmOperationResult Fail(string vmId, string error, string? code = null) => new()
    {
        Success = false,
        VmId = vmId,
        ErrorMessage = error,
        ErrorCode = code
    };
}

/// <summary>
/// GPU usage statistics for a single VM connection, used for billing and monitoring.
/// Populated by the GPU proxy daemon via the GET_USAGE_STATS protocol command.
/// </summary>
public class GpuUsageStats
{
    /// <summary>Current GPU memory allocated (bytes)</summary>
    public long MemoryAllocated { get; set; }

    /// <summary>Configured memory quota (0 = unlimited)</summary>
    public long MemoryQuota { get; set; }

    /// <summary>Peak GPU memory usage (bytes)</summary>
    public long PeakMemory { get; set; }

    /// <summary>Cumulative total bytes allocated</summary>
    public long TotalAllocBytes { get; set; }

    /// <summary>Total kernel launches</summary>
    public int KernelLaunches { get; set; }

    /// <summary>Number of kernels killed by timeout</summary>
    public int KernelTimeouts { get; set; }

    /// <summary>Cumulative kernel execution time (microseconds)</summary>
    public long KernelTimeUs { get; set; }

    /// <summary>Time since VM connected (microseconds)</summary>
    public long ConnectTimeUs { get; set; }
}

public record VmDashboardRecord
{
    public string VmId { get; init; } = "";
    public string Name { get; init; } = "";
    public string State { get; init; } = "";
    public string Category { get; init; } = "";
    public string Role { get; init; } = "";
    public string? OwnerId { get; init; }
    public string? IpAddress { get; init; }
    public int? VncPort { get; init; }
    public int ReplicationFactor { get; init; }
    public int VirtualCpuCores { get; init; }
    public long MemoryBytes { get; init; }
    public long DiskBytes { get; init; }
    public string CreatedAt { get; init; } = "";
    public string LastUpdated { get; init; } = "";
    public string? TargetNodeId { get; init; }
    public string? DeletionReason { get; init; }
}