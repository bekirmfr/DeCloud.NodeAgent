// Updated HeartbeatService.cs for Node Agent
// Sends detailed VM information with each heartbeat

using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Services;

public class HeartbeatService : BackgroundService
{
    private readonly IResourceDiscoveryService _resourceDiscovery;
    private readonly IVmManager _vmManager;
    private readonly VmRepository _repository;
    private readonly IOrchestratorClient _orchestratorClient;
    private readonly INodeStateService _nodeState;
    private readonly INodeMetadataService _nodeMetadata;
    private readonly IObligationStateService _obligationState;
    private readonly IRealityProjection _realityProjection;
    private readonly HeartbeatOptions _options;
    private readonly ILogger<HeartbeatService> _logger;
    private Heartbeat? _lastHeartbeat = null;

    public HeartbeatService(
        IResourceDiscoveryService resourceDiscovery,
        IVmManager vmManager,
        VmRepository repository,
        IOrchestratorClient orchestratorClient,
        INodeStateService nodeState,
        INodeMetadataService nodeMetadata,
        IObligationStateService obligationState,
        IRealityProjection realityProjection,
        IOptions<HeartbeatOptions> options,
        ILogger<HeartbeatService> logger)
    {
        _resourceDiscovery = resourceDiscovery;
        _vmManager = vmManager;
        _repository = repository;
        _orchestratorClient = orchestratorClient;
        _nodeState = nodeState;
        _nodeMetadata = nodeMetadata;
        _obligationState = obligationState;
        _realityProjection = realityProjection;
        _options = options.Value;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        _logger.LogInformation("Heartbeat service starting with interval {Interval}s",
            _options.Interval.TotalSeconds);

        // Wait for node to be registered
        await _nodeState.WaitForAuthenticationAsync(ct);

        _logger.LogInformation("✓ Node registered, loading orchestrator state...");

        // Wait for full initialization (PerformanceEvaluation + SchedulingConfig)
        // before starting the heartbeat loop. AuthenticationManager handles auto-
        // evaluate if no evaluation exists. Give it up to 2 minutes, then proceed
        // with heartbeating regardless (heartbeat works without evaluation — it
        // just can't report capacity accurately).
        try
        {
            using var initTimeout = new CancellationTokenSource(TimeSpan.FromMinutes(2));
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, initTimeout.Token);

            await _nodeState.WaitForInitializationAsync(linked.Token);
            _logger.LogInformation(
                "✓ Node fully initialized — starting heartbeat loop");
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            _logger.LogWarning(
                "⚠️  Timed out waiting for full initialization (2 min). " +
                "Starting heartbeat loop without evaluation — VM creation " +
                "will be blocked until evaluation completes.");
        }

        _logger.LogInformation("Starting heartbeat loop");

        // Send heartbeats
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await SendHeartbeatAsync(ct);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to send heartbeat");
            }

            await Task.Delay(_options.Interval, ct);
        }

        _logger.LogInformation("Heartbeat service stopping");
    }

    private async Task SendHeartbeatAsync(CancellationToken ct)
    {
        try
        {
            // Get current resource snapshot
            var snapshot = await _resourceDiscovery.GetCurrentSnapshotAsync(ct);

            LogPressure(snapshot);

            // Get all active VMs with detailed information. Note the time first:
            // a VM created after this read is missing from this heartbeat, and the
            // orchestrator uses VmsListedAt to avoid treating it as gone.
            // VmsListedAt is only sent once the VM manager has loaded every VM; it
            // tells the orchestrator the list is complete, so a VM absent from it
            // (even from an empty list) is really gone. Until then, null.
            DateTime? vmsListedAt = _vmManager.IsVmListComplete ? DateTime.UtcNow : null;
            var allVms = _vmManager.GetAllVms();
            var activeVms = allVms
                .Where(vm => vm.Status != VmStatus.Deleted)
                .ToList(); ;

            // =====================================================
            // Apply quota to Burstable non-relay type VMs after boot
            // =====================================================
            foreach (var vm in activeVms.Where(v => v.Spec.QualityTier == QualityTier.Burstable && v.Spec.Role == VmRole.General))
            {
                if (ShouldApplyQuota(vm))
                {
                    await ApplyBurstableQuotaAsync(vm, ct);
                }
            }

            // Zombie self-check: destroy VMs whose TargetNodeId doesn't match this node.
            // Fires before the first heartbeat round-trip — catches migrations immediately
            // on reconnect without waiting for the orchestrator's InvalidVmIds response.
            var myNodeId = _orchestratorClient.NodeId;
            if (!string.IsNullOrEmpty(myNodeId))
            {
                foreach (var vm in Enumerable.Where<VmInstance>(activeVms, (Func<VmInstance, bool>)(v =>
                    !string.IsNullOrEmpty(v.Spec.TargetNodeId) &&
                    v.Spec.TargetNodeId != myNodeId &&
                    v.Status == Shared.Enums.VmStatus.Running)))
                {
                    _logger.LogWarning(
                        "VM {VmId} has TargetNodeId={Target} but we are {Us} — zombie, destroying",
                        vm.VmId, vm.Spec.TargetNodeId, myNodeId);
                    _ = Task.Run(async () =>
                    {
                        try { await _vmManager.DeleteVmAsync(vm.VmId, ct); }
                        catch (Exception ex)
                        {
                            _logger.LogError(ex, "Failed to destroy zombie VM {VmId}", vm.VmId);
                        }
                    }, ct);
                }
            }

            // =====================================================
            // Build detailed VM summaries for heartbeat
            // =====================================================
            var vmSummaries = new List<VmSummary>();

            foreach (var vm in activeVms)
            {
                try
                {
                    var actualState = vm.Status; //Fetvh actual virsh state using CommandExecutor
                    // Get current usage metrics if VM is running
                    var usage = vm.Status == Shared.Enums.VmStatus.Running
                        ? await _vmManager.GetVmUsageAsync((string)vm.VmId, ct)
                        : null;

                    // Get IP address for running VMs
                    string? ipAddress = null;
                    bool isIpAssigned = false;
                    if (vm.Status == Shared.Enums.VmStatus.Running)
                    {
                        // Always get fresh libvirt IP first, fall back to stored IP
                        var vmIpAddress = await _vmManager.GetVmIpAddressAsync((string)vm.VmId, ct);
                        isIpAssigned = !string.IsNullOrEmpty((string?)vmIpAddress);
                        ipAddress = vmIpAddress;
                        var vncPort = vm.VncPort;

                        if (isIpAssigned && vm.Spec.IpAddress != ipAddress)
                        {
                            vm.Spec.IpAddress = ipAddress!;
                            await _repository.SaveVmAsync((VmInstance)vm);
                            _logger.LogInformation(
                                "Updated VM {VmId} IP address: {IpAddress}",
                                (object)vm.VmId, (object?)ipAddress);
                        }
                    }

                    vmSummaries.Add(new VmSummary
                    {
                        VmId = vm.VmId,
                        Name = vm.Name,
                        Category = vm.Spec.Category,
                        Role = vm.Spec.Role,
                        OwnerId = vm.Spec.OwnerId,
                        Status = vm.Status,
                        VirtualCpuCores = vm.Spec.VirtualCpuCores,
                        QualityTier = (int)vm.Spec.QualityTier,
                        ComputePointCost = vm.Spec.ComputePointCost,
                        MemoryBytes = vm.Spec.MemoryBytes,
                        DiskBytes = vm.Spec.DiskBytes + vm.Spec.DataDiskBytes,
                        GpuMode = (int)vm.Spec.GpuMode,
                        GpuVramBytes = vm.Spec.GpuVramBytes ?? 0L,
                        VirtualCpuUsagePercent = usage?.CpuPercent ?? 0,
                        CreatedAt = vm.StartedAt ?? vm.CreatedAt,
                        IsIpAssigned = isIpAssigned,
                        IpAddress = ipAddress,
                        VncPort = vm.VncPort,
                        MacAddress = vm.Spec.MacAddress,
                        // Base image identity round-trip. The node computes the
                        // hash on first download (LibvirtVmManager STEP 1) and
                        // stamps it onto vm.Spec; we forward both URL and hash
                        // up to the orchestrator's SyncVmStateFromHeartbeatAsync.
                        // See BASE_IMAGE_DESIGN.md §4.5.
                        BaseImageUrl = vm.Spec.BaseImageUrl,
                        BaseImageHash = vm.Spec.BaseImageHash,
                        StoppedVersion = vm.Status == VmStatus.Stopped ? vm.StoppedVersion : null,
                        Lines = vm.Lines,
                        Upgrade = vm.Upgrade,
                        DiskBuild = vm.DiskBuild,
                        Services = vm.Services.Count > 0 ? vm.Services.Select(s => new VmServiceSummary
                        {
                            Name = s.Name,
                            Port = s.Port,
                            Protocol = s.Protocol,
                            Status = s.Status.ToString(),
                            StatusMessage = s.StatusMessage,
                            ReadyAt = s.ReadyAt
                        }).ToList() : null
                    });
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Failed to get details for VM {VmId}", vm.VmId);
                }
            }

            // Update resource usage based on running VMs
            snapshot.UsedVirtualCpuCores = activeVms.Where(v => v.Status == VmStatus.Running)
                .Sum(v => v.Spec.VirtualCpuCores);
            snapshot.UsedMemoryBytes = activeVms.Where(v => v.Status == VmStatus.Running)
                .Sum(v => v.Spec.MemoryBytes);
            // Calculate used compute points
            snapshot.UsedComputePoints = activeVms.Where(v => v.Status != VmStatus.Deleted)
                .Sum(v => v.Spec.ComputePointCost);

            // Get CGNAT info from last heartbeat response (if available)
            var lastHeartbeat = _orchestratorClient.GetLastHeartbeat();
            var cgnatInfo = lastHeartbeat?.Heartbeat?.CgnatInfo;

            // Create heartbeat using the standard Heartbeat model
            var heartbeat = new Heartbeat
            {
                NodeId = (_orchestratorClient as OrchestratorClient)?.NodeId ?? Environment.MachineName,
                Timestamp = DateTime.UtcNow,
                Status = _nodeState.Status,
                Resources = snapshot,
                ActiveVms = vmSummaries,
                VmsListedAt = vmsListedAt,
                SchedulingConfigVersion = _nodeState.SchedulingConfig?.Version ?? 0,
                CgnatInfo = cgnatInfo,
                ObligationHealth = await BuildObligationHealthAsync(ct),
                SettingsHash = DeCloud.Shared.SettingsHash.Compute(
                    _nodeMetadata.WalletAddress,
                    _nodeMetadata.Country,
                    _nodeMetadata.Region)
            };

            // Send heartbeat - OrchestratorClient will transform to API format
            var success = await _orchestratorClient.SendHeartbeatAsync(heartbeat, ct);

            _nodeState.RecordHeartbeat(success);

            if (success)
            {
                _lastHeartbeat = heartbeat;
                _logger.LogDebug("Heartbeat sent: {VmCount} VMs, CPU {Cpu}%, MEM {Mem}%",
                    activeVms.Count,
                    snapshot.VirtualCpuUsagePercent,
                    snapshot.AllocatedMemoryBytes > 0
                        ? (double)snapshot.UsedMemoryBytes / snapshot.AllocatedMemoryBytes * 100
                        : 0);
            }
            else
            {
                _logger.LogWarning("Heartbeat failed - orchestrator may be unreachable");
            }
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error sending heartbeat");
        }
    }

    private DateTime _pressureLoggedAt;

    /// <summary>
    /// Every minute the host's waiting times go to the log, if programs had to wait at
    /// all: the numbers from which a limit for new VMs can be chosen later.
    /// </summary>
    private void LogPressure(ResourceSnapshot snapshot)
    {
        if (snapshot.Pressure is not { } p || DateTime.UtcNow - _pressureLoggedAt < TimeSpan.FromMinutes(1))
            return;
        if (Math.Max(p.CpuSome, Math.Max(p.MemorySome, p.IoSome)) < 1)
            return;

        _pressureLoggedAt = DateTime.UtcNow;
        _logger.LogInformation(
            "Host pressure, % of the last minute spent waiting: CPU {Cpu}, memory {MemorySome} (all programs {MemoryFull}), " +
            "disk {IoSome} (all programs {IoFull}); free memory {FreeMb} MB",
            p.CpuSome, p.MemorySome, p.MemoryFull, p.IoSome, p.IoFull,
            snapshot.HostFreeMemoryBytes / (1024 * 1024));
    }

    /// <summary>
    /// Build the per-role health snapshot for inclusion in the heartbeat.
    ///
    /// Iterates the node's local obligation list (P3 SQLite table) and projects
    /// each role through <see cref="IRealityProjection"/>. The result is keyed
    /// by canonical role name; values are <see cref="Reality"/> enum names
    /// (the orchestrator deserialises but does not consume them in P4).
    ///
    /// Returns null when:
    ///   - The node has no obligations (nothing to report).
    ///   - An exception occurred reading the obligation table or computing
    ///     reality. Better to send no signal than a stale or inconsistent one.
    ///
    /// Called once per heartbeat cycle (every 30s).
    /// </summary>
    private async Task<Dictionary<string, string>?> BuildObligationHealthAsync(
        CancellationToken ct)
    {
        try
        {
            var obligations = await _obligationState.GetObligationsAsync(ct);
            if (obligations.Count == 0)
                return null;

            var health = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var obligation in obligations)
            {
                var snapshot = _realityProjection.Project(obligation.Role);
                health[obligation.Role] = snapshot.State.ToString();
            }

            return health;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "Could not build obligation health snapshot — heartbeat " +
                "will omit the field this cycle");
            return null;
        }
    }

    /// <summary>
    /// Check if a Burstable VM needs quota applied
    /// </summary>
    private bool ShouldApplyQuota(VmInstance vm)
    {
        // Only apply to Burstable tier (QualityTier = 3)
        if (vm.Spec.QualityTier != QualityTier.Burstable)
            return false;

        // Only apply to running VMs
        if (vm.Status != Shared.Enums.VmStatus.Running)
            return false;

        // Already applied?
        if (vm.Spec.VcpuQuotaAppliedAt.HasValue)
            return false;

        // VM must have an IP (indicates guest agent is working)
        if (string.IsNullOrEmpty(vm.Spec.IpAddress))
            return false;

        // VM must be running for at least 120 seconds
        if (!vm.StartedAt.HasValue)
            return false;

        var uptime = DateTime.UtcNow - vm.StartedAt.Value;
        if (uptime < TimeSpan.FromSeconds(120))
            return false;

        return true;
    }

    /// <summary>
    /// Apply quota cap to a Burstable VM based on node performance
    /// Formula: quota = 1 / (points_per_core × overcommit)
    /// </summary>
    private async Task ApplyBurstableQuotaAsync(VmInstance vm, CancellationToken ct)
    {
        try
        {
            var uptime = vm.StartedAt.HasValue
                ? (DateTime.UtcNow - vm.StartedAt.Value).TotalSeconds
                : 0;

            _logger.LogInformation(
                "VM {VmId} ({Name}) is ready - calculating Burstable tier quota (uptime: {Uptime:F0}s)",
                vm.VmId, vm.Name, uptime);

            var performanceEval = _nodeState.PerformanceEvaluation;
            if (performanceEval == null)
            {
                _logger.LogWarning("VM {VmId}: Performance evaluation not available, skipping quota", vm.VmId);
                return;
            }

            // =====================================================
            // Calculate quota based on point-fair share with 4x burst
            // =====================================================
            var vmPoints = (double)vm.Spec.ComputePointCost;
            var totalNodePoints = (double)performanceEval.TotalComputePoints;
            var physicalCores = performanceEval.PhysicalCores;

            // Fair share percentage
            var fairSharePercent = vmPoints / totalNodePoints;

            // Fixed period (100ms standard)
            const int periodMicroseconds = 100000;

            // Physical capacity in µs (what 100% of node = in quota terms)
            var physicalCapacity = physicalCores * periodMicroseconds;

            // Fair share quota
            var fairShareQuota = (int)(physicalCapacity * fairSharePercent);

            // 4x burst (allows burst up to non-overcommitted fair share)
            const double burstMultiplier = 4.0;
            var burstQuota = (int)(fairShareQuota * burstMultiplier);

            // Cap at 50% of physical node (no single Burstable VM dominates)
            var maxNodeShareQuota = (int)(physicalCapacity * 0.5);

            // Apply all caps
            var finalQuota = Math.Min(burstQuota, Math.Min(physicalCapacity, maxNodeShareQuota));

            // Safety floor (at least 1%)
            finalQuota = Math.Max(finalQuota, periodMicroseconds / 100);

            _logger.LogInformation(
                "VM {VmId}: Quota calculation - Points={VmPts}/{TotalPts} ({FairShare:F2}%), " +
                "Fair={Fair}µs, 4xBurst={Burst}µs, 50%Cap={Cap}µs, Final={Final}µs ({FinalCores:F2} cores)",
                vm.VmId,
                vmPoints, totalNodePoints, fairSharePercent * 100,
                fairShareQuota, burstQuota, maxNodeShareQuota, finalQuota,
                (double)finalQuota / periodMicroseconds);

            // =====================================================
            // Apply quota via virsh schedinfo
            // =====================================================
            var success = await _vmManager.ApplyQuotaCapAsync(
                vm,
                finalQuota,
                periodMicroseconds,
                ct);

            if (success)
            {
                _logger.LogInformation(
                    "✓ Applied quota to Burstable VM {VmId}: {Final}µs/{Period}µs ({Percent:F2}% of node)",
                    vm.VmId, finalQuota, periodMicroseconds,
                    (double)finalQuota / physicalCapacity * 100);
            }
            else
            {
                _logger.LogWarning(
                    "Failed to apply quota to VM {VmId} - will retry on next heartbeat",
                    vm.VmId);
            }
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error applying quota to VM {VmId}", vm.VmId);
        }
    }
}

// =====================================================
// Heartbeat Configuration
// =====================================================

public class HeartbeatOptions
{
    public TimeSpan Interval { get; set; } = TimeSpan.FromSeconds(15);
    public string OrchestratorUrl { get; set; } = "http://localhost:5000";
    public string? WalletAddress { get; set; }
    public int AgentPort { get; set; } = 5100;
}