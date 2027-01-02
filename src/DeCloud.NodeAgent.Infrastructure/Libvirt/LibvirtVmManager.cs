using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.Shared.Json;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Xml.Linq;

namespace DeCloud.NodeAgent.Infrastructure.Libvirt;

public class LibvirtVmManagerOptions
{
    public string VmStoragePath { get; set; } = "/var/lib/decloud/vms";
    public string ImageCachePath { get; set; } = "/var/lib/decloud/images";
    public string Uri { get; set; } = "qemu:///system";
    public int VncPortStart { get; set; } = 5900;
    public bool ReconcileOnStartup { get; set; } = true;
}

public class LibvirtVmManager : IVmManager
{
    private readonly INodeStateService _nodeState;
    private readonly IObligationStateService _obligationState;
    private readonly Lazy<IOrchestratorClient> _orchestrator;
    private readonly ICommandExecutor _executor;
    private readonly IImageManager _imageManager;
    private readonly ICloudInitCleaner _cloudInitCleaner;
    private readonly ILogger<LibvirtVmManager> _logger;
    private readonly LibvirtVmManagerOptions _options;
    private readonly VmRepository _repository;
    private readonly GpuProxyService _gpuProxy;
    private readonly VmDiskLimits _diskLimits;
    private readonly bool _isWindows;
    private readonly bool _isWsl2;

    // Track our VMs in memory
    private readonly Dictionary<string, VmInstance> _vms = new();

    /// <summary>VMs that are being created right now. A deletion ends the creation first.</summary>
    private readonly ConcurrentDictionary<string, (CancellationTokenSource Stop, Task Ended)> _creating = new();
    private readonly SemaphoreSlim _lock = new(1, 1);
    // Serializes qemu-nbd operations — nbd0 is a system-wide resource.
    private static readonly SemaphoreSlim _nbdLock = new(1, 1);
    /// <summary>
    /// Previous CPU time samples for delta-based utilization calculation.
    /// Key = vmId, Value = (cpuTimeNanoseconds, wallClockUtc).
    /// </summary>
    private readonly Dictionary<string, (long cpuTimeNs, DateTime wallTime)> _previousCpuSamples = new();
    private int _nextVncPort;
    private readonly object _copyRoundLock = new();
    private readonly Dictionary<string, CopyRound> _copyRounds = []; // the last one of each VM
    private readonly HashSet<string> _starting = []; // VMs that StartVmAsync is busy with
    private uint _nextVsockCid = 3; // CID 0=hypervisor, 1=reserved, 2=host, 3+=guests
    private bool _initialized = false;

    /// <summary>The host on libvirt's "default" network, which also hands out the VMs' addresses.</summary>
    private const string BridgeHostAddress = "192.168.122.1";

    public LibvirtVmManager(
        ICommandExecutor executor,
        IImageManager imageManager,
        ICloudInitCleaner cloudInitCleaner,
        IOptions<LibvirtVmManagerOptions> options,
        VmRepository repository,
        INodeStateService nodeState,
        IObligationStateService obligationState,
        Lazy<IOrchestratorClient> orchestrator, // which itself needs the VMs
        GpuProxyService gpuProxy,
        VmDiskLimits diskLimits,
        ILogger<LibvirtVmManager> logger)
    {
        _executor = executor;
        _imageManager = imageManager;
        _cloudInitCleaner = cloudInitCleaner;
        _nodeState = nodeState;
        _obligationState = obligationState;
        _orchestrator = orchestrator;
        _gpuProxy = gpuProxy;
        _diskLimits = diskLimits;
        _logger = logger;
        _options = options.Value;
        _repository = repository;
        _nextVncPort = _options.VncPortStart;
        _isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
            System.Runtime.InteropServices.OSPlatform.Windows);

        if (!_isWindows)
        {
            Directory.CreateDirectory(_options.VmStoragePath);
            Directory.CreateDirectory(_options.ImageCachePath);

            try
            {
                _isWsl2 = File.Exists("/proc/version") &&
                          File.ReadAllText("/proc/version")
                              .Contains("microsoft", StringComparison.OrdinalIgnoreCase)
                          || File.Exists("/dev/dxg");
            }
            catch
            {
                _isWsl2 = false;
            }

            if (_isWsl2)
                _logger.LogInformation("WSL2 environment detected — vsock disabled, TCP transport for GPU proxy");

            _logger.LogInformation("✓ LibvirtVmManager initialized with persistent storage");
        }
        else
        {
            _logger.LogWarning(
                "⚠️  Running on Windows - VM management via libvirt/KVM is not available. " +
                "The API will run in simulation mode. Deploy to Linux for full VM functionality.");
        }
    }

    /// <summary>
    /// Generate a cryptographically random 32-byte hex token for GPU proxy auth.
    /// </summary>
    private static string GenerateGpuProxyToken()
    {
        var bytes = new byte[32];
        System.Security.Cryptography.RandomNumberGenerator.Fill(bytes);
        return Convert.ToHexString(bytes).ToLowerInvariant();
    }

    /// <summary>Tells libvirt which traffic customer VMs may have; see <see cref="CustomerVmFilter"/>.</summary>
    private async Task<bool> DefineCustomerFilterAsync(CancellationToken ct)
    {
        var path = Path.Combine(_options.VmStoragePath, $"{CustomerVmFilter.Name}.xml");
        await File.WriteAllTextAsync(path, CustomerVmFilter.Xml, ct);
        var result = await _executor.ExecuteAsync("virsh", $"nwfilter-define {path}", ct);
        if (!result.Success)
            _logger.LogError("Failed to define the network filter of customer VMs: {Error}", result.StandardError);
        return result.Success;
    }

    /// <summary>
    /// Up to v2.2.89 the agent made a WireGuard interface per customer that nothing ever connected to. A VM
    /// that had its address within 15 seconds got a route into it, and no answer from outside reached it
    /// any more. The routes go with the interfaces, so VMs in that state are back at once.
    /// </summary>
    private async Task RemoveUserNetworksAsync(CancellationToken ct)
    {
        var links = await _executor.ExecuteAsync("ip", "-br link show type wireguard", ct);
        foreach (var name in links.StandardOutput.Split('\n').Select(line => line.Split(' ')[0]).Where(n => n.StartsWith("wg-user-")))
        {
            _logger.LogInformation("Removing {Interface}, left by an earlier version", name);
            await _executor.ExecuteAsync("ip", $"link delete {name}", ct);
        }
    }

    public async Task InitializeAsync(CancellationToken ct = default)
    {
        if (_initialized || _isWindows)
        {
            _initialized = true;
            return;
        }

        await _lock.WaitAsync(ct);
        try
        {
            if (_initialized) return; // loaded by another caller while this one waited

            _logger.LogInformation("Initializing LibvirtVmManager with state recovery...");

            // Ensure QEMU guest agent channel directory exists
            var channelDir = "/var/lib/libvirt/qemu/channel/target";
            if (Directory.Exists("/var/lib/libvirt") && !Directory.Exists(channelDir))
            {
                Directory.CreateDirectory(channelDir);
                _logger.LogDebug("Created QEMU guest agent channel directory");
            }

            // =====================================================
            // STEP 1: Load VMs from SQLite database
            // =====================================================
            var savedVms = await _repository.LoadAllVmsAsync();
            foreach (var vm in savedVms)
            {
                _vms[vm.VmId] = vm;
                _logger.LogDebug("Loaded VM {VmId} from database (State: {State})",
                    vm.VmId, vm.Status);
            }

            if (savedVms.Any())
            {
                _logger.LogInformation("✓ Recovered {Count} VMs from local database", savedVms.Count);
            }

            // =====================================================
            // STEP 2: Reconcile with libvirt to get actual state
            // =====================================================
            await DefineCustomerFilterAsync(ct); // VMs that run now get a changed filter at once
            await RemoveUserNetworksAsync(ct);
            if (_options.ReconcileOnStartup)
            {
                await ReconcileAllWithLibvirtAsync(ct);
            }

            // =====================================================
            // STEP 2.5: Stamp discovered-alive baseline for Running VMs
            // =====================================================
            // After agent restart, LastHeartbeat from DB is stale (reflects the
            // last guest-agent ping before the agent went down). VmHealthService
            // would interpret this staleness as "VM unresponsive" and force-restart
            // VMs that are actually healthy and confirmed Running by libvirt.
            // Stamp LastHeartbeat = now so the health check starts from a fresh
            // baseline. VmReadinessMonitor will overwrite this with real
            // guest-agent heartbeats within its first cycle.
            foreach (var vm in _vms.Values)
            {
                if (vm.Status == VmStatus.Running)
                {
                    vm.LastHeartbeat = DateTime.UtcNow;
                    await _repository.UpdateLastHeartbeatAsync(vm.VmId, vm.LastHeartbeat);
                }
            }

            // =====================================================
            // STEP 3: Update next VNC port and vsock CID
            // =====================================================
            await UpdateNextVncPortAsync(ct);
            UpdateNextVsockCid();

            _initialized = true;
            _logger.LogInformation("✓ LibvirtVmManager initialized with {Count} VMs", _vms.Count);
        }
        finally
        {
            _lock.Release();
        }
    }

    public async Task ReconcileAllWithLibvirtAsync(CancellationToken ct = default)
    {
        // Debug: runs every reconcile cycle and reports no outcome. The findings
        // below (state changes, re-adoptions, ghost removals) stay at Information.
        _logger.LogDebug("Reconciling VM state with libvirt...");

        try
        {
            var listResult = await _executor.ExecuteAsync("virsh", "list --all --uuid", ct);
            if (!listResult.Success)
            {
                _logger.LogWarning("Failed to list VMs from libvirt: {Error}", listResult.StandardError);
                return;
            }

            var libvirtVmIds = listResult.StandardOutput
                .Split('\n', StringSplitOptions.RemoveEmptyEntries)
                .Select(line => line.Trim())
                .Where(uuid => !string.IsNullOrEmpty(uuid) && Guid.TryParse(uuid, out _))
                .ToList();

            _logger.LogDebug("Found {Count} VMs in libvirt", libvirtVmIds.Count);

            // Update state for VMs we know about
            foreach (var vmId in libvirtVmIds)
            {
                var isDirty = false;

                if (await GetVmStateFromLibvirtAsync(vmId, ct) is not { } actualState)
                {
                    _logger.LogWarning(
                        "Libvirt gave no state for VM {VmId} — keeping the last known one", vmId);
                    continue;
                }

                if (_vms.ContainsKey(vmId))
                {
                    var vm = _vms[vmId];
                    if (vm.Status != actualState)
                    {
                        // Never overwrite a health-service Failed with Running from libvirt.
                        // Failed means "QEMU alive but internal services dead" — a condition
                        // libvirt cannot detect. Reconciliation only clears Failed when libvirt
                        // reports a genuine state change (Stopped/Starting) indicating the VM
                        // has actually been destroyed or restarted.
                        if (vm.Status == VmStatus.Error && actualState == VmStatus.Running)
                        {
                            _logger.LogDebug(
                                "VM {VmId} is Failed (health check) but libvirt reports Running — preserving Failed",
                                vmId);
                        }
                        // A graceful stop was asked for (virsh shutdown) and the guest is
                        // still shutting down: libvirt reports "running" until it powers
                        // off, often for a minute or more. That is Stopping, not Running;
                        // libvirt's "shut off" ends it.
                        else if (vm.Status == VmStatus.Stopping && actualState == VmStatus.Running)
                        {
                            _logger.LogDebug(
                                "VM {VmId} is shutting down but libvirt still reports Running — preserving Stopping",
                                vmId);
                        }
                        else
                        {
                            _logger.LogInformation("VM {VmId} state changed: {OldState} -> {NewState}",
                                vmId, vm.Status, actualState);
                            vm.Status = actualState;
                            isDirty = true;
                        }
                    }

                    // Resolve IP for running VMs that are missing one
                    if (actualState == VmStatus.Running && string.IsNullOrEmpty(vm.Spec.IpAddress))
                    {
                        var ip = await GetVmIpAddressAsync(vmId, ct);
                        if (!string.IsNullOrEmpty(ip))
                        {
                            vm.Spec.IpAddress = ip;
                            await _repository.UpdateVmIpAsync(vmId, ip);
                            _logger.LogInformation("VM {VmId} IP resolved during reconciliation: {Ip}", vmId, ip);
                            isDirty = true;
                        }
                    }
                }
                else
                {
                    // VM exists in libvirt but not in our tracking — attempt recovery.
                    // SQLite is the authoritative source of truth for DeCloud-specific
                    // fields (QualityTier, ComputePointCost, BaseImageUrl). Load from
                    // there first and only reconstruct from libvirt XML if the record
                    // is truly orphaned (not in SQLite either).
                    //
                    // Without this guard, a transient gap where _vms is empty during
                    // startup causes ReconstructVmInstanceAsync to create a VmSpec with
                    // default scheduling fields, and the subsequent SaveVmAsync
                    // overwrites the correct SQLite record with defaults.
                    var dbVm = await _repository.LoadVmAsync(vmId);
                    VmInstance? vmInstance;
                    if (dbVm != null)
                    {
                        dbVm.Status = actualState;
                        vmInstance = dbVm;
                        _logger.LogInformation(
                            "Re-adopted VM {VmId} from SQLite (state: {State}, tier: {Tier}, pts: {Pts})",
                            vmId, actualState, dbVm.Spec.QualityTier, dbVm.Spec.ComputePointCost);
                    }
                    else
                    {
                        vmInstance = await ReconstructVmInstanceAsync(vmId, ct);
                        if (vmInstance != null)
                        {
                            _logger.LogWarning(
                                "Recovered orphaned VM {VmId} from libvirt XML — " +
                                "no SQLite record exists (state: {State})",
                                vmId, vmInstance.Status);
                        }
                    }
                    if (vmInstance != null)
                    {
                        _vms[vmId] = vmInstance;
                        isDirty = true;
                    }
                }

                // Save recovered VM to database
                if (isDirty)
                    await _repository.SaveVmAsync(_vms[vmId]);
            }

            // Check for VMs in our tracking that no longer exist in libvirt
            var missingVms = _vms.Keys.Except(libvirtVmIds).ToList();
            foreach (var vmId in missingVms)
            {
                var vm = _vms[vmId];

                if (vm.Status == VmStatus.Provisioning)
                {
                    // While it is being created it has no domain yet, however long the download
                    // of its disk takes. Otherwise the creation was interrupted (the agent
                    // stopped): nothing will ever advance it, yet the heartbeat keeps
                    // advertising it and the orchestrator keeps recovering it. Fail it to
                    // Error; the ghost-reaper branch below soft-deletes it on the next
                    // cycle, the node stops advertising it, and the orchestrator
                    // reschedules a fresh CreateVm if it still wants the VM.
                    if (_creating.ContainsKey(vmId)) continue;

                    _logger.LogWarning(
                        "VM {VmId} stuck in Provisioning since {CreatedAt:o} with no libvirt " +
                        "domain — interrupted deploy; marking Error for cleanup",
                        vmId, vm.CreatedAt);
                    vm.Status = VmStatus.Error;
                    await _repository.UpdateVmStateAsync(vmId, VmStatus.Error);
                    continue;
                }

                if (vm.Status != VmStatus.Stopped && vm.Status != VmStatus.Error)
                {
                    // Domain existed but disappeared — mark Failed
                    _logger.LogWarning("VM {VmId} missing from libvirt — marking as Failed", vmId);
                    vm.Status = VmStatus.Error;
                    await _repository.UpdateVmStateAsync(vmId, VmStatus.Error);
                }
                else
                {
                    // VM is Failed or Stopped AND has no libvirt domain — ghost entry.
                    // Either the domain was never created (deployment failed before virsh define)
                    // or it was deleted outside the node agent. Remove it from tracking
                    // and SQLite so it stops polluting decloud vm list and VmHealthService.
                    _logger.LogInformation(
                        "Removing ghost VM {VmId} (state: {State}) — no libvirt domain exists",
                        vmId, vm.Status);
                    _vms.Remove(vmId);
                    lock (_previousCpuSamples)
                    {
                        _previousCpuSamples.Remove(vmId);
                    }
                    await _repository.DeleteVmAsync(vmId);
                }
            }
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to reconcile with libvirt");
        }
    }

    private async Task<VmInstance?> ReconstructVmInstanceAsync(string vmId, CancellationToken ct)
    {
        try
        {
            var xmlResult = await _executor.ExecuteAsync("virsh", $"dumpxml {vmId}", ct);
            if (!xmlResult.Success)
            {
                _logger.LogWarning("Failed to get XML for VM {VmId}: {Error}", vmId, xmlResult.StandardError);
                return null;
            }

            var xml = XDocument.Parse(xmlResult.StandardOutput);
            var domain = xml.Element("domain");
            if (domain == null) return null;

            var vcpus = int.TryParse(domain.Element("vcpu")?.Value, out var v) ? v : 1;
            var memoryKiB = long.TryParse(domain.Element("memory")?.Value, out var m) ? m : 1048576;
            var memoryBytes = memoryKiB * 1024;

            var diskPath = domain.Descendants("disk")
                .Where(d => d.Attribute("device")?.Value == "disk")
                .SelectMany(d => d.Elements("source"))
                .Select(s => s.Attribute("file")?.Value)
                .FirstOrDefault();

            var graphics = domain.Descendants("graphics")
                .FirstOrDefault(g => g.Attribute("type")?.Value == "vnc");
            int? vncPort = graphics?.Attribute("port")?.Value != null ? int.Parse(graphics?.Attribute("port")?.Value) : null;

            if (await GetVmStateFromLibvirtAsync(vmId, ct) is not { } state)
            {
                _logger.LogWarning("Libvirt gave no state for VM {VmId}", vmId);
                return null;
            }

            var vmDir = Path.Combine(_options.VmStoragePath, vmId);
            VmSpec? savedSpec = null;

            var metadataPath = Path.Combine(vmDir, "metadata.json");
            if (File.Exists(metadataPath))
            {
                try
                {
                    var json = await File.ReadAllTextAsync(metadataPath, ct);
                    savedSpec = JsonSerializer.Deserialize<VmSpec>(json, JsonOptions.Default);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Failed to deserialize metadata.json for VM {VmId}", vmId);
                }
            }

            // Merge: metadata.json is authoritative for DeCloud-specific fields,
            // libvirt XML is authoritative for runtime fields (vCPUs, memory).
            var resolvedName = savedSpec?.Name ?? domain.Element("name")?.Value ?? vmId;

            var instance = new VmInstance
            {
                VmId = vmId,
                Name = resolvedName,
                Spec = new VmSpec
                {
                    // Runtime fields from libvirt XML (always current)
                    Id = vmId,
                    Name = resolvedName,
                    VirtualCpuCores = vcpus,
                    MemoryBytes = memoryBytes,
                    DiskBytes = await GetDiskSizeAsync(diskPath, ct),
                    // DeCloud fields from metadata.json (or defaults)
                    OwnerId = savedSpec?.OwnerId ?? "unknown",
                    Role = savedSpec?.Role ?? VmRole.General,
                    QualityTier = savedSpec?.QualityTier ?? QualityTier.Burstable,
                    ComputePointCost = savedSpec?.ComputePointCost ?? 0,
                    BaseImageUrl = savedSpec?.BaseImageUrl,
                    SshPublicKey = savedSpec?.SshPublicKey,
                    ReplicationFactor = savedSpec?.ReplicationFactor ?? 0,
                    GpuPciAddress = savedSpec?.GpuPciAddress,
                    GpuMode = savedSpec?.GpuMode ?? GpuMode.None,
                    TargetNodeId = savedSpec?.TargetNodeId,
                },
                Status = state,
                DiskPath = diskPath,
                ConfigPath = Path.Combine(vmDir, "domain.xml"),
                VncPort = vncPort,
                CreatedAt = Directory.Exists(vmDir)
                    ? Directory.GetCreationTimeUtc(vmDir)
                    : DateTime.UtcNow,
                StartedAt = state == VmStatus.Running ? global::System.DateTime.UtcNow : null,
                LastHeartbeat = DateTime.UtcNow
            };

            // -----------------------------------------------------------------
            // Recover services from SQLite if the DB record still exists.
            // After a crash the in-memory dict is empty but the DB may be intact.
            // -----------------------------------------------------------------
            try
            {
                var dbVm = await _repository.LoadVmAsync(vmId);
                if (dbVm?.Services.Count > 0)
                {
                    instance.Services = dbVm.Services;
                    _logger.LogInformation(
                        "Recovered {Count} service(s) from database for VM {VmId}",
                        instance.Services.Count, vmId);
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Could not load services from database for VM {VmId}", vmId);
            }

            // -----------------------------------------------------------------
            // For DHT VMs: recover peer ID from the dht-peer-id file on disk.
            // The DHT callback writes this file, and it survives crashes.
            // Re-populate the System service StatusMessage so heartbeats report
            // the peer ID without waiting for a callback that won't re-fire.
            // -----------------------------------------------------------------
            if ((savedSpec?.Role ?? VmRole.General) == VmRole.Dht)
            {
                var peerIdPath = Path.Combine(vmDir, "dht-peer-id");
                if (File.Exists(peerIdPath))
                {
                    try
                    {
                        var peerId = (await File.ReadAllTextAsync(peerIdPath, ct)).Trim();
                        if (!string.IsNullOrEmpty(peerId))
                        {
                            var systemService = instance.Services.FirstOrDefault(s => s.Name == "System");
                            if (systemService == null)
                            {
                                systemService = new VmServiceModel
                                {
                                    Name = "System",
                                    CheckType = CheckType.CloudInitDone,
                                    TimeoutSeconds = 300
                                };
                                instance.Services.Add(systemService);
                            }

                            systemService.Status = ServiceStatus.Ready;
                            systemService.StatusMessage = $"peerId={peerId}";
                            systemService.ReadyAt ??= DateTime.UtcNow;
                            systemService.LastCheckAt = DateTime.UtcNow;

                            _logger.LogInformation(
                                "Recovered DHT peer ID from disk for VM {VmId}: {PeerId}",
                                vmId, peerId.Length > 16 ? peerId[..16] + "..." : peerId);
                        }
                    }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex, "Could not read dht-peer-id for VM {VmId}", vmId);
                    }
                }
            }

            return instance;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to reconstruct VM {VmId}", vmId);
            return null;
        }
    }

    private async Task<long> GetDiskSizeAsync(string? diskPath, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(diskPath) || !File.Exists(diskPath))
            return 0;

        try
        {
            var result = await _executor.ExecuteAsync("qemu-img", $"info --force-share --output=json \"{diskPath}\"", ct);
            if (result.Success)
            {
                var json = System.Text.Json.JsonDocument.Parse(result.StandardOutput);
                if (json.RootElement.TryGetProperty("virtual-size", out var size))
                {
                    return size.GetInt64();
                }
            }
        }
        catch { }

        return new FileInfo(diskPath).Length;
    }

    private async Task UpdateNextVncPortAsync(CancellationToken ct)
    {
        var maxPort = _options.VncPortStart;
        foreach (var vm in _vms.Values)
        {
            int? port = vm.VncPort;
            if (port != null && port >= maxPort)
            {
                maxPort = (int)(port + 1);
            }
        }
        _nextVncPort = maxPort;
        _logger.LogDebug("Next VNC port set to {Port}", _nextVncPort);
    }

    /// <summary>
    /// Recalculate the next available vsock CID from existing VMs.
    /// CIDs 0-2 are reserved (hypervisor, reserved, host). Guest CIDs start at 3.
    /// </summary>
    private void UpdateNextVsockCid()
    {
        uint maxCid = 2; // Start scanning from 2 (host CID)
        foreach (var vm in _vms.Values)
        {
            if (vm.Spec.VsockCid.HasValue && vm.Spec.VsockCid.Value > maxCid)
            {
                maxCid = vm.Spec.VsockCid.Value;
            }
        }
        _nextVsockCid = maxCid + 1;
        _logger.LogDebug("Next vsock CID set to {Cid}", _nextVsockCid);
    }

    /// <summary>
    /// The state libvirt reports, or null when it gave no clear answer (it timed out,
    /// is restarting, or doesn't know the VM). No answer says nothing about the VM, and
    /// "Stopped" would get a healthy system VM deleted at once.
    /// </summary>
    private async Task<VmStatus?> GetVmStateFromLibvirtAsync(string vmId, CancellationToken ct)
    {
        var result = await _executor.ExecuteAsync("virsh", $"domstate {vmId}", ct);
        if (!result.Success) return null;

        return result.StandardOutput.Trim().ToLower() switch
        {
            "running" => VmStatus.Running,
            "paused" => VmStatus.Paused,
            "shut off" => VmStatus.Stopped,
            "crashed" => VmStatus.Error,
            "in shutdown" => VmStatus.Stopping,
            _ => null
        };
    }

    public async Task<VmOperationResult> CreateVmAsync(VmSpec spec, string? password = null, CancellationToken ct = default)
    {
        if (_isWindows)
        {
            _logger.LogWarning("VM creation not supported on Windows - requires Linux with KVM/libvirt");
            return VmOperationResult.Fail(spec.Id,
                "VM creation requires Linux with KVM/libvirt. Windows detected.", "PLATFORM_UNSUPPORTED");
        }

        // Precondition, checked before any disk work. GenerateLibvirtXml (STEP 4)
        // consumes SchedulingConfig + PerformanceEvaluation; reaching it without them
        // costs an overlay disk and a cloud-init clean (~60s on WSL2) per attempt.
        // CommandProcessorService.HandleCreateVmAsync has this same check for the
        // orchestrator-command path, but SystemVmReconciler → IVmDeploymentPipeline
        // → here never passes through it. This is the consumer, so the check belongs
        // here and covers every caller.
        if (!_nodeState.IsFullyInitialized)
        {
            _logger.LogWarning(
                "VM {VmId}: refusing create — node not fully initialized " +
                "(SchedulingConfig v{ConfigVersion}, PerformanceEvaluation {PerfStatus})",
                spec.Id,
                _nodeState.SchedulingConfig?.Version ?? 0,
                _nodeState.PerformanceEvaluation != null ? "received" : "pending");

            return VmOperationResult.Fail(spec.Id,
                "Node has not received both scheduling configuration and performance " +
                "evaluation from the orchestrator", "NOT_INITIALIZED");
        }

        if (!_initialized)
        {
            await InitializeAsync(ct);
        }

        var agentStops = ct;
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        ct = stop.Token;
        var ended = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        await _lock.WaitAsync(ct);
        var locked = true;
        try
        {
            if (_vms.ContainsKey(spec.Id) || !_creating.TryAdd(spec.Id, (stop, ended.Task)))
            {
                return VmOperationResult.Fail(spec.Id, "VM already exists", "DUPLICATE");
            }

            // Assign vsock CID if GPU proxy mode is requested
            if (spec.GpuMode == GpuMode.Proxied)
            {
                // Always generate auth token (needed for TCP fallback)
                spec.GpuProxyToken = GenerateGpuProxyToken();

                // Detect WSL2 — skip vsock (Hyper-V owns vsock layer).
                // Assign the CID BEFORE writing the registry so it can be
                // recorded for CID-based quota lookup on the vsock path.
                var isWsl2 = _isWsl2;
                if (!isWsl2)
                {
                    spec.VsockCid = _nextVsockCid++;
                    _logger.LogInformation(
                        "VM {VmId}: GPU proxy mode — assigned vsock CID {Cid}",
                        spec.Id, spec.VsockCid);
                }
                else
                {
                    _logger.LogInformation(
                        "VM {VmId}: GPU proxy mode (WSL2) — TCP transport, vsock skipped",
                        spec.Id);
                }

                // Append token to daemon's registry file
                // The daemon reloads on SIGHUP (sent after this write)
                try
                {
                    // Format: <token> <vm_id> <quota_bytes> <cid>
                    // quota_bytes: 0 = unlimited. cid: 0 = none (WSL2/TCP-only).
                    // Older 2- and 3-field lines remain valid (daemon treats
                    // missing fields as 0). The CID lets the daemon resolve
                    // vm_id + quota for vsock connections, which carry no token.
                    var quota = spec.GpuVramBytes is > 0 ? spec.GpuVramBytes.Value : 0;
                    var cid = spec.VsockCid ?? 0;
                    var tokenLine = $"{spec.GpuProxyToken} {spec.Id} {quota} {cid}\n";
                    await _gpuProxy.AddTokenAsync(tokenLine, ct);

                    // Signal daemon to reload tokens
                    var signalResult = await _executor.ExecuteAsync(
                        "pkill", "-HUP -f gpu-proxy-daemon", ct);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "VM {VmId}: Failed to register GPU proxy token", spec.Id);
                }

                // Ensure the GPU proxy daemon is running before the VM boots.
                // The daemon must be listening on vsock before the guest shim connects.
                var daemonStarted = await _gpuProxy.EnsureStartedAsync(ct);
                if (!daemonStarted)
                {
                    _logger.LogWarning(
                        "VM {VmId}: GPU proxy daemon could not be started — " +
                        "GPU proxying may not work until the daemon is available",
                        spec.Id);
                }
            }

            // Create VM instance tracking object
            var instance = new VmInstance
            {
                VmId = spec.Id,
                Name = spec.Name,
                Spec = spec,
                Status = VmStatus.Provisioning,
                CreatedAt = DateTime.UtcNow,
                LastHeartbeat = DateTime.UtcNow,
                VncPort = _nextVncPort++
            };

            _vms.Add(spec.Id, instance);
            await _repository.SaveVmAsync(instance);

            _logger.LogInformation("Creating VM {VmId}: {VCpus} vCPUs, {MemMB}MB RAM, {DiskGB}GB disk",
                spec.Id, spec.VirtualCpuCores, spec.MemoryBytes / 1024 / 1024, spec.DiskBytes / 1024 / 1024 / 1024);

            var vmDir = Path.Combine(_options.VmStoragePath, spec.Id);
            Directory.CreateDirectory(vmDir);
            if (OperatingSystem.IsLinux())
            {
                // 0750 root:kvm — libvirt-qemu (member of kvm group, gid 108) needs
                // directory execute to traverse and open disk.qcow2. 0700 broke VM
                // start because QEMU drops to libvirt-qemu before accessing the disk.
                // Others are still denied — tenant data remains isolated.
                await _executor.ExecuteAsync("chown", $"root:kvm \"{vmDir}\"", ct);
                File.SetUnixFileMode(vmDir,
                    UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                    UnixFileMode.GroupRead | UnixFileMode.GroupExecute); // 0750
            }

            // =====================================================
            // STEP 2: Prepare disk
            // =====================================================
            // Two paths, structurally distinct:
            //
            //   Fresh deploy (spec.DiskChunkMap is null/empty):
            //     Download/cache the base image, then create an empty qcow2
            //     overlay backed by it. The VM boots with the base providing
            //     the OS and the overlay absorbing all writes.
            //
            //   Migration (spec.DiskChunkMap is non-empty):
            //     Reconstruct a self-contained qcow2 directly from the block
            //     store's content-addressed chunks. No base image dependency
            //     on the target — the manifest is the contract. Phase I §3.3.
            //
            // Note: spec.BaseImageUrl and spec.BaseImageHash remain populated
            // on the migration path as provenance (recorded in the spec for
            // audit / heartbeat) but are NOT used to fetch or verify anything.
            // The disk identity comes from the manifest CIDs, not the base URL.
            string diskPath;
            string? dataDiskPath;
            // This can take hours on a slow line. Other VMs can be created meanwhile.
            _lock.Release();
            locked = false;
            try
            {
                dataDiskPath = await EnsureDataDiskAsync(spec, ct);

                if (spec.Snapshot != null) spec.DiskChunkMap = await ReadSnapshotAsync(spec.Snapshot, ct);
                if (spec.DiskChunkMap is { Count: > 0 })
                {
                    // ── Migration path ────────────────────────────────────
                    _logger.LogInformation(
                        "VM {VmId}: migration — reconstructing disk from {Count} blocks (rootCid={RootCid})",
                        spec.Id, spec.DiskChunkMap.Count, spec.DiskRootCid?[..12] ?? "?");

                    diskPath = Path.Combine(_options.VmStoragePath, spec.Id, "disk.qcow2");
                    instance.DiskPath = diskPath;

                    void Report(int written) => instance.DiskBuild = new(written, spec.DiskChunkMap.Count);
                    Report(0);
                    await ReconstructDiskAsync(
                        spec.Id, diskPath, spec.DiskChunkMap, spec.DiskBytes, spec.Snapshot, Report, ct);
                    instance.DiskBuild = null;

                    _logger.LogInformation(
                        "VM {VmId}: disk reconstruction complete", spec.Id);

                    // Phase H + fsck removal (2026-06-02): RunFsckOnOverlayAsync removed.
                    // The captured disk is a coherent point-in-time snapshot (Phase I:
                    // drive-backup sync=full inside a guest-fsfreeze envelope). Its ext4
                    // journal contains in-flight transactions from the moment of capture;
                    // the kernel's own journal layer replays these correctly at mount
                    // time. External fsck is the wrong boundary — it applies crash-
                    // recovery heuristics to a dataset that the kernel's journal layer
                    // can process faithfully.
                }
                else
                {
                    // ── Fresh deploy path ─────────────────────────────────
                    _logger.LogInformation(
                        "VM {VmId}: Downloading/preparing base image from {Url}",
                        spec.Id, spec.BaseImageUrl);

                    // Register for progress tracking before starting download
                    _imageManager.TrackDownload(spec.Id, spec.BaseImageUrl);

                    var imageResult = await _imageManager.EnsureImageAvailableAsync(
                        spec.BaseImageUrl,
                        spec.BaseImageHash ?? string.Empty,
                        ct);
                    var baseImagePath = imageResult.LocalPath;

                    // Record the SHA256 of the bytes we actually used into the spec.
                    // This is the identity of the base the overlay will be authored
                    // against. The heartbeat round-trips this back to the orchestrator
                    // so subsequent migrations of this VM carry the same hash for
                    // provenance. See BASE_IMAGE_DESIGN.md §4.5.
                    if (!string.Equals(spec.BaseImageHash, imageResult.Sha256, StringComparison.OrdinalIgnoreCase))
                    {
                        _logger.LogInformation(
                            "VM {VmId}: recording base image hash {Hash} into spec " +
                            "(orchestrator had {OrigHash})",
                            spec.Id,
                            imageResult.Sha256[..16],
                            string.IsNullOrEmpty(spec.BaseImageHash) ? "<empty>" : spec.BaseImageHash[..16]);
                    }
                    spec.BaseImageHash = imageResult.Sha256;
                    instance.Spec = spec;

                    _logger.LogInformation(
                        "VM {VmId}: Base image ready at {Path} (sha256={Hash})",
                        spec.Id, baseImagePath, imageResult.Sha256[..16]);

                    diskPath = await _imageManager.CreateOverlayDiskAsync(
                        baseImagePath, spec.Id, spec.DiskBytes, ct);
                    instance.DiskPath = diskPath;
                    _logger.LogInformation("VM {VmId}: Overlay disk created at {Path}", spec.Id, diskPath);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "VM {VmId}: Failed to prepare disk", spec.Id);
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);
                return VmOperationResult.Fail(spec.Id, $"Failed to prepare disk: {ex.Message}", "DISK_ERROR");
            }
            await _lock.WaitAsync(ct);
            locked = true;

            // =====================================================
            // STEP 2.5: Clean cloud-init state from the overlay
            // =====================================================
            // The cached base image is now immutable and content-addressed
            // (BASE_IMAGE_DESIGN.md §4.4). Cloud-init state cleaning runs here
            // against the per-VM overlay disk, writing the cleaning delta into
            // the overlay (~100 KB of CoW writes) and leaving the base
            // untouched. Works for both fresh deploys (clears any cloud-init
            // markers carried over from the upstream image) and migrations
            // (resets the source's instance-id so cloud-init re-runs on the
            // target — complements the fresh instance-id set in STEP 7).
            try
            {
                var cleanResult = await _cloudInitCleaner.CleanAsync(diskPath, ct);
                if (cleanResult.Success && cleanResult.MethodUsed != CleanMethod.Skipped)
                {
                    _logger.LogInformation(
                        "VM {VmId}: Overlay cloud-init cleaned: {Method} in {Duration}ms",
                        spec.Id,
                        cleanResult.MethodUsed,
                        cleanResult.Duration.TotalMilliseconds);
                }
                else if (!cleanResult.Success)
                {
                    _logger.LogWarning(
                        "VM {VmId}: Overlay cloud-init clean did not run: {Message}. " +
                        "VM may boot with stale cloud-init state from the source overlay.",
                        spec.Id, cleanResult.Message);
                }
            }
            catch (Exception ex)
            {
                // Non-fatal: cloud-init re-run on the target is still forced by
                // the fresh instance-id written in STEP 7. Cleaning is belt-and-
                // braces; logging is enough.
                _logger.LogWarning(ex,
                    "VM {VmId}: Cloud-init cleaning threw — proceeding anyway",
                    spec.Id);
            }

            // =====================================================
            // STEP 3: Create cloud-init ISO
            // =====================================================
            _logger.LogInformation("VM {VmId}: Creating cloud-init ISO", spec.Id);

            string cloudInitIso;
            try
            {
                cloudInitIso = await CreateCloudInitIsoAsync(spec, vmDir, password, ct);
            }
            catch (Exception ex)
            {
                // A VM without cloud-init never configures correctly: no network repair,
                // no SSH/CA, no readiness probing. Fail the deploy and surface the real
                // error instead of booting a silently-broken guest — the failure mode that
                // masked the migration regression. Mirrors STEP 2's overlay-disk handling.
                _logger.LogError(ex, "VM {VmId}: Failed to create cloud-init ISO", spec.Id);
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);
                return VmOperationResult.Fail(spec.Id,
                    $"Failed to create cloud-init ISO: {ex.Message}", "CLOUDINIT_ERROR");
            }

            if (string.IsNullOrEmpty(cloudInitIso))
            {
                // CreateCloudInitIsoAsync returns empty only when both genisoimage and
                // cloud-localds failed — a genuine ISO-build failure, not an optional step.
                _logger.LogError("VM {VmId}: cloud-init ISO creation produced no output", spec.Id);
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);
                return VmOperationResult.Fail(spec.Id,
                    "Cloud-init ISO creation produced no output", "CLOUDINIT_ERROR");
            }

            _logger.LogInformation("VM {VmId}: Cloud-init ISO created at {Path}", spec.Id, cloudInitIso);

            // =====================================================
            // STEP 4: Generate libvirt XML
            // =====================================================
            var vncPort = instance.VncPort ?? 5900;
            var domainXml = GenerateLibvirtXml(spec, diskPath, dataDiskPath, cloudInitIso, vncPort);

            var xmlPath = Path.Combine(vmDir, "domain.xml");
            await File.WriteAllTextAsync(xmlPath, domainXml, ct);
            instance.ConfigPath = xmlPath;

            _logger.LogInformation("VM {VmId}: Generated libvirt XML at {Path}", spec.Id, xmlPath);
            _logger.LogDebug("VM {VmId} XML content:\n{Xml}", spec.Id, domainXml);

            // =====================================================
            // STEP 5: Save VM metadata
            // =====================================================
            await SaveVmMetadataAsync(vmDir, spec, ct);

            // =====================================================
            // STEP 6: Define VM in libvirt
            // =====================================================
            if (spec.Category != VmCategory.System && !await DefineCustomerFilterAsync(ct))
            {
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);
                try { Directory.Delete(vmDir, recursive: true); } catch { }

                return VmOperationResult.Fail(spec.Id,
                    "The node could not separate this VM from the others", "NETWORK_FILTER_FAILED");
            }

            _logger.LogInformation("VM {VmId}: Defining VM in libvirt", spec.Id);

            var defineResult = await _executor.ExecuteAsync("virsh", $"define {xmlPath}", ct);
            if (!defineResult.Success)
            {
                _logger.LogError("VM {VmId}: Failed to define VM in libvirt: {Error}",
                    spec.Id, defineResult.StandardError);

                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);

                // Cleanup
                try { Directory.Delete(vmDir, recursive: true); } catch { }

                return VmOperationResult.Fail(spec.Id,
                    $"Failed to define VM: {defineResult.StandardError}", "DEFINE_FAILED");
            }

            _logger.LogInformation("VM {VmId}: Successfully defined in libvirt", spec.Id);

            // Update database with all paths
            await _repository.SaveVmAsync(instance);

            var autostartResult = await _executor.ExecuteAsync("virsh", $"autostart {spec.Id}", ct);

            if (autostartResult.Success)
            {
                _logger.LogInformation(
                    "✓ VM {VmId} configured for auto-start on host boot",
                    spec.Id);
            }
            else
            {
                _logger.LogWarning(
                    "⚠ Failed to enable auto-start for VM {VmId}: {Error}",
                    spec.Id, autostartResult.StandardError);
                // Non-fatal - continue with VM creation
            }

            // =====================================================
            // STEP 6.5: Bind GPU to VFIO (if GPU passthrough requested)
            // =====================================================
            if (!string.IsNullOrEmpty(spec.GpuPciAddress))
            {
                _logger.LogInformation("VM {VmId}: GPU passthrough requested for {PciAddr}",
                    spec.Id, spec.GpuPciAddress);

                var vfioBound = await BindToVfioAsync(spec.GpuPciAddress, spec.Id, ct);
                if (!vfioBound)
                {
                    _logger.LogError(
                        "VM {VmId}: Failed to bind GPU {PciAddr} to vfio-pci. " +
                        "VM will be created without GPU passthrough.",
                        spec.Id, spec.GpuPciAddress);
                    // Don't fail the VM — it was already defined. Log the error and let
                    // the operator investigate. The VM start will fail if libvirt can't
                    // access the device, which gives a clear error message.
                }
            }

            // =====================================================
            // STEP 7: Start the VM
            // =====================================================
            instance.Status = VmStatus.Provisioning;
            await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Provisioning);

            _logger.LogInformation("VM {VmId}: Starting VM", spec.Id);

            var startResult = await _executor.ExecuteAsync("virsh", $"start {spec.Id}", ct);
            if (startResult.Success)
            {
                instance.Status = VmStatus.Running;
                instance.StartedAt = DateTime.UtcNow;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Running);

                _logger.LogInformation("VM {VmId} started successfully", spec.Id);

                // Background task to get IP address
                _ = Task.Run(async () =>
                {
                    var ct = agentStops; // the creation has ended by then
                    await Task.Delay(TimeSpan.FromSeconds(15), ct);

                    await _lock.WaitAsync(ct);
                    try
                    {
                        if (_vms.TryGetValue(spec.Id, out var vm))
                        {
                            var ip = await GetVmIpAddressAsync(spec.Id, ct);
                            if (!string.IsNullOrEmpty(ip))
                            {
                                vm.Spec.IpAddress = ip;
                                await _repository.SaveVmAsync(vm);

                                await _repository.UpdateVmIpAsync(spec.Id, ip);
                                _logger.LogInformation("VM {VmId} obtained IP: {Ip}", spec.Id, ip);
                            }
                        }
                    }
                    finally
                    {
                        _lock.Release();
                    }
                }, agentStops);

                return VmOperationResult.Ok(spec.Id, VmStatus.Running);
            }
            else
            {
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);

                _logger.LogError("Failed to start VM {VmId}: {Error}", spec.Id, startResult.StandardError);
                return VmOperationResult.Fail(spec.Id, startResult.StandardError, "START_FAILED");
            }

        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "VM {VmId}: Unexpected error during creation", spec.Id);

            if (_vms.TryGetValue(spec.Id, out var instance))
            {
                instance.Status = VmStatus.Error;
                await _repository.UpdateVmStateAsync(spec.Id, VmStatus.Error);
            }

            return VmOperationResult.Fail(spec.Id, ex.Message, "UNEXPECTED_ERROR");
        }
        finally
        {
            if (locked) _lock.Release();
            if (_creating.TryRemove(new(spec.Id, (stop, ended.Task)))) ended.SetResult();
        }
    }

    /// <summary>
    /// Phase I: Reconstructs a VM disk from blocks stored in the local
    /// BlockStore VM. Produces a self-contained qcow2 — no backing file,
    /// no base-image dependency on the target.
    ///
    /// Steps:
    ///   1. Create a sparse temp raw file at the virtual disk size.
    ///   2. For each (offset, cid) in chunkMap: GET /blocks/{cid} from the
    ///      local blockstore (port 5090). The blockstore bitswap-fetches
    ///      from DHT providers automatically when the block is not cached
    ///      locally.
    ///   3. Open the block if it is encrypted, and write it at the correct offset in the raw
    ///      file. The orchestrator opens the keys, or the VM's owner. Blocks whose key isn't
    ///      open yet are left for later.
    ///   4. Convert raw → qcow2 (skipping zero regions for sparseness).
    ///   5. Delete the temp raw file.
    ///
    /// The resulting disk.qcow2 is a complete qcow2 image containing the
    /// merged disk contents captured at the source's QMP snapshot point.
    /// No qemu-img rebase, no backing chain — the manifest CIDs are the
    /// full contract. See PHASE_I_FULL_DISK_REPLICATION.md §3.3.
    /// </summary>
    /// <param name="snapshot">What the blocks belong to in the stores, if not to the VM itself.</param>
    /// <param name="progress">Told how many blocks are written.</param>
    internal async Task ReconstructDiskAsync(
        string ownerId,
        string diskPath,
        Dictionary<long, string> chunkMap,
        long virtualSizeBytes,
        SnapshotSource? snapshot,
        Action<int> progress,
        CancellationToken ct)
    {
        var rawPath = diskPath + ".migration.raw";

        // Ensure the destination directory exists. On the migration path,
        // STEP 2 in CreateVmAsync no longer pre-creates the per-VM directory
        // via CreateOverlayDiskAsync — we create it here so the qemu-img
        // convert output below has a place to land.
        Directory.CreateDirectory(Path.GetDirectoryName(diskPath)!);

        try
        {
            // ── Step 1: Sparse raw file ──────────────────────────────────────
            // SetLength creates a sparse file on Linux — no disk space allocated
            // for zero regions, making this instant regardless of virtual size.
            await using (var raw = new FileStream(
                rawPath, FileMode.Create, FileAccess.Write, FileShare.None,
                bufferSize: 4096, useAsync: true))
            {
                raw.SetLength(virtualSizeBytes);

                // ── Step 2 + 3: Fetch each block and write at correct offset ──
                // The store may have to get a block from another node first. It gives up by
                // itself when nothing arrives, so this only has to be longer than one block
                // takes on a slow line.
                var (http, blockstoreAddr) = await BlockStoreAsync(ct);
                using var _ = http;

                var keys = new CopyKeyRing(ownerId, _orchestrator.Value, _logger);
                var locks = await keys.LockedForAsync(ct);
                // What the first copy round finds: only blocks that change here are sent again.
                var known = new NodeAgent.Services.LazysyncState { Chunks = new(chunkMap), LockedFor = locks == null ? null : CopyKeys.NameOf(locks) };
                var written = 0;
                using var oneWrites = new SemaphoreSlim(1);
                // Each block once, for all the places that it is at.
                for (var left = chunkMap.OrderBy(kv => kv.Key).GroupBy(kv => kv.Value, kv => kv.Key).ToList(); left.Count > 0;)
                {
                    var locked = new List<IGrouping<string, long>>();
                    await Parallel.ForEachAsync(left, new ParallelOptions { MaxDegreeOfParallelism = BlocksAtOnce, CancellationToken = ct }, async (places, ct) =>
                    {
                        var bytes = await FetchBlockAsync(http, blockstoreAddr, places.Key, snapshot?.Id ?? ownerId, ct);
                        await oneWrites.WaitAsync(ct);
                        try
                        {
                            string? print = null;
                            if (CopyCipher.LocksOf(bytes) is { } copyLocks)
                            {
                                if (await keys.OpenAsync(copyLocks, ct) is not { } key)
                                {
                                    locked.Add(places);
                                    return;
                                }
                                bytes = CopyCipher.Decrypt(bytes, key.Key);
                                // The others are replaced, by blocks that everybody who should can open.
                                if (!key.ByOwner && (copyLocks.Owner != null || locks?.Owner == null))
                                    print = NodeAgent.Services.LazysyncDaemon.ComputeCidV1(bytes);
                            }

                            foreach (var offset in places)
                            {
                                if (print != null) known.Prints[offset] = print;
                                raw.Seek(offset, SeekOrigin.Begin);
                                await raw.WriteAsync(bytes, ct);
                                written++;
                            }
                            progress(written);
                        }
                        finally
                        {
                            oneWrites.Release();
                        }
                    });
                    left = locked;
                    if (left.Count > 0) await keys.UntilOneOpensAsync(ct);
                }
                // The blocks of a snapshot are not the VM's own: its copies begin anew.
                if (snapshot == null)
                    await known.SaveAsync(Path.Combine(Path.GetDirectoryName(diskPath)!, "lazysync.json"));
            } // FileStream disposed — file is flushed

            // ── Step 4: Convert raw → qcow2 ─────────────────────────────────
            // -S 65536: skip zero regions (keeps the qcow2 sparse).
            // No backing file — the qcow2 is self-contained. Phase I §3.3.
            var convertResult = await _executor.ExecuteAsync(
                "qemu-img",
                $"convert -f raw -O qcow2 -S 65536 \"{rawPath}\" \"{diskPath}\"",
                TimeSpan.FromMinutes(30),
                ct);

            if (!convertResult.Success)
                throw new Exception(
                    $"qemu-img convert failed: {convertResult.StandardError}");
        }
        finally
        {
            // ── Step 5: Clean up ─────────────────────────────────────────────
            if (File.Exists(rawPath))
                try { File.Delete(rawPath); } catch { /* non-fatal */ }
        }
    }

    /// <summary>
    /// The store asks another node for each. Measured between two stores on simulated lines: four at
    /// once took 5% less time than one after another with 4 Mbit/s, 20 to 30% with 20, over 50% with 100.
    /// </summary>
    private const int BlocksAtOnce = 4;

    private static async Task<byte[]> FetchBlockAsync(HttpClient http, string address, string cid, string owner, CancellationToken ct)
    {
        // ?owner= causes the blockstore to index this CID under the VM's
        // owner file on receipt, making it visible to /owners/{vmId} queries
        // and the pre-flight check on subsequent migrations.
        var url = $"{address}/blocks/{Uri.EscapeDataString(cid)}?owner={Uri.EscapeDataString(owner)}";
        HttpResponseMessage response;
        try
        {
            response = await http.GetAsync(url, ct);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            throw new Exception($"Block fetch failed for CID {cid[..12]}: {ex.Message}", ex);
        }
        using (response)
        {
            if (!response.IsSuccessStatusCode)
                throw new Exception($"BlockStore returned {response.StatusCode} for CID {cid[..12]}");
            return await response.Content.ReadAsByteArrayAsync(ct);
        }
    }

    /// <summary>Which block of a snapshot belongs where on the disk.</summary>
    internal async Task<Dictionary<long, string>> ReadSnapshotAsync(SnapshotSource snapshot, CancellationToken ct)
    {
        var (http, blockstoreAddr) = await BlockStoreAsync(ct);
        using var _ = http;
        var chunkMap = new Dictionary<long, string>();
        foreach (var list in snapshot.Lists)
        {
            using var response = await http.GetAsync(
                $"{blockstoreAddr}/blocks/{Uri.EscapeDataString(list)}?owner={Uri.EscapeDataString(snapshot.Id)}", ct);
            if (!response.IsSuccessStatusCode)
                throw new Exception($"BlockStore returned {response.StatusCode} for a list of snapshot {snapshot.Id}");
            // "<place in bytes> <block>", as the block stores write it (blockstore/src/confirm.go).
            foreach (var line in (await response.Content.ReadAsStringAsync(ct)).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                var space = line.IndexOf(' ');
                chunkMap.Add(long.Parse(line.AsSpan(0, space), CultureInfo.InvariantCulture), line[(space + 1)..]);
            }
        }
        return chunkMap;
    }

    /// <summary>The block store on this node. The caller disposes the client.</summary>
    private async Task<(HttpClient Http, string Address)> BlockStoreAsync(CancellationToken ct)
    {
        var address = LazysyncDaemon.BlockStoreApiOf(GetRunningVms())
            ?? throw new Exception("No local BlockStore VM running — cannot reconstruct disk");
        return (new HttpClient(new SocketsHttpHandler { ConnectTimeout = TimeSpan.FromSeconds(30) })
        {
            Timeout = TimeSpan.FromMinutes(10),
            DefaultRequestHeaders = { Authorization = await _obligationState.GetBlockStoreKeyAsync(ct) }
        }, address);
    }

    private async Task SaveVmMetadataAsync(string vmDir, VmSpec spec, CancellationToken ct)
    {
        var metadataPath = Path.Combine(vmDir, "metadata.json");
        await File.WriteAllTextAsync(metadataPath,
            JsonSerializer.Serialize(spec, JsonOptions.Default), ct);
    }

    public Task<VmOperationResult> StartVmAsync(string vmId, CancellationToken ct = default) =>
        StartAsync(vmId, vm => StartDomainAsync(vm, ct), ct);

    public Task<VmOperationResult> StartVmAsync(string vmId, VmSize size, CancellationToken ct = default) =>
        StartAsync(vmId, vm => StartWithSizeAsync(vm, size, ct), ct);

    public Task<VmOperationResult> StartVmFromSnapshotAsync(string vmId, string snapshotId, CancellationToken ct = default) =>
        StartAsync(vmId, vm => StartWithDiskAsync(vm, SnapshotDiskPath(vmId, snapshotId), ct), ct);

    private async Task<VmOperationResult> StartAsync(string vmId, Func<VmInstance, Task<VmOperationResult>> start, CancellationToken ct)
    {
        if (!_initialized) await InitializeAsync(ct);

        if (!_vms.TryGetValue(vmId, out var instance))
        {
            // NOT_FOUND is a definitive answer: the orchestrator treats it as "this node
            // no longer has the VM" and stops restarting it here. So it is only given
            // when both lookups really ran and came back empty. A database or libvirt
            // error throws or fails with its own code instead (fail closed).
            instance = await _repository.LoadVmAsync(vmId, throwOnError: true);
            if (instance != null)
            {
                _vms[vmId] = instance;
                _logger.LogInformation("Recovered VM {VmId} from database", vmId);
            }
            else
            {
                var listResult = await _executor.ExecuteAsync("virsh", "list --all --uuid", ct);
                if (!listResult.Success)
                {
                    return VmOperationResult.Fail(vmId,
                        $"Could not list libvirt domains: {listResult.StandardError.Trim()}",
                        "LIBVIRT_UNAVAILABLE");
                }

                var definedInLibvirt = listResult.StandardOutput
                    .Split('\n', StringSplitOptions.RemoveEmptyEntries)
                    .Any(line => string.Equals(line.Trim(), vmId, StringComparison.OrdinalIgnoreCase));

                if (!definedInLibvirt)
                {
                    return VmOperationResult.Fail(vmId, "VM not found", "NOT_FOUND");
                }

                instance = await ReconstructVmInstanceAsync(vmId, ct);
                if (instance == null)
                {
                    return VmOperationResult.Fail(vmId,
                        "VM is defined in libvirt but could not be reconstructed",
                        "RECONSTRUCT_FAILED");
                }

                _vms[vmId] = instance;
                await _repository.SaveVmAsync(instance);
            }
        }

        if (instance.ComplianceHold)
        {
            _logger.LogWarning("Refusing to start VM {VmId} — administratively held", vmId);
            return VmOperationResult.Fail(vmId, "VM is administratively held", "VM_HELD");
        }

        _logger.LogInformation("Starting VM {VmId}", vmId);

        // Its disk must not change while it is being read.
        CopyRound? round;
        lock (_copyRoundLock)
        {
            _starting.Add(vmId);
            _copyRounds.TryGetValue(vmId, out round);
        }
        try
        {
            if (round != null) await round.EndAsync(ct);
            if (Directory.Exists(Path.GetDirectoryName(DiskPath(vmId)))) SettleDisk(vmId);
            return await start(instance);
        }
        finally
        {
            lock (_copyRoundLock) _starting.Remove(vmId);
        }
    }

    private async Task<VmOperationResult> StartDomainAsync(VmInstance instance, CancellationToken ct)
    {
        var vmId = instance.VmId;
        instance.StoppedVersion = null;
        var result = await _executor.ExecuteAsync("virsh", $"start {vmId}", ct);

        if (result.Success || result.StandardError.Contains("already active"))
        {
            instance.Status = VmStatus.Running;
            instance.StartedAt = DateTime.UtcNow;
            instance.Spec.VcpuQuotaAppliedAt = null; // libvirt forgets the cap when a VM is off

            // NEW: Persist state change
            await _repository.UpdateVmStateAsync(vmId, VmStatus.Running);

            // A started VM should survive a host/libvirtd restart. Re-enable autostart
            // (idempotent) — also restores it for a VM whose autostart was disabled while
            // it was under a compliance hold.
            await _executor.ExecuteAsync("virsh", $"autostart {vmId}", ct);

            return VmOperationResult.Ok(vmId, VmStatus.Running);
        }

        _logger.LogError("Failed to start VM {VmId}: {Error}", vmId, result.StandardError);
        return VmOperationResult.Fail(vmId, result.StandardError, "START_FAILED");
    }

    internal string DiskPath(string vmId) => Path.Combine(_options.VmStoragePath, vmId, "disk.qcow2");

    /// <summary>The disk of a snapshot that the VM is to go back to, once it is built.</summary>
    internal string SnapshotDiskPath(string vmId, string snapshotId) => $"{DiskPath(vmId)}.snapshot-{snapshotId}";

    // The VM's disk, while it is not known yet whether the VM starts with another one.
    private string DiskBeforePath(string vmId) => DiskPath(vmId) + ".before";

    /// <summary>
    /// The agent may have been killed in the middle of StartWithDiskAsync. Without a disk, the VM
    /// gets its own back. With one, it had already gone back to the snapshot.
    /// </summary>
    private void SettleDisk(string vmId)
    {
        if (!File.Exists(DiskPath(vmId)) && File.Exists(DiskBeforePath(vmId))) File.Move(DiskBeforePath(vmId), DiskPath(vmId));
        File.Delete(DiskBeforePath(vmId));
    }

    /// <summary>Starts the VM with another disk. If that doesn't work, it has its own again.</summary>
    private async Task<VmOperationResult> StartWithDiskAsync(VmInstance instance, string newDisk, CancellationToken ct)
    {
        var vmId = instance.VmId;
        var state = await _executor.ExecuteAsync("virsh", $"domstate {vmId}", ct);
        if (!state.Success || state.StandardOutput.Trim() != "shut off")
            return VmOperationResult.Fail(vmId, "The VM must be off to go back to a snapshot", "NOT_OFF");
        if (!File.Exists(newDisk))
            return VmOperationResult.Fail(vmId, "The disk of the snapshot is not on this node", "NO_SNAPSHOT_DISK");

        var definition = await _executor.ExecuteAsync("virsh", $"dumpxml --inactive {vmId}", ct);
        if (!definition.Success)
            return VmOperationResult.Fail(vmId, definition.StandardError.Trim(), "LIBVIRT_UNAVAILABLE");
        if (XDocument.Parse(definition.StandardOutput).Descendants("disk").First(d => (string?)d.Attribute("device") == "disk")
                .Element("source")?.Attribute("file")?.Value != DiskPath(vmId))
            return VmOperationResult.Fail(vmId, "The VM uses another disk now", "OTHER_DISK");

        File.Move(DiskPath(vmId), DiskBeforePath(vmId));
        File.Move(newDisk, DiskPath(vmId));
        VmOperationResult? started = null;
        try
        {
            started = await StartDomainAsync(instance, ct);
        }
        finally
        {
            if (started?.Success != true) File.Move(DiskBeforePath(vmId), DiskPath(vmId), overwrite: true);
            else File.Delete(DiskBeforePath(vmId));
        }
        if (started.Success) _logger.LogInformation("VM {VmId} went back to a snapshot", vmId);
        return started;
    }

    /// <summary>
    /// If the VM doesn't start with its new size, it gets the old one back: it is off all the
    /// time, so nothing was written to the new part of its disk.
    /// </summary>
    private async Task<VmOperationResult> StartWithSizeAsync(VmInstance instance, VmSize size, CancellationToken ct)
    {
        var vmId = instance.VmId;
        var state = await _executor.ExecuteAsync("virsh", $"domstate {vmId}", ct);
        if (!state.Success || state.StandardOutput.Trim() != "shut off")
            return VmOperationResult.Fail(vmId, "The VM must be off to change its size", "NOT_OFF");

        var definition = await _executor.ExecuteAsync("virsh", $"dumpxml --inactive --security-info {vmId}", ct);
        if (!definition.Success)
            return VmOperationResult.Fail(vmId, definition.StandardError.Trim(), "LIBVIRT_UNAVAILABLE");

        var before = new VmSize
        {
            VirtualCpuCores = instance.Spec.VirtualCpuCores,
            MemoryBytes = instance.Spec.MemoryBytes,
            DiskBytes = instance.Spec.DiskBytes,
            ComputePointCost = instance.Spec.ComputePointCost,
        };
        if (size.VirtualCpuCores < 1 || size.MemoryBytes <= 0 || size.DiskBytes < before.DiskBytes)
            return VmOperationResult.Fail(vmId, "A VM's disk can't get smaller", "INVALID_SIZE");

        var xml = XDocument.Parse(definition.StandardOutput);
        var disk = xml.Descendants("disk").First(d => (string?)d.Attribute("device") == "disk")
            .Element("source")!.Attribute("file")!.Value;
        SetSize(xml, size, CpuShares(size.ComputePointCost, _nodeState.PerformanceEvaluation?.TotalComputePoints ?? 0),
            _diskLimits.For(instance.Spec.Category, size.ComputePointCost));

        var error = await ApplySizeAsync(instance, size, xml.ToString(), disk, ct);
        if (error == null)
        {
            var started = await StartDomainAsync(instance, ct);
            if (started.Success)
            {
                _logger.LogInformation("VM {VmId} runs with its new size: {Size}", vmId, size);
                return started;
            }
            error = started.ErrorMessage;
        }

        _logger.LogWarning("VM {VmId} didn't start with {Size}: {Error}. It gets its old size back", vmId, size, error);
        if (await ApplySizeAsync(instance, before, definition.StandardOutput, disk, CancellationToken.None) is { } stuck)
            _logger.LogError("VM {VmId} didn't get its old size back: {Error}", vmId, stuck);
        return VmOperationResult.Fail(vmId, error ?? "start failed", "RESIZE_FAILED");
    }

    /// <summary>Null, or why it failed.</summary>
    private async Task<string?> ApplySizeAsync(
        VmInstance instance, VmSize size, string definition, string disk, CancellationToken ct)
    {
        var info = await _executor.ExecuteAsync("qemu-img", $"info --output=json \"{disk}\"", ct);
        if (!info.Success) return info.StandardError.Trim();
        using (var json = JsonDocument.Parse(info.StandardOutput))
        {
            var bytes = json.RootElement.GetProperty("virtual-size").GetInt64();
            if (bytes != size.DiskBytes)
            {
                var shrink = size.DiskBytes < bytes ? "--shrink " : "";
                var resize = await _executor.ExecuteAsync("qemu-img", $"resize -f qcow2 {shrink}\"{disk}\" {size.DiskBytes}", ct);
                if (!resize.Success) return resize.StandardError.Trim();
            }
        }

        var vmDir = Path.Combine(_options.VmStoragePath, instance.VmId);
        var path = Path.Combine(vmDir, "domain.xml");
        await File.WriteAllTextAsync(path, definition, ct);
        var define = await _executor.ExecuteAsync("virsh", $"define {path}", ct);
        if (!define.Success) return define.StandardError.Trim();

        instance.Spec.VirtualCpuCores = size.VirtualCpuCores;
        instance.Spec.MemoryBytes = size.MemoryBytes;
        instance.Spec.DiskBytes = size.DiskBytes;
        instance.Spec.ComputePointCost = size.ComputePointCost;
        await _repository.SaveVmAsync(instance);
        await SaveVmMetadataAsync(vmDir, instance.Spec, ct);
        return null;
    }

    internal static void SetSize(XDocument definition, VmSize size, int cpuShares, DiskLimit? diskLimit)
    {
        var domain = definition.Root!;
        domain.Element("vcpu")!.ReplaceWith(new XElement("vcpu", new XAttribute("placement", "static"), size.VirtualCpuCores));
        domain.Element("currentMemory")?.Remove(); // without it, a VM has all its memory
        domain.Element("memory")!.ReplaceWith(new XElement("memory", new XAttribute("unit", "bytes"), size.MemoryBytes));
        domain.Element("cputune")?.Element("shares")?.SetValue(cpuShares);

        if (diskLimit == null) return;
        var disk = domain.Descendants("disk").First(d => (string?)d.Attribute("device") == "disk");
        disk.Element("iotune")?.Remove();
        disk.Add(IoTune(diskLimit));
    }

    public async Task<bool> SetAutostartAsync(string vmId, bool enabled, CancellationToken ct = default)
    {
        var args = enabled ? $"autostart {vmId}" : $"autostart --disable {vmId}";
        var result = await _executor.ExecuteAsync("virsh", args, ct);
        if (result.Success)
        {
            _logger.LogInformation("VM {VmId} autostart {State}", vmId, enabled ? "enabled" : "disabled");
            return true;
        }
        _logger.LogWarning(
            "Failed to set autostart={Enabled} for VM {VmId}: {Error}",
            enabled, vmId, result.StandardError);
        return false;
    }

    public async Task<bool> SetComplianceHoldAsync(string vmId, bool held, CancellationToken ct = default)
    {
        if (!_vms.TryGetValue(vmId, out var vm))
        {
            vm = await _repository.LoadVmAsync(vmId);
            if (vm == null) return false;
            _vms[vmId] = vm;
        }

        if (vm.ComplianceHold != held)
        {
            vm.ComplianceHold = held;
            await _repository.SaveVmAsync(vm);
            _logger.LogInformation("VM {VmId} compliance hold {State}", vmId, held ? "set" : "lifted");
        }

        // Held → no autostart (host restart won't revive it). Released → restore.
        await SetAutostartAsync(vmId, enabled: !held, ct);
        return true;
    }

    public async Task<VmOperationResult> StopVmAsync(string vmId, bool force = false, CancellationToken ct = default)
    {
        if (!_initialized) await InitializeAsync(ct);

        _logger.LogInformation("Stopping VM {VmId} (force={Force})", vmId, force);

        var existsInLibvirt = await VmExistsAsync(vmId, ct);
        if (!existsInLibvirt)
        {
            _vms.Remove(vmId);
            lock (_previousCpuSamples)
            {
                _previousCpuSamples.Remove(vmId);
            }
            await _repository.DeleteVmAsync(vmId);
            _logger.LogInformation("Removed non-existent VM {VmId} from tracking and database", vmId);
            return VmOperationResult.Fail(vmId, "VM not found in libvirt", "NOT_FOUND");
        }

        var statusBefore = VmStatus.Stopped;
        if (_vms.TryGetValue(vmId, out var instance))
        {
            statusBefore = instance.Status;
            instance.Status = VmStatus.Stopping;
            await _repository.UpdateVmStateAsync(vmId, VmStatus.Stopping);
        }

        // Nothing may be lost by a normal stop. Forcing is pulling the plug: it doesn't wait.
        if (!force)
        {
            CopyRound? round;
            lock (_copyRoundLock) _copyRounds.TryGetValue(vmId, out round);
            if (round != null) await round.EndAsync(ct);
        }

        // Stop the domain. Graceful ACPI shutdown by default; force => immediate
        // power-off. (This method previously held RestartVmAsync's body — reset/reboot,
        // or virsh start when "not running" — so a Stop rebooted the VM and left it
        // Running. Fixed here.)
        var verb = force ? "destroy" : "shutdown";
        var result = await _executor.ExecuteAsync("virsh", $"{verb} {vmId}", ct);

        var alreadyOff = result.StandardError.Contains("not running", StringComparison.OrdinalIgnoreCase);

        if (result.Success || alreadyOff)
        {
            if (_vms.TryGetValue(vmId, out var stopped))
            {
                // shutdown is asynchronous (guest ACPI) — leave Stopping and let the
                // heartbeat confirm Stopped. destroy is immediate — mark Stopped now.
                var newStatus = force ? VmStatus.Stopped : VmStatus.Stopping;
                stopped.Status = newStatus;
                if (newStatus == VmStatus.Stopped) stopped.StoppedAt = DateTime.UtcNow;
                await _repository.UpdateVmStateAsync(vmId, newStatus);
            }
            return VmOperationResult.Ok(vmId, force ? VmStatus.Stopped : VmStatus.Stopping);
        }

        // It is not stopping. Left as Stopping, it would stay so for as long as it runs.
        if (instance != null)
        {
            instance.Status = statusBefore;
            await _repository.UpdateVmStateAsync(vmId, statusBefore);
        }

        _logger.LogError("Failed to stop VM {VmId}: {Error}", vmId, result.StandardError);
        return VmOperationResult.Fail(vmId, result.StandardError, "STOP_FAILED");
    }

    public async Task<VmOperationResult> RestartVmAsync(string vmId, bool force = false, CancellationToken ct = default)
    {
        if (!_initialized) await InitializeAsync(ct);

        if (_vms.TryGetValue(vmId, out var heldCheck) && heldCheck.ComplianceHold)
        {
            _logger.LogWarning("Refusing to restart VM {VmId} — administratively held", vmId);
            return VmOperationResult.Fail(vmId, "VM is administratively held", "VM_HELD");
        }

        _logger.LogInformation("Restarting VM {VmId} (force={Force})", vmId, force);
        // virsh reset/reboot only works on running domains.
        // For stopped domains (defined but not started), use virsh start instead.
        var domainIsRunning = _vms.TryGetValue(vmId, out var tracked)
            && tracked.Status == VmStatus.Running;

        CommandResult result = new() { ExitCode = -1 };
        if (!domainIsRunning)
        {
            _logger.LogInformation(
                "VM {VmId} is not running — using virsh start instead of reset/reboot", vmId);
            result = await _executor.ExecuteAsync("virsh", $"start {vmId}", ct);
        }
        // "already active": the tracked status was behind, e.g. right after an earlier restart.
        if (domainIsRunning || result.StandardError.Contains("already active"))
        {
            var command = force ? "reset" : "reboot";
            result = await _executor.ExecuteAsync("virsh", $"{command} {vmId}", ct);
        }

        if (result.Success)
        {
            if (_vms.TryGetValue(vmId, out var restarted))
            {
                restarted.Status = VmStatus.Provisioning;
                restarted.StartedAt = DateTime.UtcNow;
                // Persist state change
                await _repository.UpdateVmStateAsync(vmId, VmStatus.Provisioning);
            }
            return VmOperationResult.Ok(vmId, VmStatus.Running);
        }
        _logger.LogError("Failed to restart VM {VmId}: {Error}", vmId, result.StandardError);
        return VmOperationResult.Fail(vmId, result.StandardError, "RESTART_FAILED");
    }

    public async Task<string?> GetBootIdAsync(string vmId, CancellationToken ct = default)
    {
        if (await AskGuestAsync("guest-file-open", "\"path\":\"/proc/sys/kernel/random/boot_id\",\"mode\":\"r\"") is not { } opened)
            return null;
        var handle = $"\"handle\":{opened.GetInt64()}";
        var read = await AskGuestAsync("guest-file-read", handle);
        await AskGuestAsync("guest-file-close", handle);
        return read is { } file && file.TryGetProperty("buf-b64", out var text)
            ? global::System.Text.Encoding.ASCII.GetString(Convert.FromBase64String(text.GetString() ?? "")).Trim() is { Length: > 0 } id ? id : null
            : null;

        async Task<JsonElement?> AskGuestAsync(string command, string arguments)
        {
            var json = $"{{\"execute\":\"{command}\",\"arguments\":{{{arguments}}}}}".Replace("\"", "\\\"");
            var answer = await _executor.ExecuteAsync(
                "virsh", $"qemu-agent-command --timeout 5 {vmId} \"{json}\"", TimeSpan.FromSeconds(10), ct);
            return answer.Success
                ? JsonDocument.Parse(answer.StandardOutput).RootElement.GetProperty("return").Clone()
                : null;
        }
    }

    public async Task<VmOperationResult> DeleteVmAsync(string vmId, CancellationToken ct = default)
    {
        if (!_initialized) await InitializeAsync(ct);

        _logger.LogInformation("Deleting VM {VmId}", vmId);

        if (_creating.TryGetValue(vmId, out var creation))
        {
            try { creation.Stop.Cancel(); }
            catch (ObjectDisposedException) { } // it just ended
            await creation.Ended.WaitAsync(ct);
        }

        if (!_vms.TryGetValue(vmId, out var instance)) { 
            // Try to recover from database
            instance = await _repository.LoadVmAsync(vmId);
            if (instance != null)
            {
                _vms[vmId] = instance;
                _logger.LogInformation("Recovered VM {VmId} from database for deletion", vmId);
            }
            else if (await VmExistsAsync(vmId, ct))
            {
                instance = await ReconstructVmInstanceAsync(vmId, ct);
                if (instance == null)
                    return VmOperationResult.Fail(vmId,
                        "VM is defined in libvirt but could not be read", "RECONSTRUCT_FAILED");

                _vms[vmId] = instance;
                await _repository.SaveVmAsync(instance);
            }
            if (instance == null)
            {
                // ====================================================================
                // RECONCILIATION: VM doesn't exist - treat as successful deletion
                // This makes delete operations idempotent and prevents stuck VMs
                // ====================================================================
                _logger.LogInformation(
                    "✓ VM {VmId} not found for deletion - already deleted (idempotent success). " +
                    "Cleaning up any remaining local state.",
                    vmId);
                
                // Clean up any orphaned resources that might still exist
                await _repository.DeleteVmAsync(vmId);
                CleanupVmDirectory(vmId, orphaned: true);
                
                return VmOperationResult.Ok(vmId, VmStatus.Stopped);
            }
        }

        // Stop it unless it is known to be off. While it may still be running, its files
        // and its record must stay: without them nobody would know that it runs. The
        // caller tries again. (A process that waits for a hung disk can't be killed.)
        if (await GetVmStateFromLibvirtAsync(vmId, ct) != VmStatus.Stopped)
        {
            var destroyed = await _executor.ExecuteAsync("virsh", $"destroy {vmId}", ct);
            var notThere = SaysNoSuchVm(destroyed)
                || destroyed.StandardError.Contains("domain is not running");

            if (!destroyed.Success && !notThere)
            {
                _logger.LogError("VM {VmId} could not be stopped, so it is not deleted: {Error}",
                    vmId, destroyed.StandardError);
                return VmOperationResult.Fail(vmId, destroyed.StandardError, "DESTROY_FAILED");
            }
            await Task.Delay(500, ct);
        }

        // Return GPU to host if passthrough was active
        if (!string.IsNullOrEmpty(instance.Spec.GpuPciAddress))
        {
            await UnbindFromVfioAsync(instance.Spec.GpuPciAddress, vmId, ct);
        }

        // Undefine from libvirt. Not with --remove-all-storage: that could also delete the
        // data disk, which outlives the VM. CleanupVmDirectory deletes the VM's own disk.
        var undefResult = await _executor.ExecuteAsync("virsh", $"undefine {vmId} --nvram", ct);

        if (!undefResult.Success && !undefResult.StandardError.Contains("not found"))
        {
            _logger.LogWarning("Failed to undefine VM {VmId}: {Error}", vmId, undefResult.StandardError);
        }

        // Remove from tracking
        _vms.Remove(vmId);
        lock (_previousCpuSamples)
        {
            _previousCpuSamples.Remove(vmId);
        }

        // Remove from database
        await _repository.DeleteVmAsync(vmId);

        // Terminate GPU proxy session (token removal, SIGHUP, TCP force-close).
        await _gpuProxy.CleanupGpuProxySessionAsync(instance.Spec, removeToken: true, ct);

        // A VM without copies has blocks only from a move. The store has to forget them, and the
        // version they are of, before the VM can move back here. The blocks of any other VM may
        // be a copy now that it moved to another node, so the store decides about them.
        if (instance.Spec.ReplicationFactor == 0)
            await NotifyBlockstoreOwnerDeleteAsync(vmId, ct);

        // Clean up directory
        CleanupVmDirectory(vmId, orphaned: false);

        return VmOperationResult.Ok(vmId, VmStatus.Stopped);
    }

    internal static string DataDiskPath(LibvirtVmManagerOptions options, VmRole role) =>
        Path.Combine(options.VmStoragePath, "data", $"{role.ToString().ToLowerInvariant()}.qcow2");

    /// <summary>
    /// The data disk of the VM's role, created empty if there is none yet. It lies outside
    /// the VM's directory, so deleting the VM leaves it. The guest formats it. QEMU locks
    /// the file, so two VMs can never use it at the same time. An existing disk grows to the
    /// size asked for, but never shrinks: that would cut off data.
    /// </summary>
    internal async Task<string?> EnsureDataDiskAsync(VmSpec spec, CancellationToken ct)
    {
        if (spec.DataDiskBytes <= 0) return null;

        var path = DataDiskPath(_options, spec.Role);
        var dir = Path.GetDirectoryName(path)!;
        if (File.Exists(path))
        {
            var info = await _executor.ExecuteAsync("qemu-img", $"info --output=json \"{path}\"", ct);
            if (!info.Success)
                throw new InvalidOperationException($"Failed to read data disk: {info.StandardError}");
            using var json = JsonDocument.Parse(info.StandardOutput);
            var size = json.RootElement.GetProperty("virtual-size").GetInt64();

            if (size < spec.DataDiskBytes)
            {
                var resize = await _executor.ExecuteAsync(
                    "qemu-img", $"resize \"{path}\" {spec.DataDiskBytes}", ct);
                if (!resize.Success)
                    throw new InvalidOperationException($"Failed to grow data disk: {resize.StandardError}");
            }
            else
            {
                spec.DataDiskBytes = size;
            }

            _logger.LogInformation("VM {VmId}: keeping data disk {Path}, {OldBytes} -> {Bytes} bytes",
                spec.Id, path, size, spec.DataDiskBytes);
            return path;
        }

        Directory.CreateDirectory(dir);
        if (OperatingSystem.IsLinux())
        {
            // Same access as a VM directory (see CreateVmAsync).
            await _executor.ExecuteAsync("chown", $"root:kvm \"{dir}\"", ct);
            File.SetUnixFileMode(dir,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                UnixFileMode.GroupRead | UnixFileMode.GroupExecute); // 0750
        }

        // Renamed once complete: a half-made file would be kept forever.
        var newPath = path + ".new";
        var result = await _executor.ExecuteAsync(
            "qemu-img", $"create -f qcow2 \"{newPath}\" {spec.DataDiskBytes}", ct);
        if (!result.Success)
            throw new InvalidOperationException($"Failed to create data disk: {result.StandardError}");
        File.Move(newPath, path);

        _logger.LogInformation("VM {VmId}: created data disk {Path}, {Bytes} bytes",
            spec.Id, path, spec.DataDiskBytes);
        return path;
    }

    /// <summary>
    /// Clean up VM directory
    /// </summary>
    private void CleanupVmDirectory(string vmId, bool orphaned)
    {
        var vmDirectory = Path.Combine(_options.VmStoragePath, vmId);
        if (Directory.Exists(vmDirectory))
        {
            try
            {
                Directory.Delete(vmDirectory, recursive: true);
                _logger.LogInformation(
                    orphaned 
                        ? "Cleaned up orphaned VM directory: {VmDir}" 
                        : "Deleted VM directory: {VmDir}", 
                    vmDirectory);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(
                    ex, 
                    orphaned 
                        ? "Failed to clean up orphaned VM directory {VmDir}" 
                        : "Failed to delete VM directory {VmDir}", 
                    vmDirectory);
            }
        }
    }

    public async Task<VmOperationResult> PauseVmAsync(string vmId, CancellationToken ct = default)
    {
        if (!_initialized) await InitializeAsync(ct);

        if (!_vms.TryGetValue(vmId, out var instance))
        {
            return VmOperationResult.Fail(vmId, "VM not found", "NOT_FOUND");
        }

        var result = await _executor.ExecuteAsync("virsh", $"suspend {vmId}", ct);

        if (result.Success)
        {
            instance.Status = VmStatus.Paused;
            await _repository.UpdateVmStateAsync(vmId, VmStatus.Paused);

            // Force-close stale TCP connections only — token is kept because
            // ResumeVmAsync does virsh resume and the shim reconnects with the
            // same baked-in token. Removing it here would break resume.
            await _gpuProxy.CleanupGpuProxySessionAsync(instance.Spec, removeToken: false, ct);

            return VmOperationResult.Ok(vmId, VmStatus.Paused);
        }

        return VmOperationResult.Fail(vmId, result.StandardError, "PAUSE_FAILED");
    }

    public async Task<VmOperationResult> ResumeVmAsync(string vmId, CancellationToken ct = default)
    {
        if (!_initialized) await InitializeAsync(ct);

        if (!_vms.TryGetValue(vmId, out var instance))
        {
            return VmOperationResult.Fail(vmId, "VM not found", "NOT_FOUND");
        }

        var result = await _executor.ExecuteAsync("virsh", $"resume {vmId}", ct);

        if (result.Success)
        {
            instance.Status = VmStatus.Running;
            await _repository.UpdateVmStateAsync(vmId, VmStatus.Running);
            return VmOperationResult.Ok(vmId, VmStatus.Running);
        }

        return VmOperationResult.Fail(vmId, result.StandardError, "RESUME_FAILED");
    }

    public Task<VmInstance?> GetVmAsync(string vmId, CancellationToken ct = default)
    {
        _vms.TryGetValue(vmId, out var vm);
        return Task.FromResult(vm);
    }

    public bool IsVmListComplete => _initialized;

    public IReadOnlyCollection<VmInstance> GetAllVms(VmRole? vmRole = null, Shared.Enums.VmStatus? vmState = null)
    {
        lock (_vms)
        {
            IEnumerable<VmInstance> result = _vms.Values.Where(vm => !vm.IsSetAside);

            if (vmRole != null)
                result = result.Where(vm => vm.Spec.Role == vmRole);
            if (vmState != null)
                result = result.Where(vm => vm.Status == vmState);

            return result.ToList();
        }
    }

    public IReadOnlyCollection<VmInstance> GetSetAsideVms()
    {
        lock (_vms) return _vms.Values.Where(vm => vm.IsSetAside).ToList();
    }

    public async Task SetAsideAsync(string vmId, bool aside, CancellationToken ct = default)
    {
        var vm = _vms[vmId];
        var labels = new Dictionary<string, string>(vm.Spec.Labels ?? []);
        if (aside) labels[VmInstance.SetAsideLabel] = "true";
        else labels.Remove(VmInstance.SetAsideLabel);
        vm.Spec.Labels = labels; // replaced, not changed: others may be reading it
        await _repository.SaveVmAsync(vm);
    }

    public IReadOnlyCollection<VmInstance> GetSystemVms(Shared.Enums.VmStatus? vmState = null)
    {
        lock (_vms)
        {
            IEnumerable<VmInstance> result = _vms.Values
                .Where(vm => vm.Spec.Category == VmCategory.System && !vm.IsSetAside);

            if (vmState != null)
                result = result.Where(vm => vm.Status == vmState);

            return result.ToList();
        }
    }

    public VmInstance? GetRunningSystemVm(VmRole? vmRole = null)
    {
        var systemVms = GetSystemVms(VmStatus.Running);
        return systemVms.Where(vm => vm.Spec.Role == vmRole).FirstOrDefault();
    }

    /// <summary>
    /// Start a copy round of a VM; dispose it when the round is over. Null if its disk is being
    /// read already, or if the VM isn't
    /// running (any more): it is marked as stopping before StopVmAsync looks for a round,
    /// so either that call sees the round, or the round doesn't start. A round of a VM that is
    /// shut down (<paramref name="stopped"/>) works the same way with StartVmAsync.
    /// </summary>
    public CopyRound? BeginCopyRound(string vmId, CancellationToken agentStopping, bool stopped = false)
    {
        lock (_copyRoundLock)
        {
            if (!_vms.TryGetValue(vmId, out var vm) || vm.Status != (stopped ? VmStatus.Stopped : VmStatus.Running) ||
                stopped && _starting.Contains(vmId)) return null;
            if (_copyRounds.TryGetValue(vmId, out var last) && !last.Over.IsCompleted) return null;
            return _copyRounds[vmId] = new CopyRound(agentStopping);
        }
    }

    /// <summary>
    /// The same, but waits for a round that is going on. Null only if the VM is neither
    /// running nor stopped.
    /// </summary>
    public async Task<CopyRound?> NextCopyRoundAsync(string vmId, bool stopped, CancellationToken ct)
    {
        while (true)
        {
            Task over;
            lock (_copyRoundLock)
            {
                if (BeginCopyRound(vmId, ct, stopped) is { } round) return round;
                if (!_copyRounds.TryGetValue(vmId, out var last) || last.Over.IsCompleted) return null;
                over = last.Over;
            }
            await over.WaitAsync(ct);
        }
    }

    /// <summary>Of the VM's network card, also when the VM is shut down.</summary>
    public async Task<string?> GetMacAddressAsync(string vmId, CancellationToken ct = default)
    {
        var domiflistResult = await _executor.ExecuteAsync("virsh", $"domiflist {vmId}", ct);
        if (!domiflistResult.Success) return null;

        var macMatch = Regex.Match(domiflistResult.StandardOutput, @"([0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2})",
            RegexOptions.IgnoreCase);
        return macMatch.Success ? macMatch.Value.ToLower() : null;
    }

    public IReadOnlyCollection<VmInstance> GetRunningVms()
    {
        lock (_vms)
        {
            return _vms.Values
                .Where(v => v.Status == VmStatus.Running && !v.IsSetAside)
                .ToList();
        }
    }

    public async Task<VmResourceUsage> GetVmUsageAsync(string vmId, CancellationToken ct = default)
    {
        var usage = new VmResourceUsage { MeasuredAt = DateTime.UtcNow };

        if (!_vms.TryGetValue(vmId, out var vm) || vm.Status != VmStatus.Running)
        {
            return usage;
        }

        var cpuResult = await _executor.ExecuteAsync("virsh", $"domstats {vmId} --cpu-total", ct);
        if (cpuResult.Success)
        {
            var match = Regex.Match(cpuResult.StandardOutput, @"cpu\.time=(\d+)");
            if (match.Success && long.TryParse(match.Groups[1].Value, out var cpuTimeNs))
            {
                var now = DateTime.UtcNow;
                var vCpuCount = vm.Spec.VirtualCpuCores;

                lock (_previousCpuSamples)
                {
                    if (_previousCpuSamples.TryGetValue(vmId, out var prev))
                    {
                        var wallElapsed = (now - prev.wallTime).TotalSeconds;
                        if (wallElapsed > 0.5) // Guard against division by near-zero
                        {
                            var cpuDeltaNs = cpuTimeNs - prev.cpuTimeNs;
                            // cpuDeltaNs / 1e9 = CPU-seconds consumed in wallElapsed seconds
                            // Divide by vCPU count to normalize to 0-100% per vCPU
                            var cpuPercent = (cpuDeltaNs / 1_000_000_000.0) / wallElapsed / Math.Max(1, vCpuCount) * 100.0;
                            usage.CpuPercent = Math.Clamp(cpuPercent, 0, 100);
                        }
                    }
                    // Store current sample for next delta calculation
                    _previousCpuSamples[vmId] = (cpuTimeNs, now);
                }
            }
        }

        var memResult = await _executor.ExecuteAsync("virsh", $"dommemstat {vmId}", ct);
        if (memResult.Success)
        {
            foreach (var line in memResult.StandardOutput.Split('\n'))
            {
                if (line.StartsWith("actual"))
                {
                    var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 2 && long.TryParse(parts[1], out var actualKb))
                    {
                        usage.MemoryUsedBytes = actualKb * 1024;
                    }
                }
            }
        }

        var blockResult = await _executor.ExecuteAsync("virsh", $"domblkstat {vmId} vda", ct);
        if (blockResult.Success)
        {
            foreach (var line in blockResult.StandardOutput.Split('\n'))
            {
                var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 2)
                {
                    if (parts[0].EndsWith("rd_bytes") && long.TryParse(parts[1], out var rd))
                        usage.DiskReadBytes = rd;
                    if (parts[0].EndsWith("wr_bytes") && long.TryParse(parts[1], out var wr))
                        usage.DiskWriteBytes = wr;
                }
            }
        }

        // Dynamically discover network interface using virsh domiflist
        var iflistResult = await _executor.ExecuteAsync("virsh", $"domiflist {vmId}", ct);
        if (iflistResult.Success)
        {
            // Parse output to find the interface name
            // Format: "vnet165     network   default   virtio   52:54:00:3f:cf:bf"
            var lines = iflistResult.StandardOutput.Split('\n');
            foreach (var line in lines)
            {
                var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 2 && parts[0].StartsWith("vnet"))
                {
                    var interfaceName = parts[0];

                    // Query network stats for the discovered interface
                    var netResult = await _executor.ExecuteAsync("virsh",
                        $"domifstat {vmId} {interfaceName}", ct);

                    if (netResult.Success)
                    {
                        var rxMatch = Regex.Match(netResult.StandardOutput, @"rx_bytes\s+(\d+)");
                        var txMatch = Regex.Match(netResult.StandardOutput, @"tx_bytes\s+(\d+)");

                        if (rxMatch.Success && txMatch.Success)
                        {
                            usage.NetworkRxBytes = long.Parse(rxMatch.Groups[1].Value);
                            usage.NetworkTxBytes = long.Parse(txMatch.Groups[1].Value);

                            _logger.LogDebug("VM {VmId}: Network stats from interface {Interface}: RX={RxBytes}, TX={TxBytes}",
                                vmId, interfaceName, usage.NetworkRxBytes, usage.NetworkTxBytes);
                            break; // Found it, stop searching
                        }
                    }
                }
            }
        }

        return usage;
    }

    private static bool SaysNoSuchVm(CommandResult virsh) =>
        !virsh.Success && virsh.StandardError.Contains("failed to get domain");

    public async Task<bool> VmExistsAsync(string vmId, CancellationToken ct = default)
    {
        var result = await _executor.ExecuteAsync("virsh", $"dominfo {vmId}", ct);
        return !SaysNoSuchVm(result);
    }

    /// <summary>
    /// Asynchronously retrieves the IPv4 address assigned to the specified virtual machine.
    /// </summary>
    /// <remarks>This method queries the DHCP leases of the default network and matches them to the MAC
    /// address of the specified virtual machine. Returns null if the IP address cannot be determined, such as when the
    /// VM is not running or not connected to the default network.</remarks>
    /// <param name="vmId">The unique identifier of the virtual machine for which to obtain the IP address. Cannot be null or empty.</param>
    /// <param name="ct">A cancellation token that can be used to cancel the operation.</param>
    /// <returns>A string containing the IPv4 address of the virtual machine if found; otherwise, null.</returns>
    public async Task<string?> GetVmIpAddressAsync(string vmId, CancellationToken ct = default)
    {
        var result = await _executor.ExecuteAsync("virsh", "net-dhcp-leases default", ct);
        if (!result.Success) return null;

        if (await GetMacAddressAsync(vmId, ct) is not { } vmMac) return null;

        foreach (var line in result.StandardOutput.Split('\n'))
        {
            if (line.ToLower().Contains(vmMac))
            {
                var ipMatch = Regex.Match(line, @"(\d+\.\d+\.\d+\.\d+)");
                if (ipMatch.Success)
                {
                    return ipMatch.Value;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Create cloud-init ISO using template-based configuration.
    /// Supports multiple VM types through specialized templates.
    /// </summary>
    /// <remarks>
    /// This method completely replaces inline cloud-init generation with a template-based approach.
    /// Templates are loaded from CloudInit/Templates/ directory and processed with runtime variables.
    /// 
    /// Template placeholders are replaced with actual values:
    /// - __VM_ID__: Unique VM identifier
    /// - __VM_NAME__: Human-readable VM name
    /// - __HOSTNAME__: System hostname
    /// - __WIREGUARD_PRIVATE_KEY__: Generated WireGuard private key (relay VMs)
    /// - __WIREGUARD_PUBLIC_KEY__: Generated WireGuard public key (relay VMs)
    /// - __SSH_AUTHORIZED_KEYS_BLOCK__: User's SSH public keys
    /// - __PASSWORD_CONFIG_BLOCK__: Password configuration block
    /// - __CA_PUBLIC_KEY__: SSH CA public key for certificate auth
    /// - And many more...
    /// </remarks>
    private async Task<string> CreateCloudInitIsoAsync(
        VmSpec spec,
        string vmDir,
        string? password = null,
        CancellationToken ct = default)
    {
        _logger.LogInformation(
            "VM {VmId}: Creating cloud-init ISO using template for VM type {vmRole}",
            spec.Id, spec.Role);

        try
        {
            // =====================================================
            // STEP 1: Build base template variables
            // =====================================================
            var variables = new Dictionary<string, string>
            {
                ["__VM_ID__"] = spec.Id,
                ["__VM_NAME__"] = spec.Name,
                ["__HOSTNAME__"] = spec.Name
            };

            // =====================================================
            // STEP 2: Build SSH Authorized Keys Block
            // =====================================================
            var hasSshKey = !string.IsNullOrEmpty(spec.SshPublicKey);
            string sshKeysBlock = "";

            if (hasSshKey && spec.Role != VmRole.Relay)
            {
                var sb = new StringBuilder();
                sb.AppendLine("ssh_authorized_keys:");

                foreach (var key in spec.SshPublicKey!.Split('\n', StringSplitOptions.RemoveEmptyEntries))
                {
                    var trimmedKey = key.Trim();
                    if (!string.IsNullOrEmpty(trimmedKey))
                    {
                        sb.AppendLine($"  - {trimmedKey}");
                    }
                }

                sshKeysBlock = sb.ToString().TrimEnd();
                _logger.LogInformation("VM {VmId}: Including SSH public keys", spec.Id);
            }
            else
            {
                sshKeysBlock = "# No SSH keys provided";
            }

            variables["__SSH_AUTHORIZED_KEYS_BLOCK__"] = sshKeysBlock;

            // =====================================================
            // STEP 3: Build Password Configuration Block
            // =====================================================
            var hasPassword = !string.IsNullOrEmpty(password);
            string passwordBlock = "";

            if (hasPassword && spec.Role != VmRole.Relay)
            {
                var sb = new StringBuilder();
                // Use chpasswd.users format (cloud-init 22.3+, Ubuntu 22.04 and 24.04).
                // The old chpasswd.list format was deprecated in cloud-init 23.x and
                // silently fails on Ubuntu 24.04 (cloud-init 24.x), leaving root with
                // no password and breaking console + SSH password login.
                sb.AppendLine("chpasswd:");
                sb.AppendLine("  users:");
                sb.AppendLine("    - name: root");
                sb.AppendLine($"      password: \"{password}\"");
                sb.AppendLine("      type: text");
                sb.AppendLine("  expire: false");

                passwordBlock = sb.ToString().TrimEnd();
                variables["__SSH_PASSWORD_AUTH__"] = "true";

                _logger.LogInformation("VM {VmId}: Using root password authentication", spec.Id);
            }
            else
            {
                passwordBlock = "# No password authentication";
                variables["__SSH_PASSWORD_AUTH__"] = "false";
            }

            variables["__PASSWORD_CONFIG_BLOCK__"] = passwordBlock;

            // Set __ADMIN_PASSWORD__ explicitly so the orchestrator-rendered cloud-init's
            // bootcmd gets the same password as __PASSWORD_CONFIG_BLOCK__. Defensive
            // override against any future code path that introduces an independent
            // password generator and would otherwise produce a mismatch between
            // __ADMIN_PASSWORD__ and the chpasswd.users value.
            variables["__ADMIN_PASSWORD__"] = hasPassword ? password! : "";

            // =====================================================
            // STEP 4: Build Password SSH Commands Block
            // =====================================================
            string passwordSshCommandsBlock = "";

            if (hasPassword && spec.Role != VmRole.Relay)
            {
                // Generate a single compound command with && to chain multiple operations
                var commands = new[]
                {
                    "sed -i 's/^#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config",
                    "sed -i 's/^PasswordAuthentication no/PasswordAuthentication yes/' /etc/ssh/sshd_config",
                    "sed -i 's/^#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config",
                    "sed -i 's/^#PasswordAuthentication no/PasswordAuthentication yes/' /etc/ssh/sshd_config",
                    "systemctl reload ssh 2>/dev/null || systemctl reload sshd 2>/dev/null || systemctl restart ssh 2>/dev/null || true"
                };

                // Join with && to make one compound command
                passwordSshCommandsBlock = string.Join(" && ", commands);

                _logger.LogInformation("VM {VmId}: Password authentication will be enabled via compound command", spec.Id);
            }
            else
            {
                // When no password, use a no-op command
                passwordSshCommandsBlock = "echo 'Password authentication not configured'";
            }

            variables["__PASSWORD_SSH_COMMANDS_BLOCK__"] = passwordSshCommandsBlock;

            // =====================================================
            // STEP 5: SSH Certificate Authority Public Key
            // =====================================================
            var caPublicKeyPath = "/etc/ssh/decloud_ca.pub";
            if (File.Exists(caPublicKeyPath))
            {
                var caPublicKey = await File.ReadAllTextAsync(caPublicKeyPath, ct);

                // Indent the CA key content for YAML (6 spaces for write_files content)
                var caKeyIndented = new StringBuilder();
                foreach (var line in caPublicKey.Split('\n', StringSplitOptions.RemoveEmptyEntries))
                {
                    caKeyIndented.AppendLine($"      {line.Trim()}");
                }

                variables["__CA_PUBLIC_KEY__"] = caKeyIndented.ToString().TrimEnd();
                _logger.LogInformation("VM {VmId}: Including SSH CA public key", spec.Id);
            }
            else
            {
                _logger.LogWarning(
                    "VM {VmId}: SSH CA public key not found at {Path} - certificate auth will not work!",
                    spec.Id, caPublicKeyPath);
                variables["__CA_PUBLIC_KEY__"] = "      # ERROR: CA public key not available";
            }

            // =====================================================
            // STEP 5.5–5.7: REMOVED in P4.1 (2026-05-06).
            //
            // Role-specific cloud-init substitution for Relay/DHT/BlockStore
            // is now performed by the orchestrator's CloudInitRenderer at
            // template-push time. By the time the rendered cloud-init reaches
            // SystemVmReconciler.ActCreateAsync (which sets spec.CloudInitUserData
            // and dispatches to this manager), every __VARNAME__ placeholder
            // has already been substituted — except __VM_ID__, which the
            // reconciler substitutes itself once the libvirt UUID is minted.
            //
            // The legacy STEP 5.5/5.6/5.7 blocks were dormant for the new
            // pipeline (Replace() on absent placeholders is a no-op) and not
            // applicable to tenant VMs (the if-guards filtered them out). They
            // are gone; the variables dictionary populated by STEP 1–5 above
            // is sufficient for the merged-userdata path used by tenant VMs
            // and is harmless for system VMs.
            // =====================================================

            // =====================================================
            // STEP 6: Apply orchestrator-rendered cloud-init
            // =====================================================
            // The orchestrator's CloudInitRenderer is the authoritative substitution
            // layer for both system and tenant VMs. spec.CloudInitUserData arrives
            // pre-rendered with every __VARNAME__ placeholder substituted except
            // __VM_ID__ (deferred to SystemVmReconciler.ActCreateAsync per
            // BLOCKSTORE-FIX §6).
            string cloudInitYaml;

            // Check if custom UserData is provided (from orchestrator template)
            if (!string.IsNullOrEmpty(spec.CloudInitUserData))
            {
                _logger.LogInformation(
                    "VM {VmId}: Using cloud-init UserData from orchestrator ({Bytes} bytes)",
                    spec.Id, spec.CloudInitUserData.Length);

                // The orchestrator's CloudInitRenderer is the authoritative
                // substitution layer. By the time the rendered cloud-init reaches
                // us, every __VARNAME__ placeholder has been substituted except
                // __VM_ID__, which SystemVmReconciler.ActCreateAsync substitutes
                // itself before dispatching here. Tenant VMs receive equally
                // complete cloud-init — see VmDeploymentPipeline.cs for the
                // contract.
                cloudInitYaml = spec.CloudInitUserData;

                // Re-assert base identity variables. STEP 1 already set them; this
                // guards against a future addition that mutates the dictionary
                // between STEP 1 and the defensive substitution pass below.
                variables["__VM_ID__"] = spec.Id;
                variables["__VM_NAME__"] = spec.Name;
                variables["__HOSTNAME__"] = spec.Name;

                // Defensive substitution pass. Catches any placeholder that
                // escaped the orchestrator-side renderer (e.g., a marketplace
                // template that uses an undeclared variable). The leak detector
                // below warns on any __VARNAME__ that still survives.
                foreach (var (placeholder, value) in variables)
                {
                    cloudInitYaml = cloudInitYaml.Replace(placeholder, value);
                }

                _logger.LogInformation(
                    "VM {VmId}: Merged custom UserData with base configuration",
                    spec.Id);

                // Detect __VARNAME__ placeholders
                // that survived all substitution layers. The orchestrator-side renderer
                // (CloudInitRenderer) is authoritative for new-pipeline templates and
                // validates clean output. The legacy node-side substitution can leak
                // __VARNAME__ placeholders undetected — this is the catch-all.
                //
                // ${VARNAME} detection was originally part of F2 but produced too many
                // false positives — almost every cloud-init has legitimate bash variable
                // references (${ATTEMPTS}, ${WG_PRIV}, ${HTTP:-timeout}, etc.) inside
                // runcmd blocks, and the regex cannot distinguish them from leaked
                // placeholders. The orchestrator's CloudInitRenderer is the only layer
                // that produces __VARNAME__ tokens; this detector is the last-line
                // safety net catching any token its render pipeline missed.
                //
                // Warn-not-throw: a leak is bad but not always fatal (some leaked
                // placeholders end up in cosmetic positions like log messages).
                // Throwing would block legitimate edge cases where a marketplace
                // template intentionally uses uppercase strings that look like
                // placeholders. The warning makes leaks visible without breaking deploys.
                {
                    var unreplacedDoubleUnderscore = System.Text.RegularExpressions.Regex.Matches(
                            cloudInitYaml, @"__[A-Z][A-Z0-9_]*__")
                        .Cast<System.Text.RegularExpressions.Match>()
                        .Select(m => m.Value)
                        .Distinct(StringComparer.Ordinal)
                        .OrderBy(p => p, StringComparer.Ordinal)
                        .ToList();

                    if (unreplacedDoubleUnderscore.Count > 0)
                    {
                        _logger.LogWarning(
                            "VM {VmId}: cloud-init has {Count} unreplaced __VARNAME__ placeholder(s): {Placeholders}. " +
                            "These will appear LITERALLY in the deployed cloud-init and may cause boot-time " +
                            "failures or malformed config files. The orchestrator's CloudInitRenderer is the " +
                            "authoritative substitution layer for system and tenant VMs alike — investigate " +
                            "which resolver should have handled the leaked placeholder.",
                            spec.Id,
                            unreplacedDoubleUnderscore.Count,
                            string.Join(", ", unreplacedDoubleUnderscore));
                    }
                }
            }
            else if (spec.DiskChunkMap is { Count: > 0 })
            {
                // Migration: the orchestrator sends no user-data by design. The overlay
                // already carries the fully-initialised guest (rendered cloud-init,
                // installed packages, user changes). STEP 7 below overwrites this with the
                // minimal migration cloud-config that only repairs machine-specific state
                // (MAC-bound netplan + guest agent). Start from a valid empty cloud-config
                // so STEP 6.5/6.6 stay well-formed; STEP 7 owns the migration value.
                cloudInitYaml = "#cloud-config\n";
                _logger.LogInformation(
                    "VM {VmId}: migration — deferring cloud-init to minimal migration config", spec.Id);
            }
            else
            {
                // unchanged — genuine misconfiguration for a non-migration CreateVm
                throw new InvalidOperationException(
                    $"VM {spec.Id} ({spec.Role}): spec.CloudInitUserData is null/empty. " +
                    "The orchestrator must pre-render and send userData for every CreateVm " +
                    "command. Investigate the originating CreateVm caller in the orchestrator.");
            }

            // =====================================================
            // STEP 6.5: Ensure qemu-guest-agent is installed (required for readiness monitoring)
            // =====================================================
            cloudInitYaml = EnsureQemuGuestAgent(cloudInitYaml);

            // =====================================================
            // STEP 6.6: Inject GPU proxy shim (for Proxied GPU mode)
            // =====================================================
            if (spec.GpuMode == GpuMode.Proxied)
            {
                // Extract GPU-specific env vars from the template's environment.
                // Convention: keys starting with GGML_, CUDA_, or DECLOUD_GPU_ are GPU app vars.
                Dictionary<string, string>? gpuEnvVars = null;
                if (spec.Labels != null &&
                    spec.Labels.TryGetValue("template:cloud-init-vars", out var varsJson))
                {
                    try
                    {
                        var allVars = JsonSerializer.Deserialize<Dictionary<string, string>>(varsJson);
                        if (allVars != null)
                        {
                            gpuEnvVars = allVars
                                .Where(kv => kv.Key.StartsWith("GGML_") ||
                                             kv.Key.StartsWith("CUDA_") ||
                                             kv.Key.StartsWith("DECLOUD_GPU_"))
                                .ToDictionary(kv => kv.Key, kv => kv.Value);
                        }
                    }
                    catch { /* ignore parse errors */ }
                }

                cloudInitYaml = EnsureGpuProxyShim(cloudInitYaml, spec.VsockCid, spec.GpuProxyToken, gpuEnvVars);
                _logger.LogInformation(
                    "VM {VmId}: Injected CUDA shim into cloud-init (vsock CID={Cid})",
                    spec.Id, spec.VsockCid?.ToString() ?? "none (TCP)");
            }

            // =====================================================
            // STEP 7: Write user-data and meta-data files
            // =====================================================
            var userDataPath = Path.Combine(vmDir, "user-data");
            var metaDataPath = Path.Combine(vmDir, "meta-data");

            // On migration, use a minimal cloud-config that only fixes machine-specific
            // state (network, guest agent). The full user-data would re-run write_files
            // and runcmd, overwriting user changes that are already preserved in the overlay.
            if (spec.DiskChunkMap is { Count: > 0 })
            {
                cloudInitYaml =
                    "#cloud-config\n" +
                    "package_update: false\n" +
                    "package_upgrade: false\n" +
                    "package_reboot_if_required: false\n" +
                    "packages: []\n" +
                    "runcmd: []\n" +
                    "write_files: []\n" +
                    // The password login stays as it is on the disk. Without this line, cloud-init
                    // takes the image's own setting, which is "no" on Alpine and Fedora.
                    "ssh_pwauth: null\n" +
                    "bootcmd:\n" +
                    // Remove MAC-bound netplan before networkd starts — overlay netplan
                    // contains the source node's MAC address which causes network-online.target
                    // to hang forever on the receiving node (different MAC).
                    "  - \"printf 'network:\\\\n  version: 2\\\\n  ethernets:\\\\n    enp1s0:\\\\n      dhcp4: true\\\\n' > /etc/netplan/50-cloud-init.yaml\"\n" +
                    (spec.Snapshot != null ? OwnMachineId(spec.Id) : "");

                _logger.LogInformation(
                    "VM {VmId}: migration — using minimal cloud-init to preserve overlay state",
                    spec.Id);
            }

            await File.WriteAllTextAsync(userDataPath, cloudInitYaml, ct);

            // On migration, generate a fresh instance-id so cloud-init re-runs
            // on the receiving node. The overlay contains the source node's
            // cloud-init marker — a new instance-id forces full re-initialization,
            // fixing machine-specific state (network, guest agent, hostname).
            var instanceId = spec.DiskChunkMap is { Count: > 0 }
                ? $"migration-{spec.Id}-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}"
                : spec.Id;
            var metaData = $"instance-id: {instanceId}\nlocal-hostname: {spec.Name}\n";
            // Runs bootcmd before the network starts, see OwnMachineId.
            if (spec.Snapshot != null) metaData += "dsmode: local\n";
            await File.WriteAllTextAsync(metaDataPath, metaData, ct);

            if (spec.DiskChunkMap is { Count: > 0 })
            {
                _logger.LogInformation(
                    "VM {VmId}: migration — using fresh cloud-init instance-id {InstanceId}",
                    spec.Id, instanceId);
            }
            else
            {
                _logger.LogDebug(
                "VM {VmId}: Cloud-init configuration:\n{UserData}",
                spec.Id, cloudInitYaml);
            }

            // =====================================================
            // STEP 8: Create cloud-init ISO
            // =====================================================
            var isoPath = Path.Combine(vmDir, "cloud-init.iso");

            // Try genisoimage first (most common)
            var result = await _executor.ExecuteAsync(
                "genisoimage",
                $"-output {isoPath} -volid cidata -joliet -rock {userDataPath} {metaDataPath}",
                ct);

            // Fallback to cloud-localds if genisoimage not available
            if (!result.Success)
            {
                _logger.LogDebug(
                    "VM {VmId}: genisoimage failed, trying cloud-localds: {Error}",
                    spec.Id, result.StandardError);

                result = await _executor.ExecuteAsync(
                    "cloud-localds",
                    $"{isoPath} {userDataPath} {metaDataPath}",
                    ct);
            }

            if (!result.Success)
            {
                _logger.LogError(
                    "VM {VmId}: Failed to create cloud-init ISO: {Error}",
                    spec.Id, result.StandardError);
                return string.Empty;
            }

            _logger.LogInformation(
                "✓ VM {VmId}: Created cloud-init ISO at {Path} (type: {vmRole}, password: {HasPassword}, ssh: {HasSshKey}, CA: {HasCA})",
                spec.Id,
                isoPath,
                spec.Role,
                hasPassword,
                hasSshKey,
                File.Exists(caPublicKeyPath));

            return isoPath;
        }
        catch (Exception ex)
        {
            _logger.LogError(
                ex,
                "VM {VmId}: Unexpected error creating cloud-init ISO",
                spec.Id);
            throw;
        }
    }

    /// <summary>
    /// A new VM made from a snapshot carries the machine id of the VM the snapshot was taken of.
    /// systemd-networkd asks for its address with that id, so on one node both would get the same
    /// address. The id has to change before the network starts. CloudInitCleaner empties it only
    /// on nodes with a kernel for libguestfs or with the nbd module.
    /// </summary>
    internal static string OwnMachineId(string vmId) =>
        $"  - \"[ ! -e /etc/machine-id ] || echo {Guid.Parse(vmId):N} > /etc/machine-id\"\n";

    /// <summary>
    /// Ensure qemu-guest-agent is installed and explicitly started in cloud-init.
    /// Required for VmReadinessMonitor to probe service readiness via virtio channel.
    /// Both packages: and runcmd: injection are needed because the systemd unit has
    /// ConditionPathExists=/dev/virtio-ports/org.qemu.guest_agent.0 — if the virtio
    /// device isn't ready at package install time, the service silently skips starting
    /// and systemd won't retry.
    /// </summary>
    private static string EnsureQemuGuestAgent(string cloudInitYaml)
    {
        const string pkg = "qemu-guest-agent";
        if (cloudInitYaml.Contains(pkg))
            return cloudInitYaml;

        var result = cloudInitYaml;

        // 1. Inject into packages: section for early installation
        var packagesIndex = result.IndexOf("\npackages:", StringComparison.Ordinal);
        if (packagesIndex >= 0)
        {
            var lineEnd = result.IndexOf('\n', packagesIndex + 1);
            if (lineEnd >= 0)
                result = result.Insert(lineEnd + 1, $"  - {pkg}\n");
        }
        else
        {
            // No packages: section — inject one before runcmd:
            var runcmdPos = result.IndexOf("\nruncmd:", StringComparison.Ordinal);
            if (runcmdPos >= 0)
                result = result.Insert(runcmdPos, $"\npackages:\n  - {pkg}\n");
            else
                result += $"\n\npackages:\n  - {pkg}\n";
        }

        // 2. Inject runcmd step to ensure the service is running after boot.
        //    packages: installs early, but the systemd ConditionPathExists may fail
        //    if the virtio device isn't ready yet. runcmd runs later when devices
        //    are guaranteed available.
        var runcmdIndex = result.IndexOf("\nruncmd:", StringComparison.Ordinal);
        if (runcmdIndex >= 0)
        {
            var runcmdLineEnd = result.IndexOf('\n', runcmdIndex + 1);
            if (runcmdLineEnd >= 0)
                result = result.Insert(runcmdLineEnd + 1,
                    "  - systemctl enable --now qemu-guest-agent || true\n");
        }

        return result;
    }


    /// <summary>
    /// The guest's stand-ins for NVIDIA's libraries, in the order that programs must find them:
    /// the shim wins cudaOccupancy* over the stubs (Bug 17b), which have what it lacks. The two
    /// for cuBLAS are here because a program that ships NVIDIA's own loads it from its folder
    /// otherwise, and that one crashes: it uses functions of the driver that can't be relayed.
    /// </summary>
    private const string GuestCudaLibraries =
        "/usr/local/lib/libdecloud_cuda_shim.so:/usr/local/lib/libcuda_pytorch_stubs.so:" +
        "/usr/local/lib/libcublas_stub.so:/usr/local/lib/libcublasLt_stub.so";

    /// <summary>Ollama ships a build for CUDA 12 and one for 13. The stand-ins are for 12.</summary>
    private const string OllamaCudaVersion = "OLLAMA_LLM_LIBRARY=cuda_v12";

    /// <summary>
    /// Inject GPU proxy CUDA shim into cloud-init for VMs with GpuMode.Proxied.
    ///
    /// Adds:
    ///   1. /etc/profile.d/gpu-proxy.sh — sets LD_PRELOAD and transport env vars for login shells
    ///   2. /etc/decloud/gpu-proxy.env  — same config for non-login processes (0644, read by shim constructors)
    ///   3. A drop-in that gives those variables to Ollama's service, when there is one
    ///   4. runcmd to mount 9p share from host and install the shim .so into /usr/local/lib/
    ///
    /// Transport selection:
    ///   - Bare metal (vsockCid set): shim tries vsock first, TCP fallback available
    ///   - WSL2 (vsockCid null):      shim skips vsock, connects directly via TCP
    ///
    /// The shim .so is delivered via 9p shared mount from the host rather than
    /// embedded in cloud-init (base64 bloats the ISO, complicates templates).
    /// GLIBC compatibility is verified before installation to prevent bricking
    /// the VM if host and guest libc versions diverge.
    /// </summary>
    internal static string EnsureGpuProxyShim(string cloudInitYaml, uint? vsockCid, string? gpuProxyToken, Dictionary<string, string>? gpuEnvVars = null)
    {
        // Guard: don't inject twice
        if (cloudInitYaml.Contains("gpu-proxy.sh"))
            return cloudInitYaml;

        var result = cloudInitYaml;

        // =====================================================
        // Build transport-aware environment variables
        // =====================================================
        // vsock config: only when CID is assigned (bare metal)
        // TCP config:   always when token is present (universal fallback)
        //
        // DECLOUD_GPU_PROXY_TRANSPORT tells the shim which path to try:
        //   "vsock"  → try vsock first, TCP fallback
        //   "tcp"    → skip vsock entirely, TCP only
        var hasVsock = vsockCid.HasValue;
        var hasTcp = !string.IsNullOrEmpty(gpuProxyToken);
        var transport = hasVsock ? "vsock" : "tcp";

        // profile.d — sourced by login shells (0644, NO secrets)
        // Token must NOT appear here — it's world-readable
        var profileVars = new System.Text.StringBuilder();
        profileVars.AppendLine("      # DeCloud GPU Proxy — CUDA shim configuration");
        profileVars.AppendLine($"      export DECLOUD_GPU_PROXY_TRANSPORT={transport}");
        profileVars.AppendLine("      export DECLOUD_GPU_PROXY_PORT=9999");
        if (hasVsock)
            profileVars.AppendLine("      export DECLOUD_GPU_PROXY_CID=2");
        if (hasTcp)
            profileVars.AppendLine("      export DECLOUD_GPU_PROXY_HOST=192.168.122.1");
        profileVars.AppendLine("      if [ -f /usr/local/lib/libdecloud_cuda_shim.so ]; then");
        profileVars.AppendLine($"        export LD_PRELOAD={GuestCudaLibraries}");
        profileVars.AppendLine($"        export {OllamaCudaVersion}");
        profileVars.AppendLine("      fi");
        // Source the token from the protected env file (only for the current user's session)
        if (hasTcp)
            profileVars.AppendLine("      [ -r /etc/decloud/gpu-proxy.env ] && . /etc/decloud/gpu-proxy.env 2>/dev/null");

        // env file — used by systemd services and non-login contexts (0600, root-only)
        // This is the ONLY place the token lives on disk
        var envFileVars = new System.Text.StringBuilder();
        envFileVars.AppendLine($"      DECLOUD_GPU_PROXY_TRANSPORT={transport}");
        envFileVars.AppendLine("      DECLOUD_GPU_PROXY_PORT=9999");
        if (hasVsock)
            envFileVars.AppendLine("      DECLOUD_GPU_PROXY_CID=2");
        if (hasTcp)
        {
            envFileVars.AppendLine("      DECLOUD_GPU_PROXY_HOST=192.168.122.1");
            envFileVars.AppendLine($"      DECLOUD_GPU_PROXY_TOKEN={gpuProxyToken}");
        }
        envFileVars.AppendLine($"      LD_PRELOAD={GuestCudaLibraries}");
        envFileVars.AppendLine($"      {OllamaCudaVersion}");

        // Application-specific env vars — read by shim constructor via config file.
        // Each template provides its own set (e.g., GGML_* for Ollama, CUDA_* for PyTorch).
        if (gpuEnvVars != null && gpuEnvVars.Count > 0)
        {
            envFileVars.AppendLine("      # --- Application GPU env vars (template-specific) ---");
            foreach (var kvp in gpuEnvVars)
            {
                envFileVars.AppendLine($"      {kvp.Key}={kvp.Value}");
            }
        }

        // =====================================================
        // 1. Inject write_files
        // =====================================================
        var writeFilesBlock = $@"
  # GPU proxy: environment variables for CUDA shim ({transport} transport)
  - path: /etc/profile.d/gpu-proxy.sh
    permissions: '0644'
    content: |
{profileVars}
  # GPU proxy: env file with transport config and auth token.
  # Must be world-readable (0644) so service users (e.g. ollama) can read it.
  # The shim constructor reads this file to recover env vars that get stripped
  # when frameworks like Ollama spawn runner subprocesses with filtered environments.
  - path: /etc/decloud/gpu-proxy.env
    permissions: '0644'
    content: |
{envFileVars}
  # GPU proxy: Ollama's service, which its installer may add at any time. Services don't read
  # /etc/profile.d, and without these variables Ollama runs on the processor and says nothing.
  # Only this service gets them: a fault in the libraries must not reach sshd.
  - path: /etc/systemd/system/ollama.service.d/gpu-proxy.conf
    permissions: '0644'
    content: |
      [Service]
      EnvironmentFile=-/etc/decloud/gpu-proxy.env
  # GPU proxy: device files that some programs look for before they try the card. No driver stands
  # behind them. /dev is empty at every start of the VM, so systemd makes them each time.
  - path: /etc/tmpfiles.d/decloud-gpu.conf
    permissions: '0644'
    content: |
      c /dev/nvidia0 0666 root root - 195:0
      c /dev/nvidiactl 0666 root root - 195:255
      c /dev/nvidia-uvm 0666 root root - 510:0
";

        var writeFilesIndex = result.IndexOf("\nwrite_files:", StringComparison.Ordinal);
        if (writeFilesIndex >= 0)
        {
            var lineEnd = result.IndexOf('\n', writeFilesIndex + 1);
            if (lineEnd >= 0)
                result = result.Insert(lineEnd + 1, writeFilesBlock);
        }
        else
        {
            // No write_files section — add one before runcmd
            var runcmdPos = result.IndexOf("\nruncmd:", StringComparison.Ordinal);
            if (runcmdPos >= 0)
                result = result.Insert(runcmdPos, $"\nwrite_files:{writeFilesBlock}");
            else
                result += $"\n\nwrite_files:{writeFilesBlock}";
        }

        // =====================================================
        // 2. Inject runcmd steps to install the shim
        // =====================================================
        // The host exposes the shim .so via a 9p shared mount
        // (tag: decloud-shim → /usr/local/lib/decloud-gpu-shim/ on host).
        // We mount it and copy the .so into the guest's /usr/local/lib/.
        var runcmdSteps = @"
  # GPU proxy: mount 9p share and install CUDA shim from host
  - mkdir -p /usr/local/lib /etc/decloud /run/decloud
  - |
    # Mount the 9p share that the host exposes with the CUDA shim .so.
    # The libvirt XML adds a <filesystem type='mount'> with tag 'decloud-shim'.
    mount -t 9p -o trans=virtio,version=9p2000.L decloud-shim /run/decloud 2>/dev/null || \
      mount -t virtiofs decloud-shim /run/decloud 2>/dev/null || true
  - |
    # Install CUDA shim ONLY if guest GLIBC is compatible.
    # The shim is compiled on the host (e.g., Ubuntu 24.04 / GLIBC 2.38) but the
    # guest may run an older distro (e.g., Ubuntu 22.04 / GLIBC 2.35).
    # NEVER use /etc/ld.so.preload — it injects into every process on the system
    # and bricks the VM if the shim fails to load (sshd, curl, systemctl all crash).
    if [ -f /run/decloud/libdecloud_cuda_shim.so ]; then
      if ldd /run/decloud/libdecloud_cuda_shim.so 2>&1 | grep -q 'not found'; then
        echo 'WARNING: GPU shim has unresolved dependencies (likely GLIBC mismatch) — skipping'
        echo 'GLIBC_COMPAT=false' > /etc/decloud/gpu-shim-status
      else
        cp /run/decloud/libdecloud_cuda_shim.so /usr/local/lib/
        chmod 755 /usr/local/lib/libdecloud_cuda_shim.so
        # Also install as libcudart.so.12 — Ollama runner dirs need this name
        # (same binary, soname is libcudart.so.12)
        if [ -f /run/decloud/libcudart.so.12 ]; then
          cp /run/decloud/libcudart.so.12 /usr/local/lib/
          chmod 755 /usr/local/lib/libcudart.so.12
        else
          cp /usr/local/lib/libdecloud_cuda_shim.so /usr/local/lib/libcudart.so.12
        fi
        # PyTorch compat stubs (no-ops for Ollama, required for PyTorch/vLLM/Forge)
        if [ -f /run/decloud/libcuda_pytorch_stubs.so ]; then
          cp /run/decloud/libcuda_pytorch_stubs.so /usr/local/lib/
          chmod 755 /usr/local/lib/libcuda_pytorch_stubs.so
        fi
        echo 'GLIBC_COMPAT=true' > /etc/decloud/gpu-shim-status
        echo 'GPU shim installed — use LD_PRELOAD or source /etc/profile.d/gpu-proxy.sh'
      fi
    else
      echo 'GPU shim not found in 9p share — GPU proxy not available'
      echo 'SHIM_AVAILABLE=false' > /etc/decloud/gpu-shim-status
    fi
  - |
    # Install CUDA Driver API and NVML shims for framework GPU discovery (Phase 2).
    # Ollama, llama.cpp, vLLM etc. use dlopen(""libcuda.so"") instead of LD_PRELOAD,
    # so they need actual .so files at known search paths.
    if [ -f /run/decloud/libcuda.so.1 ]; then
      if ldd /run/decloud/libcuda.so.1 2>&1 | grep -q 'not found'; then
        echo 'WARNING: libcuda shim has glibc mismatch — skipping'
      else
        cp /run/decloud/libcuda.so.1 /usr/local/lib/
        ln -sf /usr/local/lib/libcuda.so.1 /usr/local/lib/libcuda.so
        echo 'Driver API shim installed (libcuda.so.1)'
      fi
    fi
    if [ -f /run/decloud/libnvidia-ml.so.1 ]; then
      if ldd /run/decloud/libnvidia-ml.so.1 2>&1 | grep -q 'not found'; then
        echo 'WARNING: NVML shim has glibc mismatch — skipping'
      else
        cp /run/decloud/libnvidia-ml.so.1 /usr/local/lib/
        ln -sf /usr/local/lib/libnvidia-ml.so.1 /usr/local/lib/libnvidia-ml.so
        echo 'NVML shim installed (libnvidia-ml.so.1)'
      fi
    fi
    # Install cuBLAS stub (separate build with correct @@libcublas.so.12 version tags)
    # The cuda shim has @@libcudart.so.12 tags — using it as libcublas.so.12 causes
    # silent dlopen failure of libggml-cuda.so due to version tag mismatch.
    if [ -f /run/decloud/libcublas_stub.so ]; then
      cp /run/decloud/libcublas_stub.so /usr/local/lib/
      ln -sf /usr/local/lib/libcublas_stub.so /usr/local/lib/libcublas.so.12
      echo 'cuBLAS stub installed (libcublas_stub.so → libcublas.so.12)'
    fi
    # Install cuBLAS Lt stub (separate build with correct @@libcublasLt.so.12 version tags)
    # Required by PyTorch: libtorch_cuda.so performs versioned symbol lookup at dlopen time.
    # The terminal bundled-lib scan copies this to replace PyTorch's bundled libcublasLt.so.12.
    if [ -f /run/decloud/libcublasLt_stub.so ]; then
      cp /run/decloud/libcublasLt_stub.so /usr/local/lib/
      ln -sf /usr/local/lib/libcublasLt_stub.so /usr/local/lib/libcublasLt.so.12
      echo 'cuBLAS Lt stub installed (libcublasLt_stub.so → libcublasLt.so.12)'
    fi
    # Install cuDNN stub — satisfies DT_NEEDED: libcudnn.so.8 from libtorch_cuda.so
    # and libtorch_python.so. Without this PyTorch fails to import on a clean VM.
    if [ -f /run/decloud/libcudnn_stub.so ]; then
      cp /run/decloud/libcudnn_stub.so /usr/local/lib/libcudnn.so.8
      echo 'cuDNN stub installed (libcudnn.so.8)'
    fi
    ldconfig 2>/dev/null || true
  - systemd-tmpfiles --create /etc/tmpfiles.d/decloud-gpu.conf || true
  - |
    # Ollama 0.18+ uses its own runner library directories under /usr/local/lib/ollama/
    # (e.g. cuda_v12/, cuda_v13/) with RUNPATH set to that directory. The runner's
    # dynamic linker searches ONLY that directory first, bypassing system paths,
    # LD_LIBRARY_PATH, and ldconfig cache entirely. Without CUDA shims in the runner
    # directory, GPU detection silently fails and Ollama falls back to CPU-only.
    for runner_dir in /usr/local/lib/ollama/cuda_v*; do
      [ -d ""$runner_dir"" ] || continue
      for lib in libcuda.so.1 libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libnvidia-ml.so.1; do
        src=""/usr/local/lib/$lib""
        [ -f ""$src"" ] || continue
        # Back up original if not already backed up, then overwrite with shim
        if [ -f ""$runner_dir/$lib"" ] && [ ! -f ""$runner_dir/${lib}.orig"" ]; then
          cp ""$runner_dir/$lib"" ""$runner_dir/${lib}.orig""
        fi
        cp ""$src"" ""$runner_dir/$lib""
        echo ""DeCloud GPU proxy: installed $lib in $runner_dir""
      done
    done
";

        var runcmdIndex = result.IndexOf("\nruncmd:", StringComparison.Ordinal);
        if (runcmdIndex >= 0)
        {
            var runcmdLineEnd = result.IndexOf('\n', runcmdIndex + 1);
            if (runcmdLineEnd >= 0)
                result = result.Insert(runcmdLineEnd + 1, runcmdSteps);
        }

        // =====================================================
        // 3. Append terminal runcmd step — bundled CUDA lib scan
        // =====================================================
        // Problem: Python ML frameworks (PyTorch, vLLM, SD Forge, bitsandbytes)
        // ship their own libcublas.so.12 inside site-packages and load it via
        // dlopen(RTLD_LOCAL), which bypasses LD_PRELOAD entirely. Physical file
        // replacement is the only reliable fix.
        //
        // Solution: append this scan step LAST in runcmd so it runs after all
        // pip/conda installs complete, then replaces any bundled copies found.
        //
        // Template authors do not need to know about this — it is transparent
        // and handles any current or future framework that ships bundled CUDA libs.
        const string terminalStep =
            "\n  # GPU proxy: replace bundled cuBLAS copies with proxy stubs (terminal — runs after all installs)\n" +
            "  # Frameworks using dlopen(RTLD_LOCAL) bypass LD_PRELOAD; physical replacement is the only fix.\n" +
            "  # Covers PyTorch, vLLM, SD Forge, bitsandbytes — any pip package shipping libcublas.so.12.\n" +
            "  - |\n" +
            "    if [ -f /usr/local/lib/libcublas_stub.so ]; then\n" +
            "      find /opt /home /root -name \"libcublas.so.12\" 2>/dev/null | while read lib; do\n" +
            "        dir=$(dirname \"$lib\")\n" +
            "        [ -f \"${lib}.orig\" ] && continue\n" +
            "        cp \"$lib\" \"${lib}.orig\"\n" +
            "        cp /usr/local/lib/libcublas_stub.so \"$lib\"\n" +
            "        if [ -f \"$dir/libcublasLt.so.12\" ] && [ ! -f \"$dir/libcublasLt.so.12.orig\" ]; then\n" +
            "          cp \"$dir/libcublasLt.so.12\" \"$dir/libcublasLt.so.12.orig\"\n" +
            "          cp /usr/local/lib/libcublasLt_stub.so \"$dir/libcublasLt.so.12\" 2>/dev/null || \\\n" +
            "            cp /usr/local/lib/libcublas_stub.so \"$dir/libcublasLt.so.12\"\n" +
            "        fi\n" +
            "        # Replace bundled libcudnn*.so.8 files in same venv directory\n" +
            "        if [ -f /usr/local/lib/libcudnn.so.8 ]; then\n" +
            "          for cudnn_lib in \"$dir\"/libcudnn*.so.8; do\n" +
            "            [ -f \"$cudnn_lib\" ] || continue\n" +
            "            [ -f \"${cudnn_lib}.orig\" ] && continue\n" +
            "            cp \"$cudnn_lib\" \"${cudnn_lib}.orig\"\n" +
            "            cp /usr/local/lib/libcudnn.so.8 \"$cudnn_lib\"\n" +
            "          done\n" +
            "        fi\n" +
            "        echo \"DeCloud GPU proxy: replaced bundled cuBLAS in $dir\"\n" +
            "      done\n" +
            "    else\n" +
            "      echo \"DeCloud GPU proxy: cuBLAS stub not found at /usr/local/lib/libcublas_stub.so — skipping scan\"\n" +
            "    fi\n";

        // Insert the terminal step as the LAST item inside the runcmd: block,
        // before any post-runcmd top-level sections (e.g. final_message:, power_state:).
        // Naive tail-append breaks when templates have sections after runcmd —
        // appended text lands outside the runcmd list and cloud-init silently ignores it.
        // (PYTORCH_CLOUD_INIT ends with final_message: — this was the original bug.)
        var runcmdSectionIdx = result.IndexOf("\nruncmd:", StringComparison.Ordinal);
        if (runcmdSectionIdx >= 0)
        {
            var afterRuncmdKey = runcmdSectionIdx + "\nruncmd:".Length;
            int insertPos = -1;
            var searchStart = afterRuncmdKey;
            while (true)
            {
                var m = System.Text.RegularExpressions.Regex.Match(
                    result.Substring(searchStart),
                    @"(?<=\n)[a-z_]+:",
                    System.Text.RegularExpressions.RegexOptions.None,
                    TimeSpan.FromSeconds(1));
                if (!m.Success) break;

                var absPos = searchStart + m.Index;
                // Top-level keys are unindented — char after the \n must not be whitespace
                var lineStart = absPos;
                if (lineStart < result.Length && result[lineStart] != ' ' && result[lineStart] != '\t')
                {
                    insertPos = absPos;
                    break;
                }
                searchStart = absPos + 1;
            }

            if (insertPos >= 0)
                result = result.Insert(insertPos, terminalStep);
            else
                result += terminalStep;
        }
        else
        {
            result += terminalStep;
        }

        return result;
    }


    // =====================================================================
    // VFIO GPU PASSTHROUGH HELPERS
    // =====================================================================

    /// <summary>
    /// Parse a PCI address like "0000:01:00.0" into its domain/bus/slot/function components.
    /// Returns null if the address cannot be parsed.
    /// </summary>
    internal static (int Domain, int Bus, int Slot, int Function)? ParsePciAddress(string pciAddress)
    {
        if (string.IsNullOrWhiteSpace(pciAddress))
            return null;

        var addr = ResourceDiscoveryService.NormalizePciAddress(pciAddress);

        // Expected format: DDDD:BB:SS.F (e.g., 0000:01:00.0)
        var parts = addr.Split(new[] { ':', '.' });
        if (parts.Length != 4)
            return null;

        if (int.TryParse(parts[0], System.Globalization.NumberStyles.HexNumber, null, out var domain) &&
            int.TryParse(parts[1], System.Globalization.NumberStyles.HexNumber, null, out var bus) &&
            int.TryParse(parts[2], System.Globalization.NumberStyles.HexNumber, null, out var slot) &&
            int.TryParse(parts[3], System.Globalization.NumberStyles.HexNumber, null, out var func))
        {
            return (domain, bus, slot, func);
        }

        return null;
    }

    /// <summary>
    /// Bind a PCI device to the vfio-pci driver so it can be passed through to a VM.
    /// Steps:
    ///   1. Unbind from current driver (e.g. nvidia)
    ///   2. Set driver_override to vfio-pci
    ///   3. Trigger reprobe
    /// </summary>
    private async Task<bool> BindToVfioAsync(string pciAddress, string vmId, CancellationToken ct)
    {
        var addr = ResourceDiscoveryService.NormalizePciAddress(pciAddress);
        _logger.LogInformation("VM {VmId}: Binding GPU {PciAddr} to vfio-pci", vmId, addr);

        try
        {
            // Ensure vfio-pci module is loaded
            var modprobeResult = await _executor.ExecuteAsync("modprobe", "vfio-pci", ct);
            if (!modprobeResult.Success)
            {
                _logger.LogWarning("VM {VmId}: modprobe vfio-pci failed: {Error}. " +
                    "Continuing anyway (module may already be loaded).",
                    vmId, modprobeResult.StandardError);
            }

            var driverPath = $"/sys/bus/pci/devices/{addr}/driver";

            // Step 1: Unbind from current driver
            if (Directory.Exists(driverPath))
            {
                var unbindResult = await _executor.ExecuteAsync(
                    "bash", $"-c \"echo '{addr}' > /sys/bus/pci/devices/{addr}/driver/unbind\"", ct);

                if (!unbindResult.Success)
                {
                    _logger.LogError("VM {VmId}: Failed to unbind GPU {PciAddr} from current driver: {Error}",
                        vmId, addr, unbindResult.StandardError);
                    return false;
                }

                _logger.LogInformation("VM {VmId}: Unbound GPU {PciAddr} from existing driver", vmId, addr);
            }

            // Step 2: Set driver_override to vfio-pci
            var overrideResult = await _executor.ExecuteAsync(
                "bash", $"-c \"echo 'vfio-pci' > /sys/bus/pci/devices/{addr}/driver_override\"", ct);

            if (!overrideResult.Success)
            {
                _logger.LogError("VM {VmId}: Failed to set driver_override for GPU {PciAddr}: {Error}",
                    vmId, addr, overrideResult.StandardError);
                return false;
            }

            // Step 3: Trigger reprobe so vfio-pci picks up the device
            var probeResult = await _executor.ExecuteAsync(
                "bash", $"-c \"echo '{addr}' > /sys/bus/pci/drivers_probe\"", ct);

            if (!probeResult.Success)
            {
                _logger.LogError("VM {VmId}: Failed to reprobe GPU {PciAddr}: {Error}",
                    vmId, addr, probeResult.StandardError);
                return false;
            }

            // Verify the device is now bound to vfio-pci
            await Task.Delay(500, ct); // Give kernel time to bind
            var verifyResult = await _executor.ExecuteAsync(
                "bash", $"-c \"readlink /sys/bus/pci/devices/{addr}/driver\"", ct);

            if (verifyResult.Success && verifyResult.StandardOutput.Contains("vfio-pci"))
            {
                _logger.LogInformation("VM {VmId}: GPU {PciAddr} successfully bound to vfio-pci", vmId, addr);
                return true;
            }

            _logger.LogWarning("VM {VmId}: GPU {PciAddr} driver binding could not be verified (driver: {Driver})",
                vmId, addr, verifyResult.StandardOutput.Trim());
            return true; // Proceed anyway — libvirt may still handle it
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "VM {VmId}: Exception during VFIO bind for GPU {PciAddr}", vmId, addr);
            return false;
        }
    }

    /// <summary>
    /// Unbind a PCI device from vfio-pci and clear driver_override so the
    /// original host driver (e.g. nvidia) can reclaim it.
    /// Called during VM deletion to return the GPU to the host.
    /// </summary>
    private async Task UnbindFromVfioAsync(string pciAddress, string vmId, CancellationToken ct)
    {
        var addr = ResourceDiscoveryService.NormalizePciAddress(pciAddress);
        _logger.LogInformation("VM {VmId}: Returning GPU {PciAddr} to host (unbinding from vfio-pci)", vmId, addr);

        try
        {
            // Step 1: Unbind from vfio-pci
            var unbindPath = $"/sys/bus/pci/devices/{addr}/driver";
            if (Directory.Exists(unbindPath))
            {
                await _executor.ExecuteAsync(
                    "bash", $"-c \"echo '{addr}' > /sys/bus/pci/devices/{addr}/driver/unbind\"", ct);
            }

            // Step 2: Clear driver_override so original driver can bind
            await _executor.ExecuteAsync(
                "bash", $"-c \"echo '' > /sys/bus/pci/devices/{addr}/driver_override\"", ct);

            // Step 3: Reprobe to let original driver reclaim
            await _executor.ExecuteAsync(
                "bash", $"-c \"echo '{addr}' > /sys/bus/pci/drivers_probe\"", ct);

            _logger.LogInformation("VM {VmId}: GPU {PciAddr} returned to host", vmId, addr);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "VM {VmId}: Failed to return GPU {PciAddr} to host. " +
                "Manual intervention may be needed (echo '' > /sys/bus/pci/devices/{PciAddr}/driver_override)",
                vmId, addr, addr);
        }
    }

    /// <summary>
    /// Generate libvirt XML for PCI hostdev passthrough of a GPU.
    /// </summary>
    private static string GenerateGpuPassthroughXml(string pciAddress)
    {
        var parsed = ParsePciAddress(pciAddress);
        if (parsed == null)
            return string.Empty;

        var (domain, bus, slot, function) = parsed.Value;

        return $@"
                <hostdev mode='subsystem' type='pci' managed='yes'>
                  <source>
                    <address domain='0x{domain:X4}' bus='0x{bus:X2}' slot='0x{slot:X2}' function='0x{function:X1}'/>
                  </source>
                </hostdev>";
    }

    private static XElement IoTune(DiskLimit limit) => new("iotune",
        new XElement("total_bytes_sec", limit.BytesPerSecond),
        new XElement("total_iops_sec", limit.OperationsPerSecond));

    /// <summary>A VM's weight when VMs compete for the CPU: its part of the node's points.</summary>
    private static int CpuShares(int points, double nodePoints)
    {
        // Without the node's points: shouldn't happen, but defensive programming
        var shares = nodePoints > 0 ? (int)(points / nodePoints * 10000) : points * 100;
        return Math.Clamp(shares, 100, 10000); // from 1% to the cgroups v2 maximum
    }

    private string GenerateLibvirtXml(VmSpec spec, string diskPath, string? dataDiskPath, string? cloudInitIso, int vncPort)
    {
        // ========================================
        // CPU SHARES CALCULATION
        // ========================================
        // Each compute point = 1000 shares (libvirt default unit)
        // This ensures VMs get CPU time proportional to their tier pricing

        // Formula: PointsPerVCpu = baselineOvercommit × (baselineOvercommit / tierOvercommit)

        // Defensive: Ensure node is fully initialized before creating VMs.
        // Both halves matter. Checking only SchedulingConfig was the 2026-08-04 MSI
        // defect: SchedulingConfig self-heals via the heartbeat, PerformanceEvaluation
        // does not, so the guarded field recovered, the unguarded one stayed null, and
        // the dereference below became a NullReferenceException once a minute for 45
        // minutes. IsFullyInitialized is the invariant INodeStateService already
        // declares for exactly this ("Required before VM creation can proceed").
        if (!_nodeState.IsFullyInitialized)
        {
            throw new InvalidOperationException(
                "Cannot create VM: Node has not received both scheduling configuration " +
                $"(v{_nodeState.SchedulingConfig?.Version ?? 0}) and performance evaluation " +
                $"({(_nodeState.PerformanceEvaluation != null ? "received" : "pending")}) " +
                "from the orchestrator.");
        }

        // ! is safe: IsFullyInitialized above establishes both are non-null.
        // The compiler can no longer infer it from a direct == null check.
        // SchedulingConfig is no longer read here — the node consumes the
        // orchestrator's ComputePointCost rather than deriving it from the tier
        // table — but the guard above still covers both halves deliberately:
        // nodeTotalPoints below comes from PerformanceEvaluation, and narrowing the
        // guard would reopen the 2026-08-04 failure.
        var nodeTotalPoints = _nodeState.PerformanceEvaluation!.TotalComputePoints;

        // spec.ComputePointCost is assigned by the orchestrator in
        // VmService.TryScheduleVmAsync ("CRITICAL: Store point cost in VM spec before
        // scheduling"), admission runs against it, and it arrives on the CreateVm
        // payload. The node reads it; it does not recompute it.
        //
        // It used to recompute it here, which (a) discarded the value admission was
        // based on — every completed VM in the local database carried the node's
        // number, never the orchestrator's — and (b) silently overrode the deliberate
        // system-VM exception in TryScheduleVmAsync, which preserves declared costs
        // (Relay: 1/2/4/13) instead of deriving them from the tier table.
        if (spec.ComputePointCost <= 0)
        {
            _logger.LogWarning(
                "VM {VmId}: ComputePointCost is {Cost} — the orchestrator assigns this " +
                "during scheduling and it should arrive on the CreateVm payload. CPU " +
                "shares will fall back to the minimum. Tier={Tier}, vCPUs={VCpus}",
                spec.Id, spec.ComputePointCost, spec.QualityTier, spec.VirtualCpuCores);
        }

        var cpuShares = CpuShares(spec.ComputePointCost, nodeTotalPoints);

        // ========================================
        // TIER-SPECIFIC CPU CONFIGURATION
        // ========================================
        var cpuTune = "";

        switch (spec.QualityTier)
        {
            case QualityTier.Guaranteed: // Guaranteed - Dedicated cores with high shares
                    // For Guaranteed tier, we use high CPU shares
                    // TODO: Implement CPU pinning when core allocation tracking is added
                cpuTune = $@"
                <cputune>
                  <shares>{cpuShares}</shares>
                </cputune>";
                break;

            case QualityTier.Standard: // Standard - Balanced shares
                cpuTune = $@"
                <cputune>
                  <shares>{cpuShares}</shares>
                </cputune>";
                break;

            case QualityTier.Balanced: // Balanced - Medium shares
                cpuTune = $@"
                <cputune>
                  <shares>{cpuShares}</shares>
                </cputune>";
                break;

            case QualityTier.Burstable: // Burstable - Low shares + Hard quota cap
                    // Burstable tier: Low shares (1000 per vCPU) + Hard CPU quota
                    // Quota limits burst capacity even when node is idle

                // Calculate quota: Allow ComputePointCost as % of total CPU time
                // Example: 4 points on 16-point node = 25% quota
                // With 4 vCPUs, that's 6.25% per vCPU

                // Quota is in microseconds per period (100ms = 100,000 microseconds)
                // quota = (ComputePointCost / TotalPoints) × period × 1000
                // For safety, cap at points × 12,500 microseconds (12.5% per point)
                // var quotaMicroseconds = spec.VCpus * 50000; // 12.5ms per point per 100ms
                // var periodMicroseconds = 100000; // 100ms period (stsandard)

                cpuTune = $@"
                <cputune>
                  <shares>{cpuShares}</shares>
                  <!-- Quota applied after 120s via monitoring service -->
                </cputune>";
                break;

            default:
                // Fallback to shares only
                cpuTune = $@"
                <cputune>
                  <shares>{cpuShares}</shares>
                </cputune>";
                break;
        }

        // ========================================
        // DATA DISK (roles that keep data across VMs)
        // ========================================
        // After vda: code that looks for "the disk of the VM" takes the first one.
        // The guest finds it as /dev/disk/by-id/virtio-decloud-data.
        var dataDisk = dataDiskPath is null ? "" : $@"
            <disk type='file' device='disk'>
              <driver name='qemu' type='qcow2'/>
              <source file='{dataDiskPath}'/>
              <target dev='vdb' bus='virtio'/>
              <serial>decloud-data</serial>
            </disk>";

        // ========================================
        // CLOUD-INIT ISO (if provided)
        // ========================================
        var cloudInitDisk = string.IsNullOrEmpty(cloudInitIso) ? "" : $@"
            <disk type='file' device='cdrom'>
              <driver name='qemu' type='raw'/>
              <source file='{cloudInitIso}'/>
              <target dev='sda' bus='sata'/>
              <readonly/>
            </disk>";

        // ========================================
        // ADDRESS FILTER — customer VMs only
        // ========================================
        // All VMs of a node share one bridge. A customer VM that takes the address of the
        // host or of a system VM could catch what is meant for it, such as the key of the
        // block store. The filter lets a VM use only its own MAC address and the IP address
        // it got from the host by DHCP, and keeps it away from every other VM.
        // System VMs are ours, and the relay forwards packets with other addresses.
        var addressFilterXml = spec.Category == VmCategory.System
            ? ""
            : $@"
                  <filterref filter='{CustomerVmFilter.Name}'>
                    <parameter name='CTRL_IP_LEARNING' value='dhcp'/>
                    <parameter name='DHCPSERVER' value='{BridgeHostAddress}'/>
                  </filterref>";

        // ========================================
        // GPU PASSTHROUGH (VFIO)
        // ========================================
        var gpuPassthroughXml = string.Empty;
        var hasGpuPassthrough = !string.IsNullOrEmpty(spec.GpuPciAddress);

        if (hasGpuPassthrough)
        {
            gpuPassthroughXml = GenerateGpuPassthroughXml(spec.GpuPciAddress!);
            if (string.IsNullOrEmpty(gpuPassthroughXml))
            {
                _logger.LogWarning(
                    "VM {VmId}: GPU PCI address '{PciAddr}' could not be parsed, skipping GPU passthrough",
                    spec.Id, spec.GpuPciAddress);
                hasGpuPassthrough = false;
            }
        }

        // IOMMU must be enabled in the <features> block for VFIO passthrough
        var iommuFeature = hasGpuPassthrough
            ? @"
                <ioapic driver='qemu'/>"
            : "";

        // ========================================
        // VSOCK (GPU proxy communication channel)
        // ========================================
        var vsockXml = spec.VsockCid.HasValue
            ? $@"
                <vsock model='virtio'>
                  <cid auto='no' value='{spec.VsockCid.Value}'/>
                </vsock>"
            : "";

        // ========================================
        // 9P SHARED FS — GPU proxy shim delivery
        // ========================================
        // Delivers the CUDA shim .so from host dir to guest via virtio-9p.
        // 9p is built into QEMU — no external daemon, works on all distros.
        var sharedFsXml = spec.GpuMode == GpuMode.Proxied
            ? $@"
                <filesystem type='mount' accessmode='passthrough'>
                  <driver type='path' wrpolicy='immediate'/>
                  <source dir='/usr/local/lib/decloud-gpu-shim'/>
                  <target dir='decloud-shim'/>
                </filesystem>"
            : "";

        // ========================================
        // CONSOLE / SERIAL LOG FILE
        // ========================================
        // Mirror the serial console pty to a host-side file so cloud-init,
        // kernel boot, runcmd output, and panics survive cases where the
        // qemu-guest-agent never starts (cloud-init parse error, apt failure,
        // network never up, kernel panic). The file lives next to disk.qcow2
        // in the per-VM directory (already chown root:kvm 0750 by
        // CreateVmAsync). Declared in domain XML so libvirt's virt-aa-helper
        // emits the AppArmor RW rule automatically — no GrantScratchAppArmorAsync
        // call needed. append='on' preserves the log across stop/start and
        // virsh destroy + start (force restart) cycles. CleanupVmDirectory's
        // recursive delete removes it with the rest of the VM directory.
        var consoleLogPath = Path.Combine(_options.VmStoragePath, spec.Id, "console.log");

        // ========================================
        // WATCHDOG — system VMs only
        // ========================================
        // i6300esb is the most widely-supported emulated watchdog; its driver
        // ships in the Debian 12 cloud kernel. action='reset' hard-resets the
        // guest if the in-guest watchdog daemon (systemd RuntimeWatchdogSec)
        // stops petting /dev/watchdog — which happens when the kernel or
        // systemd wedges (e.g. a virtio stall). Recovers a frozen guest in
        // ~30s without host-side reconciler involvement.
        //
        // Tenant VMs are excluded: auto-reset is the tenant's policy to set,
        // not the platform's. System VMs are platform-owned, so the platform
        // chooses their failure behaviour.
        var watchdogXml = spec.Category == VmCategory.System
            ? @"
                <watchdog model='i6300esb' action='reset'/>"
            : "";

        // ========================================
        // FREE MEMORY GOES BACK TO THE HOST (customer VMs)
        // ========================================
        // Without this the host keeps every page a VM has ever touched, also when the VM
        // no longer uses it. The VM may take its full memory again at any time, so the
        // memory given back is NOT room for more VMs.
        // Not with a whole graphics card: the card needs the VM's memory to stay in place.
        var balloonXml = spec.Category == VmCategory.System || hasGpuPassthrough
            ? ""
            : @"
                <memballoon model='virtio' freePageReporting='on'/>";

        // ========================================
        // COMPLETE LIBVIRT XML
        // ========================================
        var kvmAvailable = File.Exists("/dev/kvm");
        var domainType = kvmAvailable ? "kvm" : "qemu";
        var cpuMode = kvmAvailable ? "host-passthrough" : "host-model";
        _logger.LogInformation(
            "VM {VmId}: KVM={KvmAvailable}, domain type='{DomainType}', cpu mode='{CpuMode}'",
            spec.Id, kvmAvailable, domainType, cpuMode);

        return $@"
            <domain type='{domainType}'>
              <name>{spec.Id}</name>
              <uuid>{spec.Id}</uuid>
              <memory unit='bytes'>{spec.MemoryBytes}</memory>
              <vcpu placement='static'>{spec.VirtualCpuCores}</vcpu>
              {cpuTune}
              <os>
                <type arch='x86_64' machine='q35'>hvm</type>
                <boot dev='hd'/>
              </os>
              <features>
                <acpi/>
                <apic/>{iommuFeature}
              </features>
              <cpu mode='{cpuMode}' check='none'{(hasGpuPassthrough ? " migratable='off'" : "")}/>
              <clock offset='utc'>
                <timer name='rtc' tickpolicy='catchup'/>
                <timer name='pit' tickpolicy='delay'/>
                <timer name='hpet' present='no'/>
              </clock>
              <on_poweroff>destroy</on_poweroff>
              <on_reboot>restart</on_reboot>
              <on_crash>destroy</on_crash>
              <devices>
                <emulator>/usr/bin/qemu-system-x86_64</emulator>
                <disk type='file' device='disk'>
                  <driver name='qemu' type='qcow2'/>
                  <source file='{diskPath}'/>
                  <target dev='vda' bus='virtio'/>{(_diskLimits.For(spec.Category, spec.ComputePointCost) is { } diskLimit ? IoTune(diskLimit) : "")}
                </disk>{dataDisk}{cloudInitDisk}
                <interface type='network'>
                  <source network='default'/>
                  <model type='virtio'/>{addressFilterXml}
                </interface>
                <serial type='pty'>
                  <log file='{consoleLogPath}' append='on'/>
                  <target port='0'/>
                </serial>
                <console type='pty'>
                  <target type='serial' port='0'/>
                </console>
                <graphics type='vnc' port='{vncPort}' autoport='no' listen='127.0.0.1'>
                  <listen type='address' address='127.0.0.1'/>
                </graphics>
                <video>
                  <model type='qxl' ram='65536' vram='65536' vgamem='16384' heads='1'/>
                </video>
                <rng model='virtio'>
                  <backend model='random'>/dev/urandom</backend>
                </rng>{balloonXml}{watchdogXml}{gpuPassthroughXml}{vsockXml}{sharedFsXml}
                <channel type='unix'>
                  <source mode='bind' path='/var/lib/libvirt/qemu/channel/target/{spec.Id}.org.qemu.guest_agent.0'/>
                  <target type='virtio' name='org.qemu.guest_agent.0'/>
                </channel>
              </devices>
            </domain>";
    }

    /// <summary>
    /// Apply CPU quota cap to a running VM (for Burstable tier after boot)
    /// </summary>
    public async Task<bool> ApplyQuotaCapAsync(
        VmInstance vm,
        int quotaMicroseconds,
        int periodMicroseconds = 100000,
        CancellationToken ct = default)
    {
        var vmId = vm.VmId;
        if (vm.Spec.Role == VmRole.Relay)
        {
            _logger.LogInformation("VM {VmId} is Relay type - skipping quota application", vmId);
            return false;
        }
        try
        {
            _logger.LogInformation(
                "Applying quota cap to VM {VmId}: {Quota}µs per {Period}µs ({Percent}%)",
                vmId, quotaMicroseconds, periodMicroseconds,
                (quotaMicroseconds * 100.0 / periodMicroseconds));

            // Use virsh schedinfo to dynamically update CPU quota
            var result = await _executor.ExecuteAsync(
                "virsh",
                $"schedinfo {vmId} --set vcpu_quota={quotaMicroseconds} --set vcpu_period={periodMicroseconds}",
                ct);

            if (!result.Success)
            {
                _logger.LogError(
                    "Failed to apply quota to VM {VmId}: {Error}",
                    vmId, result.StandardError);
                return false;
            }

            _logger.LogInformation("Successfully applied quota cap to VM {VmId}", vmId);

            // Mark quota as applied in VM metadata
            if (_vms.TryGetValue(vmId, out var instance))
            {
                instance.Spec.VcpuQuotaMicroseconds = quotaMicroseconds;
                instance.Spec.VcpuPeriodMicroseconds = periodMicroseconds;
                instance.Spec.VcpuQuotaAppliedAt = DateTime.UtcNow;
                await _repository.SaveVmAsync(instance);
            }

            return true;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Exception applying quota to VM {VmId}", vmId);
            return false;
        }
    }

    /// <summary>
    /// Notify the local BlockStore VM to delete all blocks owned by this VM.
    /// Best-effort — failure is logged but does not block VM deletion.
    /// </summary>
    private async Task NotifyBlockstoreOwnerDeleteAsync(string vmId, CancellationToken ct)
    {
        try
        {
            var blockstoreVm = _vms.Values
                .FirstOrDefault(v => v.Spec.Role == VmRole.BlockStore &&
                                     v.Status == VmStatus.Running);
            if (blockstoreVm == null || string.IsNullOrEmpty(blockstoreVm.Spec.IpAddress))
            {
                _logger.LogDebug("VM {VmId}: no local BlockStore VM running — skipping owner block cleanup", vmId);
                return;
            }

            var url = $"http://{blockstoreVm.Spec.IpAddress}:5090/owners/{vmId}";
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
            using var request = new HttpRequestMessage(HttpMethod.Delete, url);
            request.Headers.Authorization = await _obligationState.GetBlockStoreKeyAsync(ct);
            var response = await http.SendAsync(request, ct);

            if (response.IsSuccessStatusCode)
                _logger.LogInformation("VM {VmId}: blockstore owner blocks deleted", vmId);
            else
                _logger.LogWarning("VM {VmId}: blockstore owner delete returned {Status}", vmId, response.StatusCode);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VM {VmId}: blockstore owner block cleanup failed (non-fatal)", vmId);
        }
    }
}