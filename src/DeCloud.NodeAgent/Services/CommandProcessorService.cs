using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;
using System.Collections.Concurrent;
using System.Text.Json;

namespace DeCloud.NodeAgent.Services;

public class CommandProcessorOptions
{
    public TimeSpan PollInterval { get; set; } = TimeSpan.FromSeconds(5);
}

public class CommandProcessorService : BackgroundService
{
    private readonly IOrchestratorClient _orchestratorClient;
    private readonly CommandQueue _pushedCommands;
    private readonly IVmManager _vmManager;
    private readonly GpuProxyService _gpuProxy;
    private readonly IVmDeploymentPipeline _pipeline;
    private readonly IResourceDiscoveryService _resourceDiscovery;
    private readonly INatRuleManager _natRuleManager;
    private readonly INodeMetadataService _nodeMetadata;
    private readonly INodeStateService _nodeState;
    private readonly IPortPoolManager _portPoolManager;
    private readonly IPortForwardingManager _portForwardingManager;
    private readonly PortMappingRepository _portMappingRepository;
    private readonly VmRepository _repository;
    private readonly ICsamScanner _csamScanner;
    private readonly ILogger<CommandProcessorService> _logger;
    private readonly CommandProcessorOptions _options;
    private readonly LibvirtVmManagerOptions _libvirtOptions;

    /// <summary>
    /// Tracks GPU PCI addresses currently assigned to VMs via passthrough.
    /// Key = PCI address (e.g. "0000:01:00.0"), Value = VM ID.
    /// Instance field (not static) so it is correctly scoped to this service's
    /// lifetime. Hydrated from VmRepository on startup to survive agent restarts.
    /// </summary>
    private readonly ConcurrentDictionary<string, string> _assignedGpus = new();

    /// <summary>
    /// VMs that are being created, with the last command that waits for the creation, and
    /// what each will need. Creating one can take hours on a slow line, so commands for other
    /// VMs don't wait for it, and a deletion ends it.
    /// </summary>
    private readonly ConcurrentDictionary<string, Task> _creations = new();
    private readonly ConcurrentDictionary<string, (VmSpec Spec, CancellationTokenSource Stop)> _beingCreated = new();

    // Default base image URLs (fallback)
    private static readonly Dictionary<string, string> ImageUrls = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ubuntu-24.04"] = "https://cloud-images.ubuntu.com/noble/current/noble-server-cloudimg-amd64.img",
        ["ubuntu-22.04"] = "https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-amd64.img",
        ["ubuntu-20.04"] = "https://cloud-images.ubuntu.com/focal/current/focal-server-cloudimg-amd64.img",
        ["debian-12"] = "https://cloud.debian.org/images/cloud/bookworm/latest/debian-12-generic-amd64.qcow2",
        ["debian-11"] = "https://cloud.debian.org/images/cloud/bullseye/latest/debian-11-generic-amd64.qcow2",
        ["fedora-40"] = "https://download.fedoraproject.org/pub/fedora/linux/releases/40/Cloud/x86_64/images/Fedora-Cloud-Base-Generic.x86_64-40-1.14.qcow2",
        ["alpine-3.19"] = "https://dl-cdn.alpinelinux.org/alpine/v3.19/releases/cloud/nocloud_alpine-3.19.1-x86_64-bios-cloudinit-r0.qcow2"
    };

    public CommandProcessorService(
        IOrchestratorClient orchestratorClient,
        CommandQueue pushedCommands,
        IVmManager vmManager,
        GpuProxyService gpuProxy,
        IVmDeploymentPipeline pipeline,
        IResourceDiscoveryService resourceDiscovery,
        INatRuleManager natRuleManager,
        INodeMetadataService nodeMetadata,
        INodeStateService nodeState,
        IPortPoolManager portPoolManager,
        IPortForwardingManager portForwardingManager,
        PortMappingRepository portMappingRepository,
        VmRepository repository,
        ICsamScanner csamScanner,
        IOptions<CommandProcessorOptions> options,
        IOptions<LibvirtVmManagerOptions> libvirtOptions,
        ILogger<CommandProcessorService> logger)
    {
        _orchestratorClient = orchestratorClient;
        _pushedCommands = pushedCommands;
        _vmManager = vmManager;
        _gpuProxy = gpuProxy;
        _pipeline = pipeline;
        _resourceDiscovery = resourceDiscovery;
        _natRuleManager = natRuleManager;
        _nodeMetadata = nodeMetadata;
        _nodeState = nodeState;
        _portPoolManager = portPoolManager;
        _portForwardingManager = portForwardingManager;
        _portMappingRepository = portMappingRepository;
        _repository = repository;
        _csamScanner = csamScanner;
        _logger = logger;
        _options = options.Value;
        _libvirtOptions = libvirtOptions.Value;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation(
            "Command processor starting (hybrid push-pull mode) with poll interval {Interval}s",
            _options.PollInterval.TotalSeconds);

        // Wait for node registration
        await Task.Delay(TimeSpan.FromSeconds(15), stoppingToken);

        // Track processed commands for deduplication
        var processedCommands = new HashSet<string>();
        const int maxProcessedCache = 1000;

        // Exponential backoff for polling when idle
        var currentPollInterval = _options.PollInterval;
        var maxPollInterval = TimeSpan.FromSeconds(30);
        var consecutiveEmptyPolls = 0;

        // Restore passthrough GPU assignments before processing any commands.
        // Must run before the poll loop so the guard is in place on the first command.
        HydrateAssignedGpus();

        while (!stoppingToken.IsCancellationRequested)
        {
            try
            {
                // ============================================================
                // PRIORITY 1: Process pushed commands (instant delivery)
                // ============================================================
                var pushedCount = 0;
                while (_pushedCommands.TryDequeue(out var pushedCommand))
                {
                    pushedCount++;
                    await ProcessCommandAsync(pushedCommand, processedCommands, stoppingToken);
                }

                if (pushedCount > 0)
                {
                    _logger.LogInformation(
                        "✓ Processed {Count} pushed command(s)",
                        pushedCount);

                    // Reset backoff when commands are processed
                    currentPollInterval = _options.PollInterval;
                    consecutiveEmptyPolls = 0;
                }

                // ============================================================
                // PRIORITY 2: Poll for queued commands (fallback)
                // ============================================================
                var pulledCommands = await _orchestratorClient.FetchPendingCommandsAsync(
                    stoppingToken);

                foreach (var command in pulledCommands)
                {
                    await ProcessCommandAsync(command, processedCommands, stoppingToken);
                }

                if (pulledCommands.Count > 0)
                {
                    _logger.LogInformation(
                        "✓ Retrieved {Count} command(s) via pull",
                        pulledCommands.Count);

                    // Reset backoff when commands found
                    currentPollInterval = _options.PollInterval;
                    consecutiveEmptyPolls = 0;
                }
                else
                {
                    // No commands found - increase backoff
                    consecutiveEmptyPolls++;
                    if (consecutiveEmptyPolls > 3)
                    {
                        // Exponential backoff up to max
                        currentPollInterval = TimeSpan.FromSeconds(
                            Math.Min(
                                currentPollInterval.TotalSeconds * 1.5,
                                maxPollInterval.TotalSeconds
                            )
                        );
                    }
                }

                // ============================================================
                // Cleanup processed commands cache
                // ============================================================
                if (processedCommands.Count > maxProcessedCache)
                {
                    processedCommands.Clear();
                    _logger.LogDebug("Cleared processed commands cache");
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error in command processing cycle");
            }

            // Until the next poll (with backoff), or until a command arrives
            await _pushedCommands.WaitAsync(currentPollInterval, stoppingToken);
        }

        _logger.LogInformation("Command processor stopping");
    }

    /// <summary>
    /// Process command with deduplication
    /// </summary>
    internal async Task ProcessCommandAsync(
        PendingCommand command,
        HashSet<string> processedCommands,
        CancellationToken ct)
    {
        // Deduplication: command might arrive via both push and pull
        if (processedCommands.Contains(command.CommandId))
        {
            _logger.LogWarning(
                "⚠️  Command {CommandId} already processed (duplicate delivery, likely push+pull race)",
                command.CommandId);
            return;
        }

        processedCommands.Add(command.CommandId);

        _logger.LogInformation(
            "⚙️  Processing command {CommandId}: {Type}",
            command.CommandId, command.Type);

        var vmId = VmIdOf(command);
        if (command.Type == NodeCommandType.CreateVm && vmId != null && !_creations.ContainsKey(vmId))
        {
            // Other commands wait until it is clear that the VM fits here, and beside which others.
            var accepted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            KeepInOrder(vmId, RunAndAnswerAsync(command, async () =>
            {
                try { return (await HandleCreateVmAsync(command.Payload, accepted, ct), null); }
                finally
                {
                    _beingCreated.TryRemove(vmId, out _);
                    accepted.TrySetResult();
                }
            }, ct));
            await accepted.Task;
            return;
        }
        if (vmId != null && _creations.TryGetValue(vmId, out var creation))
        {
            if (command.Type == NodeCommandType.DeleteVm && _beingCreated.TryRemove(vmId, out var unwanted))
                unwanted.Stop.Cancel();
            KeepInOrder(vmId, creation.ContinueWith(
                _ => RunCommandAsync(command, ct), CancellationToken.None,
                TaskContinuationOptions.None, TaskScheduler.Default).Unwrap());
            return;
        }

        await RunCommandAsync(command, ct);
    }

    private void KeepInOrder(string vmId, Task last)
    {
        _creations[vmId] = last;
        last.ContinueWith(_ => _creations.TryRemove(new(vmId, last)), TaskScheduler.Default);
    }

    private static string? VmIdOf(PendingCommand command)
    {
        try
        {
            using var payload = JsonDocument.Parse(command.Payload);
            return GetStringProperty(payload.RootElement, "vmId", "VmId");
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException)
        {
            return null; // the command itself says what is wrong with it
        }
    }

    private async Task RunCommandAsync(PendingCommand command, CancellationToken ct)
    {
        if (command.Type == NodeCommandType.RestartVm)
        {
            // The answer waits until the VM has booted again. Other commands don't wait for
            // that, but they do wait until the VM has been asked: a stop must not overtake it.
            var asked = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _ = RunAndAnswerAsync(command, () => HandleRestartVmAsync(command.Payload, asked, ct), ct)
                .ContinueWith(_ => asked.TrySetResult(), CancellationToken.None);
            await asked.Task;
            return;
        }

        await RunAndAnswerAsync(command, () => ExecuteCommandAsync(command, ct), ct);
    }

    private async Task RunAndAnswerAsync(
        PendingCommand command, Func<Task<(bool success, string? data)>> run, CancellationToken ct)
    {
        try
        {
            var (success, data) = await run();

            if (command.RequiresAck)
            {
                await _orchestratorClient.AcknowledgeCommandAsync(
                    command.CommandId, success, null, data, ct);
            }

            _logger.LogInformation(
                "✓ Command {CommandId} completed: {Success}",
                command.CommandId, success);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            _logger.LogInformation("Command {CommandId} not answered: the agent is stopping", command.CommandId);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "✗ Command {CommandId} failed", command.CommandId);

            if (command.RequiresAck)
            {
                await _orchestratorClient.AcknowledgeCommandAsync(
                    command.CommandId, false, ex.Message, null, ct);
            }
        }
    }

    private async Task<(bool success, string? data)> ExecuteCommandAsync(PendingCommand command, CancellationToken ct)
    {
        switch (command.Type)
        {
            case NodeCommandType.CreateVm:
                return (await HandleCreateVmAsync(command.Payload, new TaskCompletionSource(), ct), null);

            case NodeCommandType.StartVm:
                return (await HandleStartVmAsync(command.Payload, ct), null);

            case NodeCommandType.StopVm:
                return (await HandleStopVmAsync(command.Payload, ct), null);

            case NodeCommandType.DeleteVm:
                return (await HandleDeleteVmAsync(command.Payload, ct), null);

            case NodeCommandType.Benchmark:
                return (await HandleBenchmarkAsync(ct), null);

            case NodeCommandType.AllocatePort:
                return await HandleAllocatePortAsync(command.Payload, ct);

            case NodeCommandType.RemovePort:
                return (await HandleRemovePortAsync(command.Payload, ct), null);

            case NodeCommandType.ReseedVm:
                return (await HandleReseedVmAsync(command.Payload, ct), null);

            case NodeCommandType.ScanVm:
                return await HandleScanVmAsync(command.Payload, ct);

            default:
                _logger.LogWarning("Unknown command type: {Type}", command.Type);
                return (false, null);
        }
    }

    private Task<bool> HandleReseedVmAsync(string payload, CancellationToken ct)
    {
        try
        {
            var root = JsonDocument.Parse(payload).RootElement;
            var vmId = GetStringProperty(root, "vmId", "VmId");
            if (string.IsNullOrEmpty(vmId))
            {
                _logger.LogWarning("ReseedVm: missing vmId in payload");
                return Task.FromResult(false);
            }

            var statePath = Path.Combine(_libvirtOptions.VmStoragePath, vmId, "lazysync.json");
            if (File.Exists(statePath))
            {
                File.Delete(statePath);
                _logger.LogInformation(
                    "ReseedVm: deleted lazysync.json for VM {VmId} — daemon reseeds on next cycle", vmId);
            }
            else
            {
                _logger.LogInformation(
                    "ReseedVm: no lazysync.json for VM {VmId} — already clean", vmId);
            }

            return Task.FromResult(true);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "ReseedVm: failed for payload {Payload}", payload);
            return Task.FromResult(false);
        }
    }

    /// <param name="accepted">Set once the VM has its place here and only its creation is left.</param>
    private async Task<bool> HandleCreateVmAsync(string payload, TaskCompletionSource accepted, CancellationToken ct)
    {
        // ========================================
        // INITIALIZATION CHECK
        // ========================================
        // Refuse VM creation commands until node has received SchedulingConfig and PerformanceEvaluation
        // from orchestrator. This prevents crashes when targeted deployment sends commands before first registration/heartbeat.
        if (!_nodeState.IsFullyInitialized)
        {
            _logger.LogWarning(
                "❌ Refusing CreateVM command: Node not fully initialized. " +
                "Waiting for SchedulingConfig (v{ConfigVersion}) and PerformanceEvaluation ({PerfStatus}) from orchestrator. " +
                "This command will be retried.",
                _nodeState.SchedulingConfig?.Version ?? 0,
                _nodeState.PerformanceEvaluation != null ? "received" : "pending");
            return false; // Command will be retried by orchestrator
        }

        // Deserialize the typed wire contract. Enum encoding and casing are owned
        // by CreateVmPayload + JsonOptions.Wire (case-insensitive), so the prior
        // dual-key GetStringProperty(root, "x", "X") reads are no longer needed.
        CreateVmPayload req;
        try
        {
            req = JsonSerializer.Deserialize<CreateVmPayload>(payload, JsonOptions.Wire)
                ?? throw new JsonException("CreateVm payload deserialised to null");
        }
        catch (JsonException ex)
        {
            _logger.LogError(ex,
                "CreateVm: malformed payload — rejecting as a terminal failure. " +
                "Re-issuing an identical unparseable payload cannot succeed.");
            // Throw so ProcessCommandAsync's catch acks Success=false WITH this
            // message. The TERMINAL: marker tells the orchestrator not to loop the
            // migration scan on it. Previously returned true, which falsely
            // reported success and corrupted VM placement state.
            throw new InvalidOperationException(
                $"TERMINAL:MALFORMED_PAYLOAD: {ex.Message}");
        }

        // The orchestrator is the single source of truth for base image
        // identity on fresh deploys (BASE_IMAGE_DESIGN.md §7). An empty URL
        // means the orchestrator forgot to set it — a bug to surface, not a
        // condition to paper over with a node-side default.
        //
        // Phase I exception: on the migration path (req.ChunkMap non-empty),
        // BaseImageUrl is provenance only — the target reconstructs the disk
        // directly from the manifest CIDs and never fetches the base image.
        // Empty URL on migration is legitimate (e.g. the orchestrator's
        // image registry rotated the URL between source deploy and target
        // migration); the migration must succeed regardless because the
        // manifest CIDs are the contract. See PHASE_I_FULL_DISK_REPLICATION.md
        // §3.3 / §5.
        var isMigration = req.ChunkMap is { Count: > 0 } || req.Snapshot != null;
        if (string.IsNullOrEmpty(req.BaseImageUrl) && !isMigration)
        {
            throw new InvalidOperationException(
                "TERMINAL: CreateVm payload missing BaseImageUrl on a fresh deploy. " +
                "The orchestrator must provide a resolved URL for fresh deploys — " +
                "empty URL is a bug. (Migration payloads MAY omit BaseImageUrl; " +
                "this guard fires only when ChunkMap is also empty.)");
        }
        var baseImageUrl = req.BaseImageUrl;

        var vmSpec = new VmSpec
        {
            Id = req.VmId,
            Name = req.Name,
            OwnerId = req.OwnerId ?? "unknown",
            Category = req.Category,
            Role = req.Role,
            VirtualCpuCores = req.VirtualCpuCores,
            QualityTier = req.QualityTier,
            ComputePointCost = req.ComputePointCost,
            MemoryBytes = req.MemoryBytes,
            DiskBytes = req.DiskBytes,
            BaseImageUrl = baseImageUrl,
            BaseImageHash = req.BaseImageHash ?? string.Empty,
            SshPublicKey = req.SshPublicKey,
            CloudInitUserData = req.CloudInitUserData,
            GpuPciAddress = req.GpuPciAddress,
            GpuMode = req.GpuMode,
            GpuVramBytes = req.GpuVramBytes,
            DeploymentMode = req.DeploymentMode,
            ContainerImage = req.ContainerImage,
            EnvironmentVariables = req.EnvironmentVariables,
            Labels = req.Labels,
            ReplicationFactor = req.ReplicationFactor,
            TargetNodeId = req.TargetNodeId,
            DiskRootCid = req.ManifestRootCid,
            DiskChunkMap = req.ChunkMap,
            Snapshot = req.Snapshot
        };

        // Local aliases so the duplicate-check, GPU-assignment and logging blocks
        // below read naturally without threading req.* through every line.
        var vmId = req.VmId;
        var name = req.Name;
        var deploymentMode = vmSpec.DeploymentMode;
        var password = req.Password;

        // Defense-in-depth: reject duplicate system VMs (DHT/Relay/BlockStore) with the same name.
        // The orchestrator's reconciliation loop can race and issue two CreateVm commands
        // for the same role before the first one is acknowledged.
        if (vmSpec.Category is VmCategory.System)
        {
            var existingVms = _vmManager.GetAllVms();
            var duplicate = existingVms.FirstOrDefault(v =>
                v.Name == name && v.VmId != vmId &&
                v.Status is not (VmStatus.Deleted or VmStatus.Error));
            if (_beingCreated.Values.FirstOrDefault(c => c.Spec.Name == name && c.Spec.Id != vmId).Spec is { } sameName)
            {
                _logger.LogWarning(
                    "Rejecting duplicate {VmRole} VM {VmId} — {ExistingVmId} with the same name is being created",
                    vmSpec.Role, vmId, sameName.Id);
                return true;
            }
            if (duplicate != null)
            {
                _logger.LogWarning(
                    "Rejecting duplicate {VmRole} VM {VmId} — a VM with the same name already exists: {ExistingVmId} (state: {State})",
                    vmSpec.Role, vmId, duplicate.VmId, duplicate.Status);
                return true; // Return true to ACK and prevent retry
            }
        }

        // ========================================
        // ROOM CHECK
        // ========================================
        // Customer VMs only: system VMs are this node's duty, however full it is.
        if (vmSpec.Category is not VmCategory.System)
        {
            var memory = await _resourceDiscovery.GetMemoryInfoAsync(ct);
            var refusal = VmRoomCheck.Refuse(
                // The host doesn't miss yet what the VMs being created will take.
                freeMemory: memory.AvailableBytes - _beingCreated.Values.Sum(c => c.Spec.MemoryBytes),
                freeDisk: _resourceDiscovery.GetFreeDiskBytes(_libvirtOptions.VmStoragePath)
                    - _beingCreated.Values.Sum(c => c.Spec.DiskBytes),
                vmMemory: vmSpec.MemoryBytes,
                vmDisk: vmSpec.DiskBytes,
                memoryMargin: (_nodeState.SchedulingConfig?.MinFreeMemoryMb ?? 256) * 1024 * 1024);
            if (refusal != null)
            {
                _logger.LogWarning("Refusing VM {VmId}: {Reason}", vmId, refusal);
                throw new InvalidOperationException($"{VmRoomCheck.ErrorCode}: {refusal}");
            }
        }

        // ========================================
        // GPU MODE VALIDATION
        // ========================================
        // GpuMode is a scheduling parameter set by the orchestrator:
        //   Passthrough (1) → dedicated GPU via VFIO, scheduled on IOMMU-enabled nodes
        //   Proxied (2)     → shared GPU via proxy daemon, scheduled on GPU nodes
        //   None (0)        → no GPU
        //
        // Fallback: if GpuPciAddress is set but GpuMode is None, infer Passthrough.
        //
        // Multi-GPU pool: track which GPUs are already assigned to prevent
        // double-assignment when concurrent VM requests arrive.
        if (vmSpec.GpuMode == GpuMode.None && !string.IsNullOrEmpty(vmSpec.GpuPciAddress))
        {
            // GpuPciAddress set without explicit GpuMode — infer Passthrough
            vmSpec.GpuMode = GpuMode.Passthrough;
            _logger.LogInformation(
                "VM {VmId}: GpuPciAddress set, inferring GpuMode=Passthrough", vmId);
        }

        // For Passthrough mode, assign a GPU from the pool if no specific PCI address given
        if (vmSpec.GpuMode == GpuMode.Passthrough)
        {
            if (!string.IsNullOrEmpty(vmSpec.GpuPciAddress))
            {
                // Verify the requested GPU isn't already assigned
                if (_assignedGpus.ContainsKey(vmSpec.GpuPciAddress))
                {
                    _logger.LogWarning(
                        "VM {VmId}: Requested GPU {PciAddr} is already assigned to VM {AssignedVm}",
                        vmId, vmSpec.GpuPciAddress, _assignedGpus[vmSpec.GpuPciAddress]);
                    vmSpec.GpuPciAddress = null;
                    vmSpec.GpuMode = GpuMode.None;
                }
                else
                {
                    _assignedGpus.TryAdd(vmSpec.GpuPciAddress, vmId!);
                }
            }
            else
            {
                // No specific PCI address — pick the first available passthrough GPU
                var inventory = await _resourceDiscovery.GetInventoryCachedAsync(ct);
                var passthroughGpu = inventory?.Gpus.FirstOrDefault(g =>
                    g.IsAvailableForPassthrough &&
                    !_assignedGpus.ContainsKey(g.PciAddress));
                if (passthroughGpu != null)
                {
                    vmSpec.GpuPciAddress = passthroughGpu.PciAddress;
                    _assignedGpus.TryAdd(passthroughGpu.PciAddress, vmId!);
                    _logger.LogInformation(
                        "VM {VmId}: Assigned passthrough GPU {Model} ({PciAddr})",
                        vmId, passthroughGpu.Model, passthroughGpu.PciAddress);
                }
                else
                {
                    _logger.LogWarning(
                        "VM {VmId}: GpuMode=Passthrough but no available GPU found on this node", vmId);
                    vmSpec.GpuMode = GpuMode.None;
                }
            }
        }

        _logger.LogInformation(
            "Creating {VmRole} type {Mode} {VmId}: {VCpus} vCPUs, {MemoryMB}MB RAM, " +
            "{DiskGB}GB disk, image: {ImageUrl}, quality tier: {QualityTier}, GPU: {GpuMode}",
            vmSpec.Role.ToString(), deploymentMode, vmId, vmSpec.VirtualCpuCores,
            vmSpec.MemoryBytes / 1024 / 1024, vmSpec.DiskBytes / 1024 / 1024 / 1024,
            deploymentMode == DeploymentMode.Container ? vmSpec.ContainerImage : baseImageUrl,
            (int)vmSpec.QualityTier, vmSpec.GpuMode);

        if (deploymentMode == DeploymentMode.Container)
        {
            _logger.LogInformation(
                "VM {VmId}: Container mode - image: {Image}, GPU shared via NVIDIA runtime",
                vmId, vmSpec.ContainerImage);
        }
        else if (!string.IsNullOrEmpty(vmSpec.CloudInitUserData))
        {
            _logger.LogInformation(
                "VM {VmId}: Using cloud-init UserData ({Bytes} bytes)",
                vmId, vmSpec.CloudInitUserData.Length);
        }

        var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        _beingCreated[vmId] = (vmSpec, stop);
        accepted.TrySetResult();

        // Dispatch via unified pipeline (P2.5). Pipeline owns prefetch +
        // binary verification + manager routing. We still need a reference
        // to the chosen manager for the post-create services lookup below.
        var result = await _pipeline.DeployAsync(vmSpec, req.Artifacts, password, stop.Token);

        // Parse service definitions from orchestrator payload.
        // Manager lookup mirrors the pipeline's internal routing; we cannot
        // use the pipeline's manager directly because it's an implementation
        // detail. Resolving from DeploymentMode here is consistent and
        // doesn't add new code paths — the alternative (pipeline returns
        // the manager) leaks abstraction.
        if (result.Success)
        {
            IVmManager manager = _vmManager;

            var vm = (manager.GetAllVms()).FirstOrDefault(v => v.VmId == vmId);
            if (vm != null)
            {
                vm.Services = ToServiceStatuses(req.Services);
                await _repository.SaveVmAsync(vm);
                _logger.LogInformation("VM {VmId}: {Count} service readiness checks registered",
                    vmId, vm.Services.Count);
            }
        }

        if (result.Success)
        {
            _logger.LogInformation(
                "{VmRole} VM {VmId} created and started successfully on {Architecture} host",
                vmSpec.Role.ToString(), vmId,
                (await _resourceDiscovery.GetInventoryCachedAsync(ct))?.Cpu?.Architecture ?? "unknown");

            // Notify orchestrator of successful creation
            //await _orchestratorClient.NotifyVmStatusAsync(vmId, VmState.Running, ct);
            return true;
        }
        else
        {
            _logger.LogError(
                "{VmRole} VM {VmId} creation failed: {Error}",
                vmSpec.Role.ToString(), vmId, result.ErrorMessage);

            // Throw so that the ack carries the reason (as StartVm does below).
            throw new InvalidOperationException(
                $"{result.ErrorCode ?? "CREATE_FAILED"}: {result.ErrorMessage ?? "create failed"}");
        }
    }

    /// <summary>
    /// Map the typed wire service definitions onto the node's runtime
    /// <see cref="VmServiceModel"/> list consumed by VmReadinessMonitor.
    /// Falls back to a default System-only (cloud-init) service when none provided.
    /// CheckType travels as a string on the wire (matching SystemVmServiceDeclaration);
    /// an unknown or empty value falls back to CloudInitDone.
    /// </summary>
    internal static List<VmServiceModel> ToServiceStatuses(IReadOnlyList<VmServiceDefinition> definitions)
    {
        var services = new List<VmServiceModel>(definitions.Count);

        foreach (var d in definitions)
        {
            if (!Enum.TryParse<CheckType>(d.CheckType, ignoreCase: true, out var checkType))
                checkType = CheckType.CloudInitDone;

            services.Add(new VmServiceModel
            {
                Name = string.IsNullOrEmpty(d.Name) ? "Unknown" : d.Name,
                Port = d.Port,
                Protocol = d.Protocol,
                CheckType = checkType,
                HttpPath = d.HttpPath,
                ExecCommand = d.ExecCommand,
                LivenessCheck = d.LivenessCheck,
                Status = ServiceStatus.Pending,
                TimeoutSeconds = d.TimeoutSeconds
            });
        }

        if (services.Count == 0)
        {
            services.Add(new VmServiceModel
            {
                Name = "System",
                CheckType = CheckType.CloudInitDone,
                Status = ServiceStatus.Pending,
                TimeoutSeconds = 300
            });
        }

        return services;
    }

    private async Task<VmOperationResult> StartWithSizeAsync(IVmManager manager, string vmId, VmSize size, CancellationToken ct)
    {
        var vm = await manager.GetVmAsync(vmId, ct);
        if (vm == null) return VmOperationResult.Fail(vmId, "VM not found", "NOT_FOUND");

        // The VM is off, so the host's free memory doesn't count what it had.
        var memory = await _resourceDiscovery.GetMemoryInfoAsync(ct);
        var refusal = VmRoomCheck.Refuse(
            freeMemory: memory.AvailableBytes - _beingCreated.Values.Sum(c => c.Spec.MemoryBytes),
            freeDisk: _resourceDiscovery.GetFreeDiskBytes(_libvirtOptions.VmStoragePath)
                - _beingCreated.Values.Sum(c => c.Spec.DiskBytes),
            vmMemory: size.MemoryBytes,
            vmDisk: Math.Max(0, size.DiskBytes - vm.Spec.DiskBytes),
            memoryMargin: (_nodeState.SchedulingConfig?.MinFreeMemoryMb ?? 256) * 1024 * 1024);
        // Not VmRoomCheck.ErrorCode: that one means that the node has no such VM.
        return refusal == null
            ? await manager.StartVmAsync(vmId, size, ct)
            : VmOperationResult.Fail(vmId, refusal, "NO_ROOM_FOR_SIZE");
    }

    private async Task<bool> HandleStartVmAsync(string payload, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(payload);
        var vmId = GetStringProperty(doc.RootElement, "VmId", "vmId");
        if (string.IsNullOrEmpty(vmId)) return false;

        var manager = await ResolveManagerForVmAsync(vmId, ct);
        // Authoritative start: the orchestrator refuses StartVm while held, so this command
        // means the hold is lifted. Clear it first so the manager gate lets the start through.
        await manager.SetComplianceHoldAsync(vmId, false, ct);
        _logger.LogInformation("Starting VM {VmId}", vmId);
        var result = doc.RootElement.TryGetProperty("Size", out var sizeJson) && sizeJson.ValueKind == JsonValueKind.Object
            ? await StartWithSizeAsync(manager, vmId, sizeJson.Deserialize<VmSize>(JsonOptions.Wire)!, ct)
            : GetStringProperty(doc.RootElement, "SnapshotId", "snapshotId") is { Length: > 0 } snapshotId
                ? await manager.StartVmFromSnapshotAsync(vmId, snapshotId, ct)
            : await manager.StartVmAsync(vmId, ct);
        if (!result.Success)
        {
            // Throw so ProcessCommandAsync's catch acks Success=false WITH the reason
            // (same pattern as CreateVm's TERMINAL: marker). The "CODE: message" form
            // lets the orchestrator act on NOT_FOUND, which means this node no longer
            // has the VM; any other code is a failure it may retry.
            throw new InvalidOperationException(
                $"{result.ErrorCode ?? "START_FAILED"}: {result.ErrorMessage ?? "start failed"}");
        }
        return true;
    }

    private async Task<(bool success, string? data)> HandleScanVmAsync(string payload, CancellationToken ct)
    {
        string? vmId = null;
        try
        {
            var root = JsonDocument.Parse(payload).RootElement;
            vmId = GetStringProperty(root, "vmId", "VmId");
            if (string.IsNullOrEmpty(vmId))
                return (false, JsonSerializer.Serialize(new { error = "missing vmId" }, JsonOptions.Wire));

            // Independent precondition check (plan §4.5 step 3): the orchestrator asserted
            // the VM is held+stopped, but its view can be stale; the node's cannot. Reading a
            // live disk is incoherent and unsafe. Refuse a running VM — a Failed record, not
            // an Unscannable one: no scan occurred.
            var manager = await ResolveManagerForVmAsync(vmId, ct);
            var vmInstance = await manager.GetVmAsync(vmId, ct);
            if (vmInstance != null && vmInstance.Status == VmStatus.Running)
            {
                _logger.LogWarning("ScanVm: refusing VM {VmId} — it is Running", vmId);
                return (false, JsonSerializer.Serialize(new { error = "VM is running" }, JsonOptions.Wire));
            }

            var diskPath = Path.Combine(_libvirtOptions.VmStoragePath, vmId, "disk.qcow2");

            var result = await _csamScanner.ScanAsync(vmId, diskPath, ct);

            // Honesty clamp, same rule as pass 1, new home: a matcher-less scanner never
            // reports Clean. If the scanner is not Enabled, any Clean becomes NotScanned.
            var overall = (!_csamScanner.Enabled && result.Overall == CsamOutcome.Clean)
                ? CsamOutcome.NotScanned
                : result.Overall;

            var data = JsonSerializer.Serialize(new
            {
                outcome = overall.ToString(),
                matcher = _csamScanner.GetType().Name,
                enabled = _csamScanner.Enabled,
                files = result.Files.Where(f => f.Outcome == CsamOutcome.Match)
                                    .Select(f => new { f.Path, f.MatchHash, f.DbSource })
            }, JsonOptions.Wire);

            _logger.LogInformation("ScanVm: VM {VmId} → {Outcome} ({Matcher})",
                vmId, overall, _csamScanner.GetType().Name);
            return (true, data);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "ScanVm: failed for VM {VmId}", vmId ?? "(unknown)");
            return (false, JsonSerializer.Serialize(new { error = ex.Message }, JsonOptions.Wire));
        }
    }

    /// <summary>
    /// Asks the guest to reboot and waits until it has (<see cref="RestartWatch"/>). The VM is
    /// never off, so unlike a stop this releases neither its GPU nor its GPU proxy token.
    /// </summary>
    private async Task<(bool success, string? data)> HandleRestartVmAsync(
        string payload, TaskCompletionSource asked, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(payload);
        var vmId = GetStringProperty(doc.RootElement, "VmId", "vmId");
        if (string.IsNullOrEmpty(vmId)) return (false, null);

        var manager = await ResolveManagerForVmAsync(vmId, ct);
        var bootId = await manager.GetBootIdAsync(vmId, ct);
        var result = await manager.RestartVmAsync(vmId, force: false, ct);
        if (!result.Success)
        {
            // As in HandleStartVmAsync: the ack then carries the reason.
            throw new InvalidOperationException(
                $"{result.ErrorCode ?? "RESTART_FAILED"}: {result.ErrorMessage ?? "restart failed"}");
        }
        asked.TrySetResult();
        return (true, await RestartWatch.WaitAsync(
            manager, vmId, bootId, RestartWatch.Limit, TimeSpan.FromSeconds(3), ct));
    }

    private async Task<bool> HandleStopVmAsync(string payload, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(payload);
        var vmId = GetStringProperty(doc.RootElement, "VmId", "vmId");
        var force = doc.RootElement.TryGetProperty("Force", out var forceProp) && forceProp.GetBoolean();
        if (string.IsNullOrEmpty(vmId)) return false;

        var manager = await ResolveManagerForVmAsync(vmId, ct);

        // Release GPU assignment on stop (VFIO will unbind)
        var vmInstance = await manager.GetVmAsync(vmId, ct);

        if (vmInstance?.Spec.GpuMode == GpuMode.Passthrough &&
            !string.IsNullOrEmpty(vmInstance.Spec.GpuPciAddress))
        {
            if (_assignedGpus.TryRemove(vmInstance.Spec.GpuPciAddress, out _))
            {
                _logger.LogInformation(
                    "VM {VmId}: Released GPU {PciAddr} back to pool on stop",
                    vmId, vmInstance.Spec.GpuPciAddress);
            }
        }

        // Terminate GPU proxy session for Proxied VMs.
        // removeToken=true — VM is stopped; token removed so the daemon no longer
        // accepts connections from it. A restarted VM would need recreation to
        // obtain a new token and cloud-init injection.
        if (vmInstance != null)
            await _gpuProxy.CleanupGpuProxySessionAsync(vmInstance.Spec, removeToken: true, ct);

        _logger.LogInformation("Stopping VM {VmId} (force={Force})", vmId, force);
        var result = await manager.StopVmAsync(vmId, force, ct);
        return result.Success;
    }

    private async Task<bool> HandleDeleteVmAsync(string payload, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(payload);
        var vmId = GetStringProperty(doc.RootElement, "VmId", "vmId");
        if (string.IsNullOrEmpty(vmId)) return false;

        var manager = await ResolveManagerForVmAsync(vmId, ct);
        var vmInstance = await manager.GetVmAsync(vmId, ct);

        // Clean up relay VM NAT rules
        if (vmInstance?.Spec.Role == VmRole.Relay &&
            !string.IsNullOrEmpty(vmInstance.Spec.IpAddress))
        {
            _logger.LogInformation(
                "Removing NAT rules for relay VM {VmId} ({IpAddress})",
                vmId, vmInstance.Spec.IpAddress);

            await _natRuleManager.RemovePortForwardingAsync(
                vmInstance.Spec.IpAddress,
                51820,
                "udp",
                ct);
        }

        // Clean up Direct Access ports (Smart Port Allocation)
        try
        {
            // Not those this node relays: the VM may have moved from here to a node behind
            // this relay, and then they lead to where it runs now.
            var portMappings = (await _portMappingRepository.GetByVmIdAsync(vmId)).Where(m => !m.IsRelayed).ToList();
            if (portMappings.Any())
            {
                _logger.LogInformation(
                    "Cleaning up {Count} Direct Access port(s) for VM {VmId}",
                    portMappings.Count, vmId);

                foreach (var mapping in portMappings)
                {
                    _logger.LogInformation(
                        "Removing port {PublicPort} → {Destination}:{VmPort} (VM {VmId})",
                        mapping.PublicPort, mapping.VmPrivateIp, mapping.VmPort, vmId);

                    // Remove iptables rules
                    try
                    {
                        await _portForwardingManager.RemoveForwardingAsync(
                            mapping.VmPrivateIp,  // Could be VM IP or tunnel IP for relay forwarding
                            mapping.VmPort,
                            mapping.PublicPort,
                            mapping.Protocol,
                            ct);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex,
                            "Failed to remove iptables rules for port {PublicPort}, continuing cleanup",
                            mapping.PublicPort);
                    }

                    // Release port back to pool
                    try
                    {
                        await _portPoolManager.ReleasePortAsync(mapping.PublicPort, ct);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex,
                            "Failed to release port {PublicPort} back to pool",
                            mapping.PublicPort);
                    }

                    // Remove from database
                    await _portMappingRepository.RemoveAsync(vmId, mapping.VmPort);
                }

                _logger.LogInformation(
                    "✓ Cleaned up {Count} Direct Access port(s) for VM {VmId}",
                    portMappings.Count, vmId);
            }
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error cleaning up Direct Access ports for VM {VmId}", vmId);
            // Continue with VM deletion even if port cleanup fails
        }

        // Release GPU assignment if this VM had a passthrough GPU
        if (vmInstance?.Spec.GpuMode == GpuMode.Passthrough &&
            !string.IsNullOrEmpty(vmInstance.Spec.GpuPciAddress))
        {
            if (_assignedGpus.TryRemove(vmInstance.Spec.GpuPciAddress, out _))
            {
                _logger.LogInformation(
                    "VM {VmId}: Released GPU {PciAddr} back to pool",
                    vmId, vmInstance.Spec.GpuPciAddress);
            }
        }

        _logger.LogInformation("Deleting VM {VmId}", vmId);
        var result = await manager.DeleteVmAsync(vmId, ct);
        return result.Success;
    }

    private async Task<bool> HandleBenchmarkAsync(CancellationToken ct)
    {
        _logger.LogInformation("Looking at this machine's hardware again...");
        var resources = await _resourceDiscovery.DiscoverAllAsync(ct);
        _logger.LogInformation("Hardware inventory renewed");
        return true;
    }

    /// <summary>
    /// Resolve which manager owns a given VM (libvirt or Docker)
    /// </summary>
    private async Task<IVmManager> ResolveManagerForVmAsync(string vmId, CancellationToken ct)
    {
        // Default to libvirt VM manager
        return _vmManager;
    }

    // Helper methods to handle case-insensitive property names
    private static string? GetStringProperty(JsonElement element, params string[] propertyNames)
    {
        foreach (var name in propertyNames)
        {
            if (element.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.String)
            {
                return prop.GetString();
            }
        }
        return null;
    }

    private static int? GetIntProperty(JsonElement element, params string[] propertyNames)
    {
        foreach (var name in propertyNames)
        {
            if (element.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.Number)
            {
                return prop.GetInt32();
            }
        }
        return null;
    }

    private static long? GetLongProperty(JsonElement element, params string[] propertyNames)
    {
        foreach (var name in propertyNames)
        {
            if (element.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.Number)
            {
                return prop.GetInt64();
            }
        }
        return null;
    }

    /// <summary>
    /// Handle AllocatePort command for Smart Port Allocation.
    /// Payload format: { "VmId": "...", "VmPrivateIp": "...", "VmPort": 22, "Protocol": 1, "Label": "SSH" }
    /// </summary>
    private async Task<(bool success, string? data)> HandleAllocatePortAsync(string payload, CancellationToken ct)
    {
        try
        {
            using var doc = JsonDocument.Parse(payload);
            var root = doc.RootElement;

            string? vmId = GetStringProperty(root, "vmId", "VmId");
            string? vmPrivateIp = GetStringProperty(root, "vmPrivateIp", "VmPrivateIp");
            int? vmPort = GetIntProperty(root, "vmPort", "VmPort");
            int? protocolInt = GetIntProperty(root, "protocol", "Protocol");
            string? label = GetStringProperty(root, "label", "Label");

            // NEW: Relay forwarding fields
            bool? isRelayForwarding = root.TryGetProperty("isRelayForwarding", out var relayProp) || root.TryGetProperty("IsRelayForwarding", out relayProp)
                ? relayProp.GetBoolean()
                : false;
            string? tunnelDestinationIp = GetStringProperty(root, "tunnelDestinationIp", "TunnelDestinationIp");

            if (string.IsNullOrEmpty(vmId) || string.IsNullOrEmpty(vmPrivateIp) || vmPort == null || protocolInt == null)
            {
                _logger.LogError("Invalid AllocatePort payload: missing required fields");
                return (false, null);
            }

            var protocol = (PortProtocol)protocolInt.Value;

            // Determine forwarding destination
            string forwardingDestination;
            string forwardingType;

            if (isRelayForwarding == true && !string.IsNullOrEmpty(tunnelDestinationIp))
            {
                // Relay node - forward to CGNAT node via tunnel
                forwardingDestination = tunnelDestinationIp;
                forwardingType = "relay→tunnel";

                _logger.LogInformation(
                    "Relay forwarding for CGNAT VM {VmId}: will forward to tunnel {TunnelIp}:{VmPort}",
                    vmId, tunnelDestinationIp, vmPort);
            }
            else
            {
                // Direct access - forward to local VM
                forwardingDestination = vmPrivateIp;
                forwardingType = "direct→vm";

                _logger.LogInformation(
                    "Direct forwarding for VM {VmId}: will forward to {VmIp}:{VmPort}",
                    vmId, vmPrivateIp, vmPort);
            }

            _logger.LogInformation(
                "Allocating port for VM {VmId} ({Destination}:{VmPort}) - {Protocol} [{Type}]",
                vmId, forwardingDestination, vmPort, protocol, forwardingType);

            // Check if a specific public port was requested (for 3-hop CGNAT forwarding)
            int? requestedPublicPort = GetIntProperty(root, "publicPort", "PublicPort");

            int? publicPort;
            if (requestedPublicPort.HasValue && requestedPublicPort.Value > 0)
            {
                // Use the specified port (orchestrator is coordinating multi-hop forwarding)
                _logger.LogInformation(
                    "Using specified public port {PublicPort} for VM {VmId} (3-hop forwarding)",
                    requestedPublicPort.Value, vmId);

                // Reserve this specific port in the pool
                bool reserved = await _portPoolManager.ReserveSpecificPortAsync(requestedPublicPort.Value, ct);
                if (!reserved)
                {
                    _logger.LogError(
                        "Cannot allocate requested port {PublicPort} for VM {VmId} - port already in use or out of range",
                        requestedPublicPort.Value, vmId);
                    return (false, null);
                }

                publicPort = requestedPublicPort.Value;
            }
            else
            {
                // Allocate any available port from pool (normal Direct Access)
                publicPort = await _portPoolManager.AllocatePortAsync(ct);
                if (publicPort == null)
                {
                    _logger.LogError("Port pool exhausted - cannot allocate port for VM {VmId}", vmId);
                    return (false, null);
                }
            }

            // Create port mapping in database
            var mapping = new PortMapping
            {
                VmId = vmId,
                VmPrivateIp = forwardingDestination,  // Store actual forwarding destination
                VmPort = vmPort.Value,
                PublicPort = publicPort.Value,
                Protocol = protocol,
                Label = $"{label} ({forwardingType})"  // Include forwarding type in label
            };

            var added = await _portMappingRepository.AddAsync(mapping);
            if (!added)
            {
                _logger.LogError("Failed to save port mapping to database");
                await _portPoolManager.ReleasePortAsync(publicPort.Value, ct);
                return (false, null);
            }

            // Create iptables forwarding rules
            var success = await _portForwardingManager.CreateForwardingAsync(
                forwardingDestination,  // Tunnel IP for relay, VM IP for direct
                vmPort.Value,
                publicPort.Value,
                protocol,
                ct);

            if (!success)
            {
                _logger.LogError("Failed to create iptables rules");
                await _portMappingRepository.RemoveAsync(vmId, vmPort.Value);
                await _portPoolManager.ReleasePortAsync(publicPort.Value, ct);
                return (false, null);
            }

            _logger.LogInformation(
                "✓ Port allocated: {PublicPort} → {Destination}:{VmPort} (VM {VmId}) [{Type}]",
                publicPort.Value, forwardingDestination, vmPort.Value, vmId, forwardingType);

            // Create acknowledgment data with allocated port info
            var ackData = JsonSerializer.Serialize(new
            {
                VmPort = vmPort.Value,
                PublicPort = publicPort.Value,
                Protocol = (int)protocol
            });

            return (true, ackData);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error handling AllocatePort command");
            return (false, null);
        }
    }

    /// <summary>
    /// Handle RemovePort command for Smart Port Allocation.
    /// Payload format: { "VmId": "...", "VmPort": 22, "Protocol": 1 }
    /// </summary>
    private async Task<bool> HandleRemovePortAsync(string payload, CancellationToken ct)
    {
        try
        {
            using var doc = JsonDocument.Parse(payload);
            var root = doc.RootElement;

            string? vmId = GetStringProperty(root, "vmId", "VmId");
            int? vmPort = GetIntProperty(root, "vmPort", "VmPort");
            int? publicPort = GetIntProperty(root, "publicPort", "PublicPort");
            int? protocolInt = GetIntProperty(root, "protocol", "Protocol");

            if (string.IsNullOrEmpty(vmId) || vmPort == null || protocolInt == null)
            {
                _logger.LogError("Invalid RemovePort payload: missing required fields");
                return false;
            }

            var protocol = (PortProtocol)protocolInt.Value;

            _logger.LogInformation(
                "Removing port mapping for VM {VmId} port {VmPort} ({Protocol})",
                vmId, vmPort, protocol);

            // Get mapping to find public port
            var mappings = await _portMappingRepository.GetByVmIdAsync(vmId);

            // For relay forwarding (VmPort=0), match by PublicPort instead
            // All relay mappings have VmPort=0, so matching by VmPort would return first mapping
            PortMapping? mapping;
            if (vmPort.Value == 0 && publicPort.HasValue)
            {
                mapping = mappings.FirstOrDefault(m => m.PublicPort == publicPort.Value);
                _logger.LogDebug(
                    "Relay port removal - matching by PublicPort {PublicPort}",
                    publicPort.Value);
            }
            else
            {
                mapping = mappings.FirstOrDefault(m => m.VmPort == vmPort.Value);
            }

            if (mapping == null)
            {
                _logger.LogWarning("Port mapping not found for VM {VmId} port {VmPort}", vmId, vmPort);
                return false;
            }


            var success = await _portForwardingManager.RemoveForwardingAsync(
                mapping.VmPrivateIp,
                mapping.VmPort,
                mapping.PublicPort,
                protocol,
                ct);

            if (!success)
            {
                _logger.LogWarning("Failed to remove iptables rules (may not exist)");
            }

            // Remove from database
            // For relay mappings (VmPort=0), remove by PublicPort to avoid deleting all relay mappings
            bool removed;
            if (vmPort.Value == 0)
            {
                removed = await _portMappingRepository.RemoveByPublicPortAsync(mapping.PublicPort);
                _logger.LogDebug("Removed relay mapping by PublicPort {PublicPort}", mapping.PublicPort);
            }
            else
            {
                removed = await _portMappingRepository.RemoveAsync(vmId, vmPort.Value);
            }

            if (!removed)
            {
                _logger.LogError("Failed to remove port mapping from database");
                return false;
            }

            // Release port back to pool
            await _portPoolManager.ReleasePortAsync(mapping.PublicPort, ct);

            _logger.LogInformation(
                "✓ Port mapping removed: {PublicPort} → VM {VmId}:{VmPort}",
                mapping.PublicPort, vmId, vmPort.Value);

            return true;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error handling RemovePort command");
            return false;
        }
    }

    /// <summary>
    /// Restores passthrough GPU assignments from persisted VM state on startup.
    /// Prevents double-assignment after an agent restart where VMs with
    /// passthrough GPUs survived but _assignedGpus was cleared.
    /// </summary>
    private void HydrateAssignedGpus()
    {
        try
        {
            // Delegate to IResourceDiscoveryService — single VmRepository query
            // shared with snapshot GPU accounting. No direct _repository access here.
            var assignments = _resourceDiscovery.GetActivePassthroughAssignments();

            foreach (var (pciAddr, vmId) in assignments)
            {
                _assignedGpus.TryAdd(pciAddr, vmId);
                _logger.LogInformation(
                    "GPU pool restore: {PciAddr} → VM {VmId}",
                    pciAddr, vmId);
            }

            if (_assignedGpus.Count > 0)
                _logger.LogInformation(
                    "GPU assignment pool hydrated: {Count} passthrough assignment(s) restored",
                    _assignedGpus.Count);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "Failed to hydrate GPU assignment pool — " +
                "double-assignment guard may be incomplete until next VM restart");
        }
    }
}