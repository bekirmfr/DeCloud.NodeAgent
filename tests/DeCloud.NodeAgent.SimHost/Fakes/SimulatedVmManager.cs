using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// In-memory hypervisor. Stands in for LibvirtVmManager behind IVmManager.
///
/// Kept real: the VM records live in the agent's real VmRepository (SQLite), so a
/// restarted simulated node comes back with its VMs exactly as a real agent reloads
/// them.
///
/// Simulated: a created VM sits in Provisioning for Sim:VmBootSeconds, then is
/// Running with every declared service Ready (the job VmReadinessMonitor does with
/// the guest agent on a real node). Usage figures are synthetic but plausible.
/// Failure injection: VM ids listed in Sim:FailCreateFor fail to create.
/// </summary>
public sealed class SimulatedVmManager : BackgroundService, IVmManager
{
    private readonly Dictionary<string, VmInstance> _vms = new();
    private readonly VmRepository _repository;
    private int _nextIp;
    private readonly SimOptions _sim;
    private readonly ILogger<SimulatedVmManager> _logger;
    private readonly TaskCompletionSource _loaded = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public SimulatedVmManager(
        VmRepository repository,
        IOptions<SimOptions> sim, ILogger<SimulatedVmManager> logger)
    {
        _repository = repository;
        _sim = sim.Value;
        _logger = logger;
    }

    // ── Background: load persisted VMs, then advance boots and readiness ─────

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        foreach (var vm in await _repository.LoadAllVmsAsync())
        {
            if (vm.Status == VmStatus.Deleted) continue;
            lock (_vms) _vms[vm.VmId] = vm;
        }
        _loaded.TrySetResult();
        _logger.LogInformation("Sim: hypervisor ready with {Count} persisted VM(s)", _vms.Count);

        while (!stoppingToken.IsCancellationRequested)
        {
            await AdvanceAsync();
            await Task.Delay(TimeSpan.FromSeconds(1), stoppingToken).ContinueWith(_ => { });
        }
    }

    private async Task AdvanceAsync()
    {
        List<VmInstance> changed = new();
        var bootTime = TimeSpan.FromSeconds(Math.Max(0, _sim.VmBootSeconds));
        lock (_vms)
        {
            foreach (var vm in _vms.Values)
            {
                if (vm.Status == VmStatus.Provisioning && vm.DiskBuild == null && DateTime.UtcNow - (vm.StartedAt ?? vm.CreatedAt) >= bootTime)
                {
                    vm.Status = VmStatus.Running;
                    vm.StartedAt = DateTime.UtcNow;
                    changed.Add(vm);
                }
                else if (vm.Status == VmStatus.Stopping)
                {
                    vm.Status = VmStatus.Stopped;
                    vm.StoppedAt = DateTime.UtcNow;
                    changed.Add(vm);
                }

                if (vm.Status == VmStatus.Running)
                {
                    if (vm.Services.Count == 0)
                    {
                        vm.Services.Add(new VmServiceModel { Name = "System", CheckType = CheckType.CloudInitDone });
                        if (!changed.Contains(vm)) changed.Add(vm);
                    }
                    foreach (var s in vm.Services.Where(s => s.Status is not (ServiceStatus.Ready or ServiceStatus.TimedOut)))
                    {
                        if (s.ExecCommand == "false") // a service that never gets ready
                        {
                            s.Status = ServiceStatus.TimedOut;
                            if (!changed.Contains(vm)) changed.Add(vm);
                            continue;
                        }
                        s.Status = ServiceStatus.Ready;
                        s.ReadyAt = DateTime.UtcNow;
                        s.StatusMessage = "simulated";
                        if (!changed.Contains(vm)) changed.Add(vm);
                    }
                }
            }
        }
        foreach (var vm in changed) await _repository.SaveVmAsync(vm);
    }

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    public async Task<VmOperationResult> CreateVmAsync(VmSpec spec, string? password = null, CancellationToken ct = default)
    {
        await _loaded.Task.WaitAsync(ct);
        if (_sim.FailCreateFor.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Contains(spec.Id))
            return VmOperationResult.Fail(spec.Id, "Simulated create failure (Sim:FailCreateFor)", "SIM_INJECTED_FAILURE");

        lock (_vms)
        {
            if (_vms.ContainsKey(spec.Id))
                return VmOperationResult.Fail(spec.Id, "VM already exists", "ALREADY_EXISTS");
        }

        if (string.IsNullOrEmpty(spec.IpAddress))
            spec.IpAddress = $"192.168.122.{20 + Interlocked.Increment(ref _nextIp) % 230}";

        var vm = new VmInstance
        {
            VmId = spec.Id,
            Name = spec.Name,
            Spec = spec,
            Status = VmStatus.Provisioning,
            CreatedAt = DateTime.UtcNow,
            LastHeartbeat = DateTime.UtcNow,
            DiskBuild = spec.Snapshot != null ? new(0, _sim.VmDiskBlocks) : null,
        };
        lock (_vms) _vms[spec.Id] = vm;
        await _repository.SaveVmAsync(vm);
        for (var second = 1; spec.Snapshot != null && second <= _sim.DiskBuildSeconds; second++)
        {
            await Task.Delay(TimeSpan.FromSeconds(1), ct);
            vm.DiskBuild = new(_sim.VmDiskBlocks * second / _sim.DiskBuildSeconds, _sim.VmDiskBlocks);
        }
        vm.DiskBuild = null;
        _logger.LogInformation("Sim: created VM {VmId} ({Name}, role {Role})", spec.Id, spec.Name, spec.Role);
        return VmOperationResult.Ok(spec.Id, VmStatus.Provisioning);
    }

    public Task<VmOperationResult> StartVmAsync(string vmId, CancellationToken ct = default)
        => Transition(vmId, vm =>
        {
            if (vm.ComplianceHold) return VmOperationResult.Fail(vmId, "VM is administratively held", "VM_HELD");
            if (vm.Status is VmStatus.Running or VmStatus.Provisioning) return VmOperationResult.Ok(vmId, vm.Status);
            vm.Status = VmStatus.Provisioning;
            vm.StartedAt = DateTime.UtcNow;
            return VmOperationResult.Ok(vmId, VmStatus.Provisioning);
        });

    // A simulated VM has no disk to exchange.
    public Task<VmOperationResult> StartVmFromSnapshotAsync(string vmId, string snapshotId, CancellationToken ct = default) => StartVmAsync(vmId, ct);

    public Task<VmOperationResult> StartVmAsync(string vmId, VmSize size, CancellationToken ct = default)
        => Transition(vmId, vm =>
        {
            if (vm.Status != VmStatus.Stopped) return VmOperationResult.Fail(vmId, "The VM must be off to change its size", "NOT_OFF");
            if (size.VirtualCpuCores == _sim.FailResizeToCores) return VmOperationResult.Fail(vmId, "Simulated failure (Sim:FailResizeToCores)", "RESIZE_FAILED");
            vm.Spec.VirtualCpuCores = size.VirtualCpuCores;
            vm.Spec.MemoryBytes = size.MemoryBytes;
            vm.Spec.DiskBytes = size.DiskBytes;
            vm.Spec.ComputePointCost = size.ComputePointCost;
            vm.Status = VmStatus.Provisioning;
            vm.StartedAt = DateTime.UtcNow;
            return VmOperationResult.Ok(vmId, VmStatus.Provisioning);
        });

    public Task<VmOperationResult> StopVmAsync(string vmId, bool force = false, CancellationToken ct = default)
        => Transition(vmId, vm =>
        {
            vm.Status = force ? VmStatus.Stopped : VmStatus.Stopping;
            if (force) vm.StoppedAt = DateTime.UtcNow;
            return VmOperationResult.Ok(vmId, vm.Status);
        });

    public Task<VmOperationResult> RestartVmAsync(string vmId, bool force = false, CancellationToken ct = default)
        => Transition(vmId, vm =>
        {
            if (vm.ComplianceHold) return VmOperationResult.Fail(vmId, "VM is administratively held", "VM_HELD");
            vm.Status = VmStatus.Provisioning;
            vm.StartedAt = DateTime.UtcNow;
            foreach (var s in vm.Services) s.Status = ServiceStatus.Pending;
            return VmOperationResult.Ok(vmId, VmStatus.Provisioning);
        });

    /// <summary>A booted VM's start time: like the real id, it differs after every boot.</summary>
    public Task<string?> GetBootIdAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms)
            return Task.FromResult(_vms.TryGetValue(vmId, out var vm) && vm.Status == VmStatus.Running
                ? vm.StartedAt?.Ticks.ToString() : null);
    }

    public Task<VmOperationResult> PauseVmAsync(string vmId, CancellationToken ct = default)
        => Transition(vmId, vm => { vm.Status = VmStatus.Paused; return VmOperationResult.Ok(vmId, VmStatus.Paused); });

    public Task<VmOperationResult> ResumeVmAsync(string vmId, CancellationToken ct = default)
        => Transition(vmId, vm => { vm.Status = VmStatus.Running; return VmOperationResult.Ok(vmId, VmStatus.Running); });

    public async Task<VmOperationResult> DeleteVmAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms) { _vms.Remove(vmId); }
        await _repository.DeleteVmAsync(vmId);
        _logger.LogInformation("Sim: deleted VM {VmId}", vmId);
        return VmOperationResult.Ok(vmId, VmStatus.Deleted);
    }

    private async Task<VmOperationResult> Transition(string vmId, Func<VmInstance, VmOperationResult> change)
    {
        // Like the libvirt manager's InitializeAsync gate: until the persisted list is
        // loaded, "not in _vms" does not mean the VM is gone, so NOT_FOUND would be a lie.
        await _loaded.Task;
        VmInstance? vm;
        VmOperationResult result;
        lock (_vms)
        {
            if (!_vms.TryGetValue(vmId, out vm))
                return VmOperationResult.Fail(vmId, "VM not found", "NOT_FOUND");
            result = change(vm);
        }
        await _repository.SaveVmAsync(vm);
        return result;
    }

    // ── Queries ───────────────────────────────────────────────────────────────

    public Task<VmInstance?> GetVmAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms) return Task.FromResult(_vms.TryGetValue(vmId, out var vm) ? vm : null);
    }

    public bool IsVmListComplete => _loaded.Task.IsCompleted;

    public IReadOnlyCollection<VmInstance> GetAllVms(VmRole? vmRole = null, VmStatus? vmState = null)
    {
        lock (_vms)
            return _vms.Values
                .Where(vm => vmRole == null || vm.Spec.Role == vmRole)
                .Where(vm => vmState == null || vm.Status == vmState)
                .ToList();
    }

    // The simulated node has no system VMs to update.
    public IReadOnlyCollection<VmInstance> GetSetAsideVms() => [];
    public Task SetAsideAsync(string vmId, bool aside, CancellationToken ct = default) =>
        throw new NotSupportedException();

    public IReadOnlyCollection<VmInstance> GetSystemVms(VmStatus? vmState = null)
    {
        lock (_vms)
            return _vms.Values
                .Where(vm => vm.Spec.Category == VmCategory.System)
                .Where(vm => vmState == null || vm.Status == vmState)
                .ToList();
    }

    public IReadOnlyCollection<VmInstance> GetRunningVms() => GetAllVms(vmState: VmStatus.Running);

    public VmInstance? GetRunningSystemVm(VmRole? vmRole = null)
        => GetSystemVms(VmStatus.Running).FirstOrDefault(vm => vm.Spec.Role == vmRole);

    public Task<VmResourceUsage> GetVmUsageAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms)
        {
            if (!_vms.TryGetValue(vmId, out var vm) || vm.Status != VmStatus.Running)
                return Task.FromResult(new VmResourceUsage { MeasuredAt = DateTime.UtcNow });
            var uptime = (DateTime.UtcNow - (vm.StartedAt ?? vm.CreatedAt)).TotalSeconds;
            return Task.FromResult(new VmResourceUsage
            {
                CpuPercent = 10,
                MemoryUsedBytes = vm.Spec.MemoryBytes / 2,
                NetworkRxBytes = (long)(uptime * 1_000),
                NetworkTxBytes = (long)(uptime * 1_000),
                MeasuredAt = DateTime.UtcNow,
            });
        }
    }

    public Task ReconcileAllWithLibvirtAsync(CancellationToken ct = default) => Task.CompletedTask;

    public Task<bool> VmExistsAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms) return Task.FromResult(_vms.ContainsKey(vmId));
    }

    public Task<bool> SetAutostartAsync(string vmId, bool enabled, CancellationToken ct = default)
    {
        lock (_vms) return Task.FromResult(_vms.ContainsKey(vmId));
    }

    public async Task<bool> SetComplianceHoldAsync(string vmId, bool held, CancellationToken ct = default)
    {
        VmInstance? vm;
        lock (_vms) _vms.TryGetValue(vmId, out vm);
        vm ??= await _repository.LoadVmAsync(vmId);
        if (vm == null) return false;
        if (vm.ComplianceHold != held)
        {
            vm.ComplianceHold = held;
            await _repository.SaveVmAsync(vm);
        }
        return true;
    }

    public Task<string?> GetVmIpAddressAsync(string vmId, CancellationToken ct = default)
    {
        lock (_vms)
            return Task.FromResult(_vms.TryGetValue(vmId, out var vm) && vm.Status == VmStatus.Running
                ? vm.Spec.IpAddress : null);
    }

    public Task<bool> ApplyQuotaCapAsync(VmInstance vm, int quotaMicroseconds, int periodMicroseconds = 100000, CancellationToken ct = default)
        => Task.FromResult(true);
}
