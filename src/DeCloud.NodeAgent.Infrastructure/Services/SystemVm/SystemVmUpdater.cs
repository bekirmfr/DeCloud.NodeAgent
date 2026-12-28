using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services.SystemVm;

/// <summary>
/// Updates this node's system VMs to the newest version received, when the operator asks
/// for it. The old VM is only deleted once the new one has passed its checks; otherwise
/// the old one starts again.
///
/// The relay and the DHT: the new VM boots next to the old one and waits for the role's
/// identity, which it gets once the old one is off. The block store: the old VM goes off
/// first, because only one VM can use the data disk, and the disk gets a snapshot to go
/// back to.
///
/// SystemVmReconciler runs this in its own loop, so nothing repairs a VM meanwhile.
/// </summary>
public sealed class SystemVmUpdater
{
    /// <summary>The least critical first: the first failure ends the update.</summary>
    private static readonly string[] Order = [ObligationRole.Dht, ObligationRole.BlockStore, ObligationRole.Relay];

    private static readonly TimeSpan BootTime = TimeSpan.FromMinutes(5);
    private static readonly TimeSpan ShutdownTime = TimeSpan.FromMinutes(1);
    private static readonly TimeSpan CheckTime = TimeSpan.FromMinutes(10);
    private const string Snapshot = "before-update";

    private static readonly JsonSerializerOptions JsonOpts = new() { PropertyNameCaseInsensitive = true };

    private readonly IObligationStateService _state;
    private readonly ISystemVmService _systemVms;
    private readonly IVmManager _vms;
    private readonly IArtifactCacheService _artifacts;
    private readonly IImageManager _images;
    private readonly IQmpClient _qmp;
    private readonly ICommandExecutor _executor;
    private readonly LibvirtVmManagerOptions _options;
    private readonly TimeProvider _time;
    private readonly ILogger<SystemVmUpdater> _logger;

    private readonly object _lock = new();
    private readonly List<string> _progress = [];
    private bool _running, _failed;
    private bool _leftovers = true; // the agent may have stopped in the middle of an update

    public SystemVmUpdater(
        IObligationStateService state,
        ISystemVmService systemVms,
        IVmManager vms,
        IArtifactCacheService artifacts,
        IImageManager images,
        IQmpClient qmp,
        ICommandExecutor executor,
        IOptions<LibvirtVmManagerOptions> options,
        ILogger<SystemVmUpdater> logger,
        TimeProvider? time = null)
    {
        _state = state;
        _systemVms = systemVms;
        _vms = vms;
        _artifacts = artifacts;
        _images = images;
        _qmp = qmp;
        _executor = executor;
        _options = options.Value;
        _time = time ?? TimeProvider.System;
        _logger = logger;
    }

    public sealed record Status(bool Running, bool Failed, IReadOnlyList<string> Progress);

    /// <summary>How the last update since the agent started went, or how this one goes.</summary>
    public Status Current
    {
        get { lock (_lock) return new Status(_running, _failed, [.. _progress]); }
    }

    /// <summary>Ask for an update. False if one is already running.</summary>
    public bool Request()
    {
        lock (_lock)
        {
            if (_running) return false;
            _running = true;
            _failed = false;
            _progress.Clear();
            return true;
        }
    }

    /// <summary>
    /// Do the update that was asked for, if any. <paramref name="create"/> makes a VM of a
    /// role from a template, set aside, and returns its id or null.
    /// </summary>
    internal async Task RunAsync(Func<string, string, Task<string?>> create, CancellationToken ct)
    {
        if (_leftovers) _leftovers = !await CleanUpAsync(ct);
        if (!Current.Running) return;

        var failed = true;
        try
        {
            failed = !await UpdateAllAsync(create, ct);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            _logger.LogError(ex, "System VM update failed");
            Say($"Failed: {ex.Message}");
            _leftovers = true;
        }
        finally
        {
            lock (_lock)
            {
                _running = false;
                _failed = failed;
            }
        }
    }

    /// <summary>
    /// Clean up after an update that broke off. The VM that is the role's stays; if there is
    /// none, or it turns out broken, the reconciler makes one of the version in use.
    /// </summary>
    private async Task<bool> CleanUpAsync(CancellationToken ct)
    {
        var done = true;
        foreach (var vm in _vms.GetSetAsideVms())
        {
            _logger.LogWarning("Deleting VM {VmId}, left over from an unfinished update", vm.VmId);
            var deleted = await _vms.DeleteVmAsync(vm.VmId, ct);
            done &= deleted.Success;
        }
        if (_systemVms.GetRunningVm(ObligationRole.BlockStore) is { } store)
            await DeleteSnapshotAsync(store.VmId, ct);
        return done;
    }

    private async Task<bool> UpdateAllAsync(Func<string, string, Task<string?>> create, CancellationToken ct)
    {
        var updates = new List<(string Role, VmInstance Old, string TemplateJson, int Revision)>();
        foreach (var role in Order)
        {
            if (!await _systemVms.IsUpdateWaitingAsync(role, ct)) continue;

            var old = _systemVms.GetRunningVm(role)!;
            if (!old.IsFullyReady)
            {
                Say($"{role}: its VM doesn't pass its checks now, so there would be no way back. Nothing was changed.");
                return false;
            }
            var json = (await _state.GetSystemTemplateJsonAsync(role, ct))!;
            var template = JsonSerializer.Deserialize<SystemVmTemplate>(json, JsonOpts)!;
            updates.Add((role, old, json, template.Revision));

            // Before anything stops.
            Say($"{role}: downloading");
            await _artifacts.PrefetchAsync(template.Artifacts, ResourceDiscoveryService.GetArchitectureNormalised(), ct);
            await _images.EnsureImageAvailableAsync(template.BaseImageUrl, template.BaseImageHash, ct);
        }

        if (updates.Count == 0) Say("Every system VM already runs the newest version.");
        foreach (var (role, old, json, revision) in updates)
        {
            var updated = role == ObligationRole.BlockStore
                ? await UpdateStoreAsync(old, () => create(role, json), ct)
                : await UpdateSideBySideAsync(role, old, () => create(role, json), ct);
            if (!updated) return false;
            await _state.SetTemplateInUseAsync(role, revision, json, ct);
        }
        return true;
    }

    private async Task<bool> UpdateSideBySideAsync(
        string role, VmInstance old, Func<Task<string?>> create, CancellationToken ct)
    {
        Say($"{role}: starting the new VM next to the old one");
        if (await create() is not { } newId || await _vms.GetVmAsync(newId, ct) is not { } fresh)
        {
            Say($"{role}: the new VM could not be created. The old one is still running.");
            return false;
        }
        if (!await WaitAsync(() => fresh.AskedForIdentity, BootTime, ct))
        {
            await DeleteAsync(newId, ct);
            Say($"{role}: the new VM did not start its program within {BootTime.TotalMinutes} minutes. The old one is still running.");
            return false;
        }

        Say($"{role}: switching to the new VM");
        var gap = _time.GetTimestamp();
        await StopAsync(old, ct);
        await _vms.SetAsideAsync(old.VmId, true, ct);
        await _vms.SetAsideAsync(newId, false, ct);
        return await ProveAsync(role, old, newId, gap, ct);
    }

    private async Task<bool> UpdateStoreAsync(VmInstance old, Func<Task<string?>> create, CancellationToken ct)
    {
        const string role = ObligationRole.BlockStore;
        Say($"{role}: switching to the new VM");
        var gap = _time.GetTimestamp();
        await StopAsync(old, ct);

        var disk = LibvirtVmManager.DataDiskPath(_options, VmRole.BlockStore);
        // One left over from a broken-off update has the same name.
        await _executor.ExecuteAsync("qemu-img", $"snapshot -d {Snapshot} \"{disk}\"", ct);
        var snapshot = await _executor.ExecuteAsync("qemu-img", $"snapshot -c {Snapshot} \"{disk}\"", ct);
        if (!snapshot.Success)
        {
            await _vms.StartVmAsync(old.VmId, ct);
            Say($"{role}: no snapshot of its data could be made, so the old VM runs again: {snapshot.StandardError.Trim()}");
            return false;
        }

        await _vms.SetAsideAsync(old.VmId, true, ct);
        var newId = await create();
        if (newId is not null) await _vms.SetAsideAsync(newId, false, ct);
        return await ProveAsync(role, old, newId, gap, ct);
    }

    /// <summary>
    /// The new VM is the role's now. Keep it if it passes its checks, or else go back.
    /// </summary>
    private async Task<bool> ProveAsync(
        string role, VmInstance old, string? newId, long gap, CancellationToken ct)
    {
        var isStore = role == ObligationRole.BlockStore;
        var fresh = newId is null ? null : await _vms.GetVmAsync(newId, ct);

        if (fresh is not null &&
            await WaitAsync(() => fresh.Status == VmStatus.Running && fresh.IsFullyReady, CheckTime, ct))
        {
            Say($"{role}: updated. The new VM passed its checks {_time.GetElapsedTime(gap).TotalSeconds:F0} seconds after the old one was stopped.");
            if (isStore) await DeleteSnapshotAsync(newId!, ct);
            await DeleteAsync(old.VmId, ct);
            return true;
        }

        if (newId is not null) await DeleteAsync(newId, ct);
        if (isStore)
        {
            var disk = LibvirtVmManager.DataDiskPath(_options, VmRole.BlockStore);
            foreach (var step in new[] { "-a", "-d" })
            {
                var restored = await _executor.ExecuteAsync("qemu-img", $"snapshot {step} {Snapshot} \"{disk}\"", ct);
                if (!restored.Success)
                    throw new InvalidOperationException($"the store's data could not be put back: {restored.StandardError.Trim()}");
            }
        }
        await _vms.SetAsideAsync(old.VmId, false, ct);
        var started = await _vms.StartVmAsync(old.VmId, ct);
        Say(fresh is null
            ? $"{role}: the new VM could not be created."
            : $"{role}: the new VM did not pass its checks within {CheckTime.TotalMinutes} minutes.");
        Say(started.Success
            ? $"{role}: went back to the old VM."
            : $"{role}: the old VM did not start again, so the node rebuilds it in the old version: {started.ErrorMessage}");
        return false;
    }

    private async Task StopAsync(VmInstance vm, CancellationToken ct)
    {
        var stopped = await _vms.StopVmAsync(vm.VmId, force: false, ct);
        if (stopped.Success && await WaitAsync(() => IsOffAsync(vm.VmId, ct), ShutdownTime, ct)) return;

        stopped = await _vms.StopVmAsync(vm.VmId, force: true, ct);
        if (!stopped.Success)
            throw new InvalidOperationException($"VM {vm.VmId} could not be stopped: {stopped.ErrorMessage}");
    }

    private async Task<bool> IsOffAsync(string vmId, CancellationToken ct) =>
        (await _executor.ExecuteAsync("virsh", $"domstate {vmId}", ct)).StandardOutput.Trim() == "shut off";

    private async Task DeleteAsync(string vmId, CancellationToken ct)
    {
        var deleted = await _vms.DeleteVmAsync(vmId, ct);
        if (!deleted.Success)
            throw new InvalidOperationException($"VM {vmId} could not be deleted: {deleted.ErrorMessage}");
    }

    /// <summary>The disk is in use, so only its QEMU can do this.</summary>
    private async Task DeleteSnapshotAsync(string storeVmId, CancellationToken ct)
    {
        var node = await _qmp.GetDriveNodeAsync(storeVmId, 1, ct);
        if (node is null) return;
        try
        {
            await _qmp.SendAsync(storeVmId, "blockdev-snapshot-delete-internal-sync",
                new { device = node, name = Snapshot }, ct);
        }
        catch (InvalidOperationException ex)
        {
            // Also when there is none. One that stays costs disk space, not data.
            _logger.LogInformation("No snapshot of the store's data was deleted: {Message}", ex.Message);
        }
    }

    private Task<bool> WaitAsync(Func<bool> done, TimeSpan limit, CancellationToken ct) =>
        WaitAsync(() => Task.FromResult(done()), limit, ct);

    private async Task<bool> WaitAsync(Func<Task<bool>> done, TimeSpan limit, CancellationToken ct)
    {
        var start = _time.GetTimestamp();
        while (!await done())
        {
            if (_time.GetElapsedTime(start) > limit) return false;
            await Task.Delay(TimeSpan.FromSeconds(1), _time, ct);
        }
        return true;
    }

    private void Say(string line)
    {
        _logger.LogInformation("System VM update: {Line}", line);
        lock (_lock) _progress.Add(line);
    }
}
