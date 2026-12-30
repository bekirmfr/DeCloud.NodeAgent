using System.Collections.Concurrent;
using System.Threading.Channels;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services.Snapshots;

/// <summary>Refused or failed for a reason that the VM's owner is told.</summary>
public sealed class SnapshotException(string message) : Exception(message);

public interface ISnapshotMaker
{
    /// <summary>
    /// Gives the VM's disk, as it is at one moment, to this node's block store. Reports how far
    /// it is, and returns the finished work.
    /// </summary>
    Task<SnapshotWork> TakeAsync(VmInstance vm, string snapshotId, Action<SnapshotWork> report, CancellationToken ct);

    /// <summary>Builds the disk of a snapshot next to the VM's own, for <see cref="IVmManager.StartVmFromSnapshotAsync"/>.</summary>
    Task BuildDiskAsync(VmInstance vm, SnapshotSource snapshot, Action<SnapshotWork> report, CancellationToken ct);
}

/// <summary>
/// What the owners of VMs on this node asked for: snapshots to take, and disks to build so that
/// a VM can go back to one. One after another, while the VMs run.
///
/// Nothing is written down. If the agent restarts in the middle, the orchestrator learns that
/// this node knows nothing of the work, takes it for failed, and the block stores delete what
/// they got.
/// </summary>
public sealed class VmSnapshots(
    IVmManager vms, ISnapshotMaker maker, IOptions<LibvirtVmManagerOptions> options, ILogger<VmSnapshots> logger) : BackgroundService
{
    private readonly record struct Key(string VmId, string SnapshotId, bool BuildsDisk);

    private readonly Channel<(Key Key, SnapshotSource? Source)> _asked = Channel.CreateUnbounded<(Key, SnapshotSource?)>();
    private readonly ConcurrentDictionary<Key, SnapshotWork> _work = new();

    /// <summary>Asking again changes nothing, unless it failed.</summary>
    public SnapshotWork Take(string vmId, string snapshotId) => Ask(new(vmId, snapshotId, false), null);

    public SnapshotWork BuildDisk(string vmId, SnapshotSource source) => Ask(new(vmId, source.Id, true), source);

    public SnapshotWork Get(string vmId, string snapshotId, bool buildsDisk) =>
        _work.GetValueOrDefault(new(vmId, snapshotId, buildsDisk)) ?? new SnapshotWork();

    private SnapshotWork Ask(Key key, SnapshotSource? source)
    {
        // It becomes part of a file name.
        if (!Guid.TryParse(key.SnapshotId, out _)) throw new SnapshotException("This is not the id of a snapshot.");
        var vm = Find(key.VmId);
        if (vm.ComplianceHold) throw new SnapshotException("This VM is administratively held.");
        if (vm.Spec.Role != VmRole.General || vm.Spec.DeploymentMode == DeploymentMode.Container)
            throw new SnapshotException("There are no snapshots of this kind of VM.");
        if (vm.Status is not (VmStatus.Running or VmStatus.Stopped))
            throw new SnapshotException("The VM must be running or stopped. If it was just started, try again in a minute.");

        var working = new SnapshotWork { State = SnapshotWorkState.Working };
        while (true)
        {
            if (_work.TryAdd(key, working)) break;
            if (!_work.TryGetValue(key, out var known)) continue;
            // A disk that was built may be used already.
            if (known.State != SnapshotWorkState.Failed && !(key.BuildsDisk && known.State == SnapshotWorkState.Ready)) return known;
            if (_work.TryUpdate(key, working, known)) break;
        }
        _asked.Writer.TryWrite((key, source));
        return working;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        DeleteLeftovers();
        try
        {
            await foreach (var (key, source) in _asked.Reader.ReadAllAsync(stoppingToken))
            {
                await WorkAsync(key, source, stoppingToken);
                foreach (var gone in _work.Keys.Where(k => vms.GetAllVms().All(vm => vm.VmId != k.VmId)))
                    _work.TryRemove(gone, out _);
            }
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { }
    }

    private async Task WorkAsync(Key key, SnapshotSource? source, CancellationToken ct)
    {
        try
        {
            var vm = Find(key.VmId);
            if (source == null)
            {
                logger.LogInformation("VM {VmId}: taking snapshot {SnapshotId}", key.VmId, key.SnapshotId);
                _work[key] = await maker.TakeAsync(vm, key.SnapshotId, w => _work[key] = w, ct);
            }
            else
            {
                logger.LogInformation("VM {VmId}: building the disk of snapshot {SnapshotId}", key.VmId, key.SnapshotId);
                await maker.BuildDiskAsync(vm, source, w => _work[key] = w, ct);
                _work[key] = _work[key] with { State = SnapshotWorkState.Ready };
            }
            logger.LogInformation("VM {VmId}: snapshot {SnapshotId} done, {Blocks} blocks", key.VmId, key.SnapshotId, _work[key].BlocksDone);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            logger.LogWarning(ex, "VM {VmId}: snapshot {SnapshotId} failed", key.VmId, key.SnapshotId);
            _work[key] = _work[key] with
            {
                State = SnapshotWorkState.Failed,
                Error = ex is SnapshotException ? ex.Message : "It didn't work this time. Please try again.",
            };
        }
    }

    /// <summary>Disks that were built, or half built, for a VM that then didn't start with them.</summary>
    private void DeleteLeftovers()
    {
        if (!Directory.Exists(options.Value.VmStoragePath)) return;
        foreach (var folder in Directory.GetDirectories(options.Value.VmStoragePath))
            foreach (var disk in Directory.GetFiles(folder, "disk.qcow2.snapshot-*"))
                File.Delete(disk);
    }

    private VmInstance Find(string vmId) =>
        vms.GetAllVms().FirstOrDefault(vm => vm.VmId == vmId) ?? throw new KeyNotFoundException($"No VM {vmId} on this node");
}
