using System.Net;
using System.Net.Http.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services.Snapshots;

/// <summary>
/// Takes a snapshot the way a copy round makes a new version: the disk is held still, read in
/// blocks of 1 MB, and encrypted with the key of the VM's copies. So the block store has most
/// blocks already if the VM has copies.
/// </summary>
public sealed class SnapshotMaker(
    LibvirtVmManager vms, VmDiskFreezer freezer, CopyKeys keys, IOrchestratorClient orchestrator,
    IObligationStateService obligations, IResourceDiscoveryService resources, IOptions<LibvirtVmManagerOptions> options) : ISnapshotMaker
{
    internal string SocketPath { get; init; } = "/run/decloud/snapshot-disk.sock"; // one snapshot at a time

    private sealed record Claim(List<string>? Missing, List<string>? Lists);

    public async Task<SnapshotWork> TakeAsync(VmInstance vm, string snapshotId, Action<SnapshotWork> report, CancellationToken ct)
    {
        var diskPath = vms.DiskPath(vm.VmId);
        if (!File.Exists(diskPath)) throw new SnapshotException("There are no snapshots of this kind of VM.");
        var address = LazysyncDaemon.BlockStoreApiOf(vms.GetRunningVms())
            ?? throw new SnapshotException("The block store of this VM's node is not running right now. Please try again later.");
        // A block or the whole list, from this host to a VM on it.
        using var store = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };
        store.DefaultRequestHeaders.Authorization = await obligations.GetBlockStoreKeyAsync(ct);

        var stopped = vm.Status == VmStatus.Stopped;
        using var round = await vms.NextCopyRoundAsync(vm.VmId, stopped, ct)
            ?? throw new SnapshotException("The VM must be running or stopped. If it was just started, try again in a minute.");
        SnapshotWork? taken = null;
        async Task ReadAsync() => taken = await ReadDiskAsync(vm.VmId, diskPath, snapshotId, address, store, report, round.Token);
        try
        {
            if (stopped) await ReadAsync();
            else
            {
                await freezer.MergeLeftoverAsync(vm.VmId, diskPath);
                if (!await freezer.WhileFrozenAsync(vm.VmId, diskPath, ReadAsync, round.Token))
                    throw new SnapshotException("The VM's disk can't be read right now. Please try again in a few minutes.");
            }
            return taken!;
        }
        catch (Exception) when (round.Token.IsCancellationRequested && !ct.IsCancellationRequested)
        {
            throw new SnapshotException("The VM was started or stopped while the snapshot was taken. Please try again.");
        }
    }

    private async Task<SnapshotWork> ReadDiskAsync(
        string vmId, string diskPath, string snapshotId, string address, HttpClient store, Action<SnapshotWork> report, CancellationToken ct)
    {
        var takenAt = DateTime.UtcNow;
        var moving = orchestrator.MovingVmIds?.Contains(vmId) == true;
        var (cipher, _, readers) = await keys.ForAsync(vmId, Path.GetDirectoryName(diskPath)!, moving, ct);
        using var _ = cipher;
        using var disk = await FrozenDisk.OpenAsync(diskPath, SocketPath, ct);
        // Compared with nothing: all blocks but the ones that are zeros.
        var (blocks, _, _) = await LazysyncDaemon.ScanChunksAsync(disk, new LazysyncState(), [], cipher, [], ct);
        if (blocks.Count == 0) throw new SnapshotException("The VM's disk is empty.");
        var different = blocks.DistinctBy(b => b.Cid).ToList();

        var claim = await ClaimAsync();
        var missing = (claim.Missing ?? []).ToHashSet();
        void Report(int pushed) => report(new SnapshotWork
        {
            State = SnapshotWorkState.Working, BlocksDone = different.Count - missing.Count + pushed, BlocksTotal = different.Count,
        });
        Report(0);
        if (missing.Count > 0)
        {
            try
            {
                await LazysyncDaemon.PushBlocksAsync(
                    store, snapshotId, disk, different.Where(b => missing.Contains(b.Cid)).ToList(), cipher, address, 0, ct, Report);
            }
            catch (BlockRefusedException ex) when (ex.Status == HttpStatusCode.InsufficientStorage)
            {
                throw new SnapshotException("The block store of this VM's node is full.");
            }
            claim = await ClaimAsync();
        }
        if (claim.Missing is { Count: > 0 } || claim.Lists is not { Count: > 0 } lists)
            throw new InvalidOperationException($"The block store lacks {claim.Missing?.Count} blocks of snapshot {snapshotId}");
        return new SnapshotWork
        {
            State = SnapshotWorkState.Ready, BlocksDone = different.Count, BlocksTotal = different.Count,
            TakenAt = takenAt, Lists = lists, Readers = readers,
        };

        async Task<Claim> ClaimAsync()
        {
            using var response = await store.PostAsJsonAsync($"{address}/snapshots/{snapshotId}",
                new { chunkMap = blocks.ToDictionary(b => b.Offset, b => b.Cid), blockSizeKb = 1024 }, ct);
            if (response.StatusCode == HttpStatusCode.NotFound) // a store of an earlier release
                throw new SnapshotException("The block store of this VM's node can't keep snapshots yet.");
            response.EnsureSuccessStatusCode();
            return (await response.Content.ReadFromJsonAsync<Claim>(JsonOptions.Wire, ct))!;
        }
    }

    public async Task BuildDiskAsync(VmInstance vm, SnapshotSource snapshot, Action<SnapshotWork> report, CancellationToken ct)
    {
        var path = vms.SnapshotDiskPath(vm.VmId, snapshot.Id);
        // For a VM that didn't go back in the end.
        foreach (var old in Directory.GetFiles(Path.GetDirectoryName(path)!, "disk.qcow2.snapshot-*")) File.Delete(old);

        var places = await vms.ReadSnapshotAsync(snapshot, ct);
        // Once as it is put together, and once more as the VM's new disk.
        var needed = 2 * (long)places.Count * 1024 * 1024;
        var promised = vms.GetAllVms().Sum(v =>
            new FileInfo(vms.DiskPath(v.VmId)) is { Exists: true } disk ? Math.Max(0, v.Spec.DiskBytes - disk.Length) : 0);
        if (resources.GetFreeDiskBytes(options.Value.VmStoragePath) - promised < needed)
            throw new SnapshotException("There is not enough free disk space on this VM's node to go back to this snapshot.");

        void Report(int written) => report(new SnapshotWork
        {
            State = SnapshotWorkState.Working, BlocksDone = written, BlocksTotal = places.Count,
        });
        Report(0);
        try
        {
            await vms.ReconstructDiskAsync(vm.VmId, path, places, vm.Spec.DiskBytes, snapshot, Report, ct);
        }
        catch
        {
            File.Delete(path);
            throw;
        }
    }
}
