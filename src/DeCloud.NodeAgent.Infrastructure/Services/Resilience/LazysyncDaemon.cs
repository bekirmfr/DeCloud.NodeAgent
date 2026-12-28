using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Background service that continuously replicates VM disks to the local
/// BlockStore VM via the lazysync protocol.
///
/// Cycle (every 5 minutes, 5 minute startup delay):
///   For each Running tenant VM with ReplicationFactor > 0:
///   1. Take a coherent point-in-time snapshot via blockdev-snapshot-sync
///      inside a guest-fsfreeze envelope:
///         a. fsfreeze — guest page cache flushed, no writes in flight
///         b. blockdev-snapshot-sync — QEMU atomically redirects guest
///            writes to a new overlay at newOverlayPath. The original
///            disk.qcow2 is now frozen and coherent at this exact moment.
///         c. thaw — guest resumes, writing to the new overlay
///      The freeze wraps the snapshot creation only (one QMP round-trip,
///      sub-second). No data movement occurs during the freeze — the
///      snapshot is instantaneous.
///   2. Scan disk.qcow2 (the frozen snapshot) in 1 MB chunks, read in place
///      (FrozenDisk). Skip all-zero chunks (sparse free space). Every byte is at
///      the same filesystem transaction boundary — no COW race, no temporal
///      incoherence.
///   3. Compute CIDv1 (raw codec, sha2-256 multihash, base32lower) for
///      each non-zero chunk.
///   4. Compare against stored manifest: push only genuinely changed chunks
///      (content-addressed dedup across all VMs sharing an image), and those
///      that the BlockStore VM has lost.
///   5. POST each new block to the local BlockStore VM HTTP API (POST /blocks).
///   6. Update the in-memory + on-disk manifest state.
///   7. POST updated manifest to the orchestrator.
///   8. MergeOverlayAsync — merges the new overlay back into disk.qcow2
///      (block-commit) and deletes the overlay file. disk.qcow2
///      is now the live disk again, self-contained, with all guest writes
///      from the cycle window incorporated.
///
/// Phase J — blockdev-snapshot-sync (correct coherence model):
///   Replaces drive-backup (Phase H/I). drive-backup's COW model reads
///   clusters sequentially over tens of seconds unfrozen; coupled ext4
///   metadata structures captured at different wall-clock moments produce
///   temporal incoherence. Observed on msi-1867: journal transactions 9331
///   and 9332 absent, dozens of directory entries pointing to "deleted/unused"
///   inodes, VM unbootable (EXT4-fs error at initramfs pivot). This failure
///   is structural to drive-backup and cannot be fixed within that model.
///
///   blockdev-snapshot-sync fixes coherence by construction: no data movement
///   at snapshot time, guest frozen for one QMP round-trip only, original disk
///   file immutable as of the exact freeze moment.
///
///   The dirty bitmap (Phase D+1) is removed. Incremental tracking is already
///   provided by ScanChunksAsync's CID diff against state.Chunks — only chunks
///   whose content changed since the last cycle are pushed. The bitmap was a
///   second, redundant mechanism for the same purpose.
///
///   Storage cost: during the lazysync window (~30–60 s), two files exist:
///   disk.qcow2 (frozen snapshot, read by daemon) and newOverlayPath (new live
///   overlay, receiving guest writes). Peak = 2× current disk size. Steady
///   state = 1× after MergeOverlayAsync completes. This is the honest
///   price of correct coherence.
///
/// A VM that is moving to another node is copied like the others, also with a
/// ReplicationFactor of 0. Once it is shut down, its disk is read once more, in place and
/// without a snapshot: that last version is what the new node builds the disk from.
///
/// State persisted per VM: {VmStoragePath}/{vmId}/lazysync.json
/// </summary>
public class LazysyncDaemon : BackgroundService
{
    private static readonly TimeSpan CycleInterval = TimeSpan.FromMinutes(5);
    private static readonly TimeSpan StartupDelay = TimeSpan.FromMinutes(5);
    // A moving VM is down between its shutdown and the last version, so that isn't left to
    // the next cycle.
    private static readonly TimeSpan MovingInterval = TimeSpan.FromSeconds(10);
    private const int BlockSizeBytes = 1024 * 1024; // 1 MB
    private const int BlockSizeKb = 1024;

    // One is enough: VMs are synced one after another.
    internal string FrozenDiskSocket { get; init; } = "/run/decloud/lazysync-disk.sock";

    // No per-cycle block cap is applied during seeding.
    //
    // Design rationale:
    //   The receiver side uses a fixed worker pool (GossipSubFetchWorkers=4, FetchQueueSize=2000)
    //   that absorbs any burst without goroutine explosion or block loss. A 1.2 GB overlay
    //   (~1200 blocks) generates ~1200 GossipSub announcements over ~60 seconds — the receiver
    //   queue drains them at 4×parallel, completing in ~25 minutes vs ~65 minutes with a cap.
    //
    // Scale note:
    //   Bitswap load on the source is bounded by ReplicationFactor (max 5), not node count.
    //   XOR threshold filtering ensures only the RF closest nodes pull blocks — the other
    //   N-RF nodes in the network receive GossipSub messages but do not fetch.
    //   Worst case: 5 receivers × 4 workers = 20 concurrent bitswap readers on the source.
    //   This is acceptable at current RF constraints (max RF=5).
    //
    //   If RF is raised significantly (e.g. RF=50+) or overlay sizes grow to 100+ GB,
    //   reinstate a rate-limiter here — not a block count cap but a token bucket or
    //   configurable BlockPushDelayMs between PushBlocksAsync iterations to keep the
    //   pipeline continuous without saturating the source node's uplink.

    private readonly LibvirtVmManager _vmManager;
    private readonly ICommandExecutor _executor;
    private readonly IOrchestratorClient _orchestratorClient;
    private readonly LibvirtVmManagerOptions _vmOptions;
    private readonly IQmpClient _qmpClient;
    private readonly IObligationStateService _obligationState;
    private readonly HttpClient _blockstoreClient;
    private readonly ILogger<LazysyncDaemon> _logger;
    private HashSet<string> _moving = []; // as the block store was told last

    public LazysyncDaemon(
        LibvirtVmManager vmManager,
        ICommandExecutor executor,
        IOrchestratorClient orchestratorClient,
        IOptions<LibvirtVmManagerOptions> vmOptions,
        IQmpClient qmpClient,
        IObligationStateService obligationState,
        HttpClient blockstoreClient,
        ILogger<LazysyncDaemon> logger)
    {
        _vmManager = vmManager;
        _executor = executor;
        _orchestratorClient = orchestratorClient;
        _vmOptions = vmOptions.Value;
        _qmpClient = qmpClient;
        _obligationState = obligationState;
        _blockstoreClient = blockstoreClient;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("LazysyncDaemon started — first cycle in {Delay}", StartupDelay);
        var next = DateTime.UtcNow + StartupDelay;

        while (!stoppingToken.IsCancellationRequested)
        {
            var due = DateTime.UtcNow >= next;
            try
            {
                if (due || _moving.Count > 0 || _orchestratorClient.MovingVmIds is { Count: > 0 })
                    await RunCycleAsync(onlyMoving: !due, stoppingToken);
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { break; }
            catch (Exception ex) { _logger.LogError(ex, "LazysyncDaemon cycle failed"); }

            if (due) next = DateTime.UtcNow + CycleInterval;
            await Task.Delay(MovingInterval, stoppingToken);
        }

        _logger.LogInformation("LazysyncDaemon stopped");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Cycle
    // ═══════════════════════════════════════════════════════════════════════

    /// <param name="onlyMoving">Between the cycles: only what a moving VM is waiting for.</param>
    private async Task RunCycleAsync(bool onlyMoving, CancellationToken ct)
    {
        // Lazysync is replication and nothing else (Decision 18). With no local
        // BlockStore VM there is nowhere to push, so the cycle has no work —
        // skip before anything is frozen or snapshotted for a push that cannot
        // happen. This also makes SyncVmAsync's non-nullable blockstoreAddr
        // parameter honest again.
        var blockstoreAddr = await FindBlockstoreApiAsync(ct);
        if (blockstoreAddr == null)
        {
            _logger.LogDebug("LazysyncDaemon: no local BlockStore VM — skipping cycle");
            return;
        }
        _blockstoreClient.DefaultRequestHeaders.Authorization = await _obligationState.GetBlockStoreKeyAsync(ct);

        await NoteMovingAsync(blockstoreAddr, ct);
        var storeConfirms = await ReportConfirmationsAsync(blockstoreAddr, ct);

        var vms = _vmManager.GetAllVms()
            .Where(v => (v.Status == VmStatus.Running || v.Status == VmStatus.Stopped && _moving.Contains(v.VmId)) &&
                        (!onlyMoving || _moving.Contains(v.VmId)) && // Replication-only enrolment: a VM with nothing to
                        // replicate has no reason to be in this cycle.
                        // Containers have no qcow2 overlay to snapshot — always
                        // true, now stated rather than assumed.
                        v.Spec.Role == VmRole.General &&
                        (v.Spec.ReplicationFactor > 0 || _moving.Contains(v.VmId)) &&
                        v.Spec.DeploymentMode != DeploymentMode.Container &&
                        // A held VM must not be replicated. It is force-stopped on hold,
                        // so it normally drops out of GetRunningVms() anyway — but the
                        // stop lags the hold flag by one command round-trip, and we must
                        // not push (nor, for a content hold, keep spreading) its blocks in
                        // that window. Explicit guard — does not rely on the stop landing.
                        !v.ComplianceHold &&
                        // Wait for cloud-init + guest agent.
                        (v.IsFullyReady || v.Status == VmStatus.Stopped))
            .ToList();

        if (vms.Count == 0) return;

        if (!onlyMoving) _logger.LogInformation("LazysyncDaemon: syncing {Count} VM(s)", vms.Count);

        foreach (var vm in vms)
        {
            if (ct.IsCancellationRequested) break;
            var stopped = vm.Status == VmStatus.Stopped;
            using var round = _vmManager.BeginCopyRound(vm.VmId, ct, stopped);
            if (round == null) continue;
            try
            {
                if (stopped) await SyncStoppedVmAsync(vm, blockstoreAddr, round.Token);
                else await SyncVmAsync(vm, blockstoreAddr, storeConfirms, onlyMoving, round.Token);
            }
            catch (Exception) when (round.Token.IsCancellationRequested)
            {
                _logger.LogInformation(
                    "VM {VmId}: copy round ended early, the VM or the agent is being stopped", vm.VmId);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Lazysync failed for VM {VmId} — skipping", vm.VmId);
            }
        }
    }

    /// <summary>
    /// Has the block store ask who keeps which VM as soon as one is to move, or no longer is.
    /// A VM without copies has some only while it moves: afterwards the stores delete them, so
    /// the next move has to begin with all blocks again.
    /// </summary>
    private async Task NoteMovingAsync(string blockstoreAddr, CancellationToken ct)
    {
        if (_orchestratorClient.MovingVmIds is not { } moving) return; // not heard from it yet
        foreach (var vm in _vmManager.GetAllVms())
            if (vm.Spec.ReplicationFactor == 0 && !moving.Contains(vm.VmId) && File.Exists(StatePath(vm.VmId)))
                File.Delete(StatePath(vm.VmId));

        if (moving.SetEquals(_moving)) return;
        // One of an earlier release doesn't know this, and asks by itself every ten minutes.
        using var response = await _blockstoreClient.PostAsync($"{blockstoreAddr}/guests/refresh", null, ct);
        _moving = [.. moving];
    }

    /// <summary>
    /// Passes on what the block store knows about confirmed copies: of the VMs on this node,
    /// and of those it keeps copies of. After an outage the orchestrator so learns, from every
    /// node that holds a copy, which version a lost VM can be rebuilt from. The confirmations
    /// are signed by the block stores, so this node can't change them.
    /// </summary>
    /// <returns>Whether the block store confirms copies: one of an earlier release doesn't.</returns>
    internal async Task<bool> ReportConfirmationsAsync(string blockstoreAddr, CancellationToken ct)
    {
        var storeConfirms = false;
        try
        {
            using var response = await _blockstoreClient.GetAsync($"{blockstoreAddr}/confirmations", ct);
            if (!response.IsSuccessStatusCode)
            {
                _logger.LogDebug("The block store has no confirmations: HTTP {Status}", (int)response.StatusCode);
                return false; // an earlier release
            }
            storeConfirms = true;

            var confirmations = await response.Content.ReadAsByteArrayAsync(ct);
            foreach (var cid in await _orchestratorClient.ReportConfirmationsAsync(confirmations, ct))
            {
                // This store may have just lost one of them. That must not hold up the others.
                using var list = await _blockstoreClient.GetAsync($"{blockstoreAddr}/blocks/{Uri.EscapeDataString(cid)}", ct);
                if (list.IsSuccessStatusCode)
                    await _orchestratorClient.SendBlockListAsync(await list.Content.ReadAsByteArrayAsync(ct), ct);
            }
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            _logger.LogWarning("Confirmed copies not reported, the next round tries again: {Error}", ex.Message);
        }
        return storeConfirms;
    }

    /// <summary>
    /// Whether other stores are still copying the last version. Only the newest version gets
    /// copied and confirmed, so over a slow line one every few minutes would mean that none is
    /// ever complete. A lost VM can be rebuilt from an older complete copy, but not from a
    /// newer one with a block missing.
    /// </summary>
    internal async Task<bool> IsStillBeingCopiedAsync(string blockstoreAddr, string vmId, int version, CancellationToken ct)
    {
        try
        {
            using var response = await _blockstoreClient.GetAsync($"{blockstoreAddr}/owners/{Uri.EscapeDataString(vmId)}", ct);
            if (!response.IsSuccessStatusCode) return false;
            var known = await response.Content.ReadFromJsonAsync<StoredVm>(ct);
            // Another version here: the store wasn't told about the last one, only a new one helps.
            if (known is not { Hosting: true, Cids: { Count: > 0 } blocks } || known.Version != version) return false;

            if (known.Confirmation?.Statement is { } statement &&
                JsonSerializer.Deserialize<ConfirmedCopies>(statement, WebJson)!.Version >= version)
                return false;

            // A version of which this store lost a block may never be completed.
            return (await LostBlocksAsync(blockstoreAddr, blocks, ct)).Count == 0;
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            _logger.LogWarning("VM {VmId}: the block store didn't say how far the copies are: {Error}", vmId, ex.Message);
            return false;
        }
    }

    /// <summary>Those of <paramref name="blocks"/> that the block store doesn't have.</summary>
    private async Task<HashSet<string>> LostBlocksAsync(string blockstoreAddr, ICollection<string> blocks, CancellationToken ct)
    {
        if (blocks.Count == 0) return [];
        using var response = await _blockstoreClient.PostAsJsonAsync($"{blockstoreAddr}/blocks/has", new { cids = blocks }, ct);
        response.EnsureSuccessStatusCode();
        var held = await response.Content.ReadFromJsonAsync<HeldBlocks>(ct);
        return blocks.Except(held!.Present).ToHashSet();
    }

    // What this needs of the block store's answers.
    private static readonly JsonSerializerOptions WebJson = new(JsonSerializerDefaults.Web);
    private record StoredVm(bool Hosting, int Version, List<string>? Cids, SignedCopies? Confirmation);
    private record SignedCopies(byte[] Statement);
    private record ConfirmedCopies(int Version);
    private record HeldBlocks(List<string> Present);

    // ═══════════════════════════════════════════════════════════════════════
    // Per-VM sync
    // ═══════════════════════════════════════════════════════════════════════

    /// <param name="onlyFirst">Whether to do nothing if the VM has a version already.</param>
    private async Task SyncVmAsync(
        VmInstance vm, string blockstoreAddr, bool storeConfirms, bool onlyFirst, CancellationToken ct)
    {
        var diskPath = Path.Combine(_vmOptions.VmStoragePath, vm.VmId, "disk.qcow2");
        if (!File.Exists(diskPath))
        {
            _logger.LogDebug("VM {VmId}: no disk.qcow2 found at {Path}", vm.VmId, diskPath);
            return;
        }

        var state = await LoadStateAsync(vm.VmId);
        await ReportAgainAsync(vm, state, blockstoreAddr, ct);
        if (onlyFirst && state.Version > 0) return;

        // Use VM's storage directory. NodeAgent pre-creates the file here;
        // AppArmor access is granted per-VM via GrantScratchAppArmorAsync.
        // /tmp/ is blocked by the per-VM AppArmor confinement regardless.
        // Phase J: the new overlay receives all guest writes during lazysync.
        // disk.qcow2 (the original) becomes the frozen coherent snapshot we read.
        var newOverlayPath = Path.Combine(_vmOptions.VmStoragePath, vm.VmId,
            $"lazysync-overlay-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}.qcow2");

        // An agent that was killed in the middle of a round left the VM on its overlay.
        if (await MergeBackAsync(vm.VmId, diskPath) is { } leftover)
            _logger.LogWarning("VM {VmId}: merged {Overlay}, left by an interrupted round", vm.VmId, leftover);

        // Version 0: none was sent yet, or the orchestrator asked for all blocks again.
        if (storeConfirms && state.Version > 0 && await IsStillBeingCopiedAsync(blockstoreAddr, vm.VmId, state.Version, ct))
        {
            _logger.LogInformation(
                "VM {VmId}: v{Version} is still being copied, no new version this round", vm.VmId, state.Version);
            return;
        }

        string? newOverlayNode = null;
        var overlayMerged = false;

        try
        {
            // ── Step 1: Coherent snapshot via blockdev-snapshot-sync ──────────────
            var driveNode = await TryGetDriveNodeAsync(vm.VmId, ct);
            if (driveNode == null)
            {
                _logger.LogWarning(
                    "VM {VmId}: QMP drive node unavailable — skipping cycle, will retry next interval",
                    vm.VmId);
                return;
            }

            // Create the overlay WITHOUT a backing-file header entry.
            // The backing relationship is wired in QEMU's block graph by
            // blockdev-snapshot — it must not be in the qcow2 header because
            // blockdev-add would try to open disk.qcow2 as a backing file,
            // which fails: QEMU already holds an exclusive write lock on it.
            var virtualSize = await GetDiskVirtualSizeAsync(diskPath, ct);
            var createResult = await _executor.ExecuteAsync(
                "qemu-img",
                $"create -f qcow2 \"{newOverlayPath}\" {virtualSize}",
                TimeSpan.FromSeconds(30), ct);
            if (!createResult.Success)
                throw new InvalidOperationException(
                    $"qemu-img create overlay failed for VM {vm.VmId}: {createResult.StandardError}");

            File.SetUnixFileMode(newOverlayPath,
                UnixFileMode.UserRead | UnixFileMode.UserWrite);

            var chownResult = await _executor.ExecuteAsync(
                "chown", $"libvirt-qemu:libvirt-qemu \"{newOverlayPath}\"",
                TimeSpan.FromSeconds(5), ct);
            if (!chownResult.Success)
                throw new InvalidOperationException(
                    $"chown libvirt-qemu failed for {newOverlayPath}: {chownResult.StandardError}");

            await _qmpClient.GrantScratchAppArmorAsync(vm.VmId, newOverlayPath, ct);

            // Freeze → snapshot → thaw. Total freeze duration: one QMP round-trip.
            // After this call, disk.qcow2 is immutable — QEMU will never write to
            // it again until MergeOverlayAsync merges newOverlayPath back.
            newOverlayNode = await RunUnderGuestFreezeAsync(vm.VmId,
                () => _qmpClient.CreateSnapshotAsync(vm.VmId, driveNode, newOverlayPath, ct),
                ct);

            _logger.LogInformation(
                "VM {VmId}: snapshot taken — disk.qcow2 frozen, writes redirected to overlay node={Node}",
                vm.VmId, newOverlayNode);

            // Steps 2-6. disk.qcow2 does not change until the merge, so it is read where it is.
            if (await MakeVersionAsync(vm, diskPath, state, blockstoreAddr, evenIfSame: false, ct) is not { } version)
            {
                _logger.LogDebug("VM {VmId}: no changed chunks this cycle", vm.VmId);
                return;
            }

            // Step 7: Merge overlay back into disk.qcow2, delete overlay file.
            // After this call: disk.qcow2 is self-contained and writable by QEMU.
            await MergeBackAsync(vm.VmId, diskPath);
            overlayMerged = true;

            await KeepVersionAsync(vm, state, version, blockstoreAddr, ct);
        }
        finally
        {
            // Single-exit invariant: any cycle that took a snapshot must merge
            // the overlay back, or the guest keeps writing to an orphan overlay
            // while disk.qcow2 stays frozen. Covers the "no changed chunks"
            // early return and every exception path.
            if (!overlayMerged)
            {
                try
                {
                    var merged = await MergeBackAsync(vm.VmId, diskPath);
                    if (newOverlayNode == null)
                    {
                        // QEMU never got it, or has left it again.
                        await _qmpClient.RevokeScratchAppArmorAsync(vm.VmId, newOverlayPath, CancellationToken.None);
                        File.Delete(newOverlayPath);
                    }
                    else if (merged == null)
                        _logger.LogError(
                            "VM {VmId}: the VM was stopped during the round — what it wrote in that time is " +
                            "only in {Overlay}", vm.VmId, newOverlayPath);
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex,
                        "VM {VmId}: merge failed — the VM still writes to {Overlay}, the next round tries again",
                        vm.VmId, newOverlayPath);
                }
            }
        }
    }

    /// <summary>
    /// Makes the last version of a moving VM: its disk as it is now that it is shut down. Once
    /// for each shutdown, also if nothing changed, so that it can be told from earlier ones.
    /// </summary>
    internal async Task SyncStoppedVmAsync(VmInstance vm, string blockstoreAddr, CancellationToken ct)
    {
        var diskPath = Path.Combine(_vmOptions.VmStoragePath, vm.VmId, "disk.qcow2");
        var state = await LoadStateAsync(vm.VmId);
        await ReportAgainAsync(vm, state, blockstoreAddr, ct);
        var written = File.GetLastWriteTimeUtc(diskPath);
        if (state.StoppedDiskWrittenAt != written)
        {
            var version = await MakeVersionAsync(vm, diskPath, state, blockstoreAddr, evenIfSame: true, ct);
            if (!await KeepVersionAsync(vm, state, version!, blockstoreAddr, ct)) return; // the next round tries again
            state.StoppedDiskWrittenAt = written;
            await SaveStateAsync(vm.VmId, state);
        }
        // Until the orchestrator knows it, its number can still change.
        if (state.Reported) vm.StoppedVersion = state.Version;
    }

    /// <summary>
    /// Repeats a report that didn't reach the orchestrator. The next version may be long in
    /// coming, as it waits for the copies of this one, and the orchestrator can't follow those
    /// or let the VM move on from a version that it never heard of.
    /// </summary>
    internal async Task ReportAgainAsync(VmInstance vm, LazysyncState state, string blockstoreAddr, CancellationToken ct)
    {
        if (state.Version == 0 || state.Reported) return;

        var rootCid = ComputeRootCid(state.Chunks);
        var confirmedVersion = await RegisterVersionAsync(
            vm.VmId, state, rootCid, changedCids: [], // the whole list goes with it anyway
            isSeeding: false, vm.Spec.ReplicationFactor, ct);
        if (state.Reported) // maybe under another number, which the block store has to know too
        {
            await SaveStateAsync(vm.VmId, state);
            await TellBlockStoreAsync(vm, state, new NewVersion(rootCid, [], 0, false), confirmedVersion, blockstoreAddr);
        }
    }

    private record NewVersion(string RootCid, List<string> ChangedCids, int Zeroed, bool IsFirst);

    /// <summary>Steps 2-6. Returns null if the disk is the same as in the last version.</summary>
    private async Task<NewVersion?> MakeVersionAsync(
        VmInstance vm, string diskPath, LazysyncState state, string blockstoreAddr, bool evenIfSame, CancellationToken ct)
    {
        List<(long Offset, string Cid)> changedChunks;
        List<long> zeroedChunks;
        long totalBytes;
        var isSeeding = state.Version == 0;

        // Nobody else could send them: without this, no later version would ever be complete.
        var lost = await LostBlocksAsync(blockstoreAddr, state.Chunks.Values.Distinct().ToList(), ct);
        if (lost.Count > 0)
            _logger.LogWarning(
                "VM {VmId}: the block store lost {Count} block(s), they are sent again", vm.VmId, lost.Count);

        using (var disk = await FrozenDisk.OpenAsync(diskPath, FrozenDiskSocket, ct))
        {
            // ── Step 2-4: Scan, compute CIDs, diff against manifest ────────────
            (changedChunks, zeroedChunks, totalBytes) = await ScanChunksAsync(disk, state, lost, ct);

            if (!evenIfSame && changedChunks.Count == 0 && zeroedChunks.Count == 0) return null;

            // Step 5: Push new blocks to BlockStore
            // All changed blocks are pushed in a single cycle — no cap applied.
            // The receiver's worker pool handles the burst safely. See class-level
            // comment on SeedingMaxBlocksPerCycle for full rationale.
            await PushBlocksAsync(vm.VmId, disk, changedChunks, blockstoreAddr, state.Version + 1, ct);
        }

        // Step 6: Update state
        foreach (var (offset, cid) in changedChunks)
            state.Chunks[offset] = cid;
        foreach (var offset in zeroedChunks)
            state.Chunks.Remove(offset);
        state.Version++;
        state.TotalBytes = totalBytes;
        state.LastSyncAt = DateTime.UtcNow;

        return new NewVersion(
            ComputeRootCid(state.Chunks), changedChunks.Select(c => c.Cid).ToList(), zeroedChunks.Count, isSeeding);
    }

    /// <summary>
    /// Steps 8 and 9. Returns whether the block store knows the version now.
    /// </summary>
    private async Task<bool> KeepVersionAsync(
        VmInstance vm, LazysyncState state, NewVersion version, string blockstoreAddr, CancellationToken ct)
    {
        // Step 8: Persist state and report the version to the orchestrator. Its list can take
        // minutes on a slow line, so the VM's disk is whole again by now, and an agent that
        // stops reports it when it is back.
        state.Reported = false;
        await SaveStateAsync(vm.VmId, state);
        var confirmed = await RegisterVersionAsync(
            vm.VmId, state, version.RootCid, version.ChangedCids,
            version.IsFirst, vm.Spec.ReplicationFactor, ct);
        await SaveStateAsync(vm.VmId, state);
        return await TellBlockStoreAsync(vm, state, version, confirmed, blockstoreAddr);
    }

    /// <summary>Not cut off when the agent stops.</summary>
    private async Task<bool> TellBlockStoreAsync(
        VmInstance vm, LazysyncState state, NewVersion version, int? confirmed, string blockstoreAddr)
    {
        // Step 9: Tell the local block store which blocks this version uses. Only from
        // this can the stores know what to copy and which blocks are outdated.
        // Not cut off when the agent stops: without this list the stores take the blocks
        // that are new in this version for outdated ones.
        // To the store, 0 copies means that nobody said: a moving VM without copies has one.
        var known = await NotifyBlockstoreManifestAsync(
            blockstoreAddr, vm.VmId, version.RootCid, state, confirmed, state.TotalBytes,
            Math.Max(1, vm.Spec.ReplicationFactor), CancellationToken.None);

        _logger.LogInformation(
            "VM {VmId}: lazysync v{Version} — {Changed} changed, {Zeroed} now zero / {Total} chunks, {Bytes} bytes",
            vm.VmId, state.Version, version.ChangedCids.Count, version.Zeroed, state.Chunks.Count, state.TotalBytes);
        return known;
    }

    /// <summary>Never cut off when the agent stops: the VM would stay on the overlay.</summary>
    private async Task<string?> MergeBackAsync(string vmId, string diskPath)
    {
        var merged = await _qmpClient.MergeOverlayAsync(vmId, diskPath, CancellationToken.None);
        if (merged != null) // not before: the VM needs the access while it writes there
            await _qmpClient.RevokeScratchAppArmorAsync(vmId, merged, CancellationToken.None);
        return merged;
    }

    private async Task<bool> NotifyBlockstoreManifestAsync(
        string blockstoreAddr,
        string vmId,
        string rootCid,
        LazysyncState state,
        int? confirmedVersion,
        long totalBytes,
        int replicationFactor,
        CancellationToken ct)
    {
        try
        {
            var payload = new
            {
                vmId,
                rootCid,
                version = state.Version,
                blockCount = state.Chunks.Count,
                blockSizeKb = BlockSizeKb,
                totalBytes,
                resourceType = "VMOverlay",
                resourceId = vmId,
                chunkCids = state.Chunks.Values.Distinct().ToList(),
                allBlocks = true, // earlier versions of this agent sent only the changed ones
                // Where on the disk each block belongs. The store keeps it with the copies, so
                // a disk can be rebuilt from them alone.
                chunkMap = state.Chunks,
                // Null when the orchestrator didn't say: the store then deletes nothing.
                confirmedVersion,
                replicationFactor
            };

            var json = System.Text.Json.JsonSerializer.Serialize(payload);
            var content = new System.Net.Http.StringContent(
                json, System.Text.Encoding.UTF8, "application/json");

            var response = await _blockstoreClient.PostAsync(
                $"{blockstoreAddr}/manifests", content, ct);

            if (!response.IsSuccessStatusCode)
                _logger.LogWarning(
                    "VM {VmId}: blockstore manifest notify returned {Status}",
                    vmId, response.StatusCode);
            return response.IsSuccessStatusCode;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VM {VmId}: blockstore manifest notify failed", vmId);
            return false;
        }
    }

    /// <summary>
    /// Report the new version to the orchestrator. A VM rebuilt on this node starts
    /// counting at 1 here, while the orchestrator still holds the number the previous
    /// node reached and ignores anything not above it. Continue from that number, or
    /// this VM's new copies would go unnoticed until the count catches up.
    /// Returns the version a lost VM would be rebuilt from, null if unknown.
    /// </summary>
    internal async Task<int?> RegisterVersionAsync(
        string vmId, LazysyncState state, string rootCid, List<string> changedCids,
        bool isSeeding, int replicationFactor, CancellationToken ct)
    {
        Task<ManifestReceipt?> Report() => _orchestratorClient.RegisterManifestAsync(
            vmId, rootCid, state.Version, changedCids, state.Chunks.Count, BlockSizeKb,
            state.TotalBytes, isSeeding, replicationFactor, state.Chunks, ct);

        var receipt = await Report();
        if (receipt?.Version > state.Version)
        {
            _logger.LogInformation(
                "VM {VmId}: orchestrator already holds v{Known}, continuing from there instead of v{Version}",
                vmId, receipt.Version, state.Version);
            state.Version = receipt.Version + 1;
            receipt = await Report();
        }
        state.Reported = receipt != null;
        return receipt?.ConfirmedVersion;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Chunk scan + CID computation
    // ═══════════════════════════════════════════════════════════════════════

    /// <returns>
    /// Changed: blocks with new content. Zeroed: blocks that had content at the last sync and
    /// are all zeros now. A block that is not in the list is zeros on a rebuilt disk, so these
    /// must leave it, or a rebuild would bring their old content back.
    /// </returns>
    internal static async Task<(List<(long Offset, string Cid)> Changed, List<long> Zeroed, long TotalBytes)>
        ScanChunksAsync(FrozenDisk disk, LazysyncState state, HashSet<string> lost, CancellationToken ct)
    {
        var changed = new List<(long Offset, string Cid)>();
        var zeroed = new List<long>();
        long totalBytes = 0;
        var buf = new byte[BlockSizeBytes];

        long offset = 0;
        while (offset < disk.Length)
        {
            var read = (int)Math.Min(BlockSizeBytes, disk.Length - offset);
            await disk.ReadAsync(offset, buf.AsMemory(0, read), ct);

            // Skip all-zero chunks — unallocated / sparse free space.
            // Base image clusters that the guest hasn't read or written through
            // are dereferenced by qemu's block layer into either real bytes
            // (then they get CIDs and replicate) or zeros (then they're skipped
            // here, same as a hole in a fresh-deploy overlay).
            if (IsAllZero(buf, read))
            {
                if (state.Chunks.ContainsKey(offset)) zeroed.Add(offset);
                offset += read;
                continue;
            }

            totalBytes += read;
            var cid = ComputeCidV1(buf.AsSpan(0, read));

            // Only include if the CID actually changed (content-addressed dedup), or if the
            // block store lost the block.
            if (!state.Chunks.TryGetValue(offset, out var existing) || existing != cid || lost.Contains(cid))
                changed.Add((offset, cid));

            offset += read;
        }

        return (changed, zeroed, totalBytes);
    }

    private static bool IsAllZero(byte[] buf, int count) =>
        !buf.AsSpan(0, count).ContainsAnyExcept((byte)0);

    // ═══════════════════════════════════════════════════════════════════════
    // CIDv1 computation (raw codec, sha2-256, base32lower multibase)
    // CIDv1 binary: [0x01 version][0x55 raw codec][multihash]
    // multihash:    [0x12 sha2-256][0x20 = 32 bytes][sha256 digest]
    // ═══════════════════════════════════════════════════════════════════════

    internal static string ComputeCidV1(ReadOnlySpan<byte> data)
    {
        Span<byte> hash = stackalloc byte[32];
        SHA256.HashData(data, hash);

        // Build CID bytes: version(1) + codec(0x55) + multihash(0x12, 0x20, hash)
        var cid = new byte[36];
        cid[0] = 0x01; cid[1] = 0x55; // version + raw codec
        cid[2] = 0x12; cid[3] = 0x20; // sha2-256 code + length
        hash.CopyTo(cid.AsSpan(4));

        return "b" + ToBase32Lower(cid);
    }

    private static string ComputeRootCid(Dictionary<long, string> chunks)
    {
        // Root CID = CIDv1 of the sorted concatenated chunk CIDs (manifest fingerprint)
        var sorted = chunks.OrderBy(kv => kv.Key).Select(kv => kv.Value);
        var payload = Encoding.UTF8.GetBytes(string.Join("\n", sorted));
        return ComputeCidV1(payload);
    }

    private static readonly char[] Base32Alphabet = "abcdefghijklmnopqrstuvwxyz234567".ToCharArray();

    private static string ToBase32Lower(byte[] data)
    {
        var sb = new StringBuilder();
        int buf = 0, bitsLeft = 0;
        foreach (var b in data)
        {
            buf = (buf << 8) | b;
            bitsLeft += 8;
            while (bitsLeft >= 5)
            {
                bitsLeft -= 5;
                sb.Append(Base32Alphabet[(buf >> bitsLeft) & 0x1F]);
            }
        }
        if (bitsLeft > 0)
            sb.Append(Base32Alphabet[(buf << (5 - bitsLeft)) & 0x1F]);
        return sb.ToString();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Block push to local BlockStore VM
    // ═══════════════════════════════════════════════════════════════════════

    internal async Task PushBlocksAsync(
        string vmId, 
        FrozenDisk disk,
        List<(long Offset, string Cid)> changedChunks,
        string blockstoreAddr, 
        int manifestVersion, 
        CancellationToken ct)
    {
        var buf = new byte[BlockSizeBytes];

        foreach (var (offset, cid) in changedChunks)
        {
            var read = (int)Math.Min(BlockSizeBytes, disk.Length - offset);
            await disk.ReadAsync(offset, buf.AsMemory(0, read), ct);

            var content = new ByteArrayContent(buf, 0, read);
            content.Headers.ContentType =
                new System.Net.Http.Headers.MediaTypeHeaderValue("application/octet-stream");

            var url = $"{blockstoreAddr}/blocks?cid={Uri.EscapeDataString(cid)}&owner={Uri.EscapeDataString(vmId)}&manifestVersion={manifestVersion}";
            var response = await _blockstoreClient.PostAsync(url, content, ct);

            if (!response.IsSuccessStatusCode)
            {
                // End the cycle: a version must not name a block that no store has. The
                // state is not saved, so the next cycle pushes the changed blocks again.
                var err = await response.Content.ReadAsStringAsync(ct);
                throw new InvalidOperationException(
                    $"Block store refused block {cid[..16]}: HTTP {(int)response.StatusCode} {err.Trim()}");
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // BlockStore VM discovery
    // ═══════════════════════════════════════════════════════════════════════

    private async Task<string?> FindBlockstoreApiAsync(CancellationToken ct)
    {
        var vms = _vmManager.GetRunningVms();
        var blockstoreVm = vms.FirstOrDefault(v => v.Spec.Role == VmRole.BlockStore);
        if (blockstoreVm == null || string.IsNullOrEmpty(blockstoreVm.Spec.IpAddress))
            return null;

        // BlockStore VM API port: 5090 (BlockStoreVmSpec.ApiPort)
        return $"http://{blockstoreVm.Spec.IpAddress}:5090";
    }

    private async Task<long> GetDiskVirtualSizeAsync(string diskPath, CancellationToken ct)
    {
        var result = await _executor.ExecuteAsync(
            "qemu-img", $"info --force-share --output=json \"{diskPath}\"",
            TimeSpan.FromSeconds(30), ct);

        if (!result.Success)
            throw new Exception($"qemu-img info failed for {diskPath}: {result.StandardError}");

        using var doc = JsonDocument.Parse(result.StandardOutput);
        return doc.RootElement.GetProperty("virtual-size").GetInt64();
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Application-consistent capture via guest agent fsfreeze
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Execute <paramref name="captureBody"/> inside a guest-fsfreeze /
    /// guest-fsthaw bracket and return its result. Callers pass the minimal
    /// operation that must happen while the guest is quiesced — in Phase H,
    /// that's the QMP Start call which creates a drive-backup job and fixes
    /// its copy-on-write snapshot point. The actual copy runs unfrozen in
    /// the background, awaited via WaitForBackupJobAsync.
    ///
    /// Bounded freeze duration: the bracket holds for one QMP round-trip
    /// (sub-millisecond on the same host) regardless of VM disk size or
    /// backup data volume. Pre-Phase-H the body was the full backup copy,
    /// which scaled with delta size and did not bound the guest write-pause.
    ///
    /// Best-effort: if the guest agent is unreachable or freeze fails,
    /// runs <paramref name="captureBody"/> without freeze (crash-consistent
    /// fallback — equivalent to pre-D+2 behaviour). Logs a warning so
    /// repeated agent failures are visible.
    ///
    /// Thaw runs in a finally block. If the body throws, the guest is still
    /// thawed before the exception propagates. If thaw itself fails after a
    /// successful freeze, that's a logged-but-non-fatal condition — the host
    /// can't unfreeze a guest agent that has stopped responding mid-capture,
    /// but the guest's own fsfreeze-timeout (libvirt's domfsfreeze adds one
    /// by default; we rely on it) will auto-thaw after a bounded interval.
    ///
    /// Why we bother:
    ///   crash-consistent capture sees torn writes — file metadata says the
    ///   file is N bytes long but the last extents may be zero-padded because
    ///   the guest's page cache hadn't flushed when the qcow2 was sampled.
    ///   This was observed on a migrated VM whose libnetplan.cpython-311.pyc
    ///   had a valid header and a tail of zeros, causing cloud-init's
    ///   init-local to throw ValueError: bad marshal data on the target.
    /// </summary>
    internal async Task<T> RunUnderGuestFreezeAsync<T>(
        string vmId, Func<Task<T>> captureBody, CancellationToken ct)
    {
        // Cheap precheck — skip the whole dance if the agent isn't responding.
        // Avoids a 30s timeout per cycle for VMs without qemu-guest-agent.
        var agentOk = await _qmpClient.GuestAgentPingAsync(vmId, ct);
        if (!agentOk)
        {
            _logger.LogWarning(
                "VM {VmId}: guest agent unresponsive — capturing crash-consistent " +
                "(application-level data may be torn until agent recovers)",
                vmId);
            return await captureBody();
        }

        var mayBeFrozen = false;
        try
        {
            try
            {
                // Also when the answer never comes: the guest may still have frozen, and
                // nothing but a thaw lets it write again. Thawing is harmless otherwise.
                mayBeFrozen = true;
                var count = await _qmpClient.FsFreezeAsync(vmId, ct);
                if (count == 0)
                    _logger.LogWarning(
                        "VM {VmId}: fsfreeze returned 0 filesystems — proceeding without freeze",
                        vmId);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex,
                    "VM {VmId}: fsfreeze failed — capturing crash-consistent", vmId);
            }

            // The body is awaited inside the try; its result is held while the
            // finally runs (thaw), then returned. Exceptions from the body
            // propagate after the finally, still leaving the guest thawed.
            return await captureBody();
        }
        finally
        {
            if (mayBeFrozen)
            {
                try
                {
                    await _qmpClient.FsThawAsync(vmId, CancellationToken.None);
                }
                catch (Exception ex)
                {
                    // Cannot rethrow from finally without masking the body's exception.
                    _logger.LogError(ex,
                        "VM {VmId}: fsthaw failed — the guest may be unable to write", vmId);
                }
            }
        }
    }

    /// <summary>
    /// Returns the QEMU block node name for a VM's primary disk, or null if
    /// QMP is unavailable (VM starting, stopped, or not a KVM guest).
    /// Failure is non-fatal — caller falls back to full export.
    /// </summary>
    private async Task<string?> TryGetDriveNodeAsync(string vmId, CancellationToken ct)
    {
        try
        {
            return await _qmpClient.GetPrimaryDriveNodeAsync(vmId, ct);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "VM {VmId}: QMP GetPrimaryDriveNode failed", vmId);
            return null;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // State persistence
    // ═══════════════════════════════════════════════════════════════════════

    // Read from disk every cycle: ReseedVm deletes the file to start over, which a
    // copy kept in memory would silently undo.
    private async Task<LazysyncState> LoadStateAsync(string vmId)
    {
        var path = StatePath(vmId);
        if (File.Exists(path))
        {
            try
            {
                var json = await File.ReadAllTextAsync(path);
                var state = JsonSerializer.Deserialize<LazysyncState>(json, JsonOptions.Wire);
                if (state != null) return state;
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "VM {VmId}: corrupt lazysync state — starting fresh", vmId);
            }
        }

        return new LazysyncState();
    }

    private async Task SaveStateAsync(string vmId, LazysyncState state)
    {
        var path = StatePath(vmId);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await File.WriteAllTextAsync(path,
            JsonSerializer.Serialize(state, JsonOptions.Wire));
    }

    private string StatePath(string vmId) =>
        Path.Combine(_vmOptions.VmStoragePath, vmId, "lazysync.json");
}

// ════════════════════════════════════════════════════════════════════════════
// State model
// ════════════════════════════════════════════════════════════════════════════

public class LazysyncState
{
    /// <summary>Monotonically increasing version. Matches ManifestRecord.Version on orchestrator.</summary>
    public int Version { get; set; } = 0;

    /// <summary>Whether the orchestrator has this version.</summary>
    public bool Reported { get; set; }

    /// <summary>Total disk bytes in the last sync (for billing estimate).</summary>
    public long TotalBytes { get; set; }

    /// <summary>Chunk map: virtual disk offset (bytes) → CIDv1 string.</summary>
    public Dictionary<long, string> Chunks { get; set; } = new();

    /// <summary>When the last successful sync completed.</summary>
    public DateTime LastSyncAt { get; set; } = DateTime.MinValue;

    /// <summary>
    /// When the disk was last written, if this version was made after the VM was shut down.
    /// Once the VM runs again, the disk is newer.
    /// </summary>
    public DateTime? StoppedDiskWrittenAt { get; set; }
}