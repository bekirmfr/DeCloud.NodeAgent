using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using System.Text.Json;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// Holds a running VM's disk still so that it can be read, while the VM keeps writing to an
/// overlay. Only within a <see cref="CopyRound"/>: a normal stop of the VM waits for that.
/// </summary>
public sealed class VmDiskFreezer(
    ICommandExecutor executor, IQmpClient qmpClient, IOptions<LibvirtVmManagerOptions> vmOptions, VmDiskLimits diskLimits, ILogger<VmDiskFreezer> logger)
{
    /// <summary>An agent that was killed in the middle of a round left the VM on its overlay.</summary>
    public async Task MergeLeftoverAsync(string vmId, string diskPath)
    {
        if (await MergeBackAsync(vmId, diskPath) is { } leftover)
            logger.LogWarning("VM {VmId}: merged {Overlay}, left by an interrupted round", vmId, leftover);
    }

    /// <summary>
    /// Runs <paramref name="read"/> while the disk doesn't change. False, without having run
    /// it, if QEMU can't be asked (the VM is just starting or stopping).
    /// Call <see cref="MergeLeftoverAsync"/> first: a VM can have only one overlay.
    /// </summary>
    public async Task<bool> WhileFrozenAsync(string vmId, string diskPath, Func<Task> read, CancellationToken ct)
    {
        // Use VM's storage directory. NodeAgent pre-creates the file here;
        // AppArmor access is granted per-VM via GrantScratchAppArmorAsync.
        // /tmp/ is blocked by the per-VM AppArmor confinement regardless.
        var newOverlayPath = Path.Combine(vmOptions.Value.VmStoragePath, vmId,
            $"lazysync-overlay-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}.qcow2");

        string? newOverlayNode = null;
        var overlayMerged = false;

        try
        {
            // ── Step 1: Coherent snapshot via blockdev-snapshot-sync ──────────────
            var driveNode = await TryGetDriveNodeAsync(vmId, ct);
            if (driveNode == null) return false;

            // Create the overlay WITHOUT a backing-file header entry.
            // The backing relationship is wired in QEMU's block graph by
            // blockdev-snapshot — it must not be in the qcow2 header because
            // blockdev-add would try to open disk.qcow2 as a backing file,
            // which fails: QEMU already holds an exclusive write lock on it.
            var virtualSize = await GetDiskVirtualSizeAsync(diskPath, ct);
            var createResult = await executor.ExecuteAsync(
                "qemu-img",
                $"create -f qcow2 \"{newOverlayPath}\" {virtualSize}",
                TimeSpan.FromSeconds(30), ct);
            if (!createResult.Success)
                throw new InvalidOperationException(
                    $"qemu-img create overlay failed for VM {vmId}: {createResult.StandardError}");

            File.SetUnixFileMode(newOverlayPath,
                UnixFileMode.UserRead | UnixFileMode.UserWrite);

            var chownResult = await executor.ExecuteAsync(
                "chown", $"libvirt-qemu:libvirt-qemu \"{newOverlayPath}\"",
                TimeSpan.FromSeconds(5), ct);
            if (!chownResult.Success)
                throw new InvalidOperationException(
                    $"chown libvirt-qemu failed for {newOverlayPath}: {chownResult.StandardError}");

            await qmpClient.GrantScratchAppArmorAsync(vmId, newOverlayPath, ct);

            // Freeze → snapshot → thaw. Total freeze duration: one QMP round-trip.
            // After this call, disk.qcow2 is immutable — QEMU will never write to
            // it again until MergeOverlayAsync merges newOverlayPath back.
            newOverlayNode = await diskLimits.WhileLiftedAsync(vmId, () => RunUnderGuestFreezeAsync(vmId,
                () => qmpClient.CreateSnapshotAsync(vmId, driveNode, newOverlayPath, ct),
                ct), ct);

            logger.LogInformation(
                "VM {VmId}: snapshot taken — disk.qcow2 frozen, writes redirected to overlay node={Node}",
                vmId, newOverlayNode);

            await read();

            // After this call: disk.qcow2 is self-contained and writable by QEMU.
            await MergeBackAsync(vmId, diskPath);
            overlayMerged = true;
            return true;
        }
        finally
        {
            // Single-exit invariant: any cycle that took a snapshot must merge
            // the overlay back, or the guest keeps writing to an orphan overlay
            // while disk.qcow2 stays frozen. Covers every exception path.
            if (!overlayMerged)
            {
                try
                {
                    var merged = await MergeBackAsync(vmId, diskPath);
                    if (newOverlayNode == null)
                    {
                        // QEMU never got it, or has left it again.
                        await qmpClient.RevokeScratchAppArmorAsync(vmId, newOverlayPath, CancellationToken.None);
                        File.Delete(newOverlayPath);
                    }
                    else if (merged == null)
                        logger.LogError(
                            "VM {VmId}: the VM was stopped during the round — what it wrote in that time is " +
                            "only in {Overlay}", vmId, newOverlayPath);
                }
                catch (Exception ex)
                {
                    logger.LogError(ex,
                        "VM {VmId}: merge failed — the VM still writes to {Overlay}, the next round tries again",
                        vmId, newOverlayPath);
                }
            }
        }
    }

    /// <summary>Never cut off when the agent stops: the VM would stay on the overlay.</summary>
    private async Task<string?> MergeBackAsync(string vmId, string diskPath)
    {
        var merged = await qmpClient.MergeOverlayAsync(vmId, diskPath, CancellationToken.None);
        if (merged != null) // not before: the VM needs the access while it writes there
            await qmpClient.RevokeScratchAppArmorAsync(vmId, merged, CancellationToken.None);
        return merged;
    }

    private async Task<long> GetDiskVirtualSizeAsync(string diskPath, CancellationToken ct)
    {
        var result = await executor.ExecuteAsync(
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
        var agentOk = await qmpClient.GuestAgentPingAsync(vmId, ct);
        if (!agentOk)
        {
            logger.LogWarning(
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
                var count = await qmpClient.FsFreezeAsync(vmId, ct);
                if (count == 0)
                    logger.LogWarning(
                        "VM {VmId}: fsfreeze returned 0 filesystems — proceeding without freeze",
                        vmId);
            }
            catch (Exception ex)
            {
                logger.LogWarning(ex,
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
                    await qmpClient.FsThawAsync(vmId, CancellationToken.None);
                }
                catch (Exception ex)
                {
                    // Cannot rethrow from finally without masking the body's exception.
                    logger.LogError(ex,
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
            return await qmpClient.GetPrimaryDriveNodeAsync(vmId, ct);
        }
        catch (Exception ex)
        {
            logger.LogDebug(ex, "VM {VmId}: QMP GetPrimaryDriveNode failed", vmId);
            return null;
        }
    }
}
