using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// IQmpClient implementation via 'virsh qemu-monitor-command'.
/// Consistent with the existing virsh pattern used in VmReadinessMonitor
/// and EphemeralSshKeyService — no raw Unix socket management required.
/// </summary>
public class QmpClient : IQmpClient
{
    private readonly ICommandExecutor _executor;
    private readonly ILogger<QmpClient> _logger;

    public QmpClient(ICommandExecutor executor, ILogger<QmpClient> logger)
    {
        _executor = executor;
        _logger = logger;
    }

    /// <summary>
    /// One argument that arrives at the program unchanged. In a command line .NET takes backslashes as
    /// they are, except in front of a quote. JSON has some elsewhere: "+" is sent as "\u002B".
    /// </summary>
    private static string Quoted(string json) => $"\"{Regex.Replace(json, "(\\\\*)\"", "$1$1\\\"")}\"";

    public async Task<JsonElement> SendAsync(
        string vmId, string execute, object? arguments = null, CancellationToken ct = default)
    {
        var json = arguments == null
            ? $"{{\"execute\":\"{execute}\"}}"
            : $"{{\"execute\":\"{execute}\",\"arguments\":{JsonSerializer.Serialize(arguments)}}}";

        var args = $"qemu-monitor-command {vmId} --pretty {Quoted(json)}";

        var result = await _executor.ExecuteAsync("virsh", args, TimeSpan.FromSeconds(10), ct);
        if (!result.Success)
            throw new InvalidOperationException(
                $"QMP {execute} failed for VM {vmId}: {result.StandardError}");

        using var doc = JsonDocument.Parse(result.StandardOutput.Trim());
        // virsh --pretty wraps the QMP response in {"return": ...}
        // Detect QMP-level error and surface as exception so callers can handle it.
        if (doc.RootElement.TryGetProperty("error", out var err))
        {
            var desc = err.TryGetProperty("desc", out var d) ? d.GetString() : "unknown";
            throw new InvalidOperationException(
                $"QMP {execute} error for VM {vmId}: {desc}");
        }
        if (doc.RootElement.TryGetProperty("return", out var ret))
            return ret.Clone();

        return doc.RootElement.Clone();
    }

    public Task<string?> GetPrimaryDriveNodeAsync(string vmId, CancellationToken ct = default) =>
        GetDriveNodeAsync(vmId, 0, ct);

    public async Task<string?> GetDriveNodeAsync(string vmId, int index, CancellationToken ct = default)
    {
        try
        {
            var ret = await SendAsync(vmId, "query-block", ct: ct);
            // QEMU 8.2.2 / libvirt: the top-level "device" field is always empty.
            // Identify the disk by its place in the VM: "qdev" holds the alias that
            // libvirt gives a virtio disk (0 is vda in our domain XML).
            // Do not look at backing_file_depth: a freshly deployed disk sits on a
            // base image (1), a disk rebuilt from its blocks stands alone (0).
            // Return inserted.node-name (e.g. "libvirt-2-format") — the block node
            // identifier accepted by blockdev-snapshot's "node" argument.
            // The "file" field is not used — after blockdev-add + blockdev-snapshot
            // it becomes a JSON blob string, not a plain path.
            foreach (var dev in ret.EnumerateArray())
            {
                if (!dev.TryGetProperty("inserted", out var ins)) continue;
                if (!dev.TryGetProperty("qdev", out var qdev)) continue;
                if (qdev.GetString()?.Contains($"/virtio-disk{index}/") != true) continue;
                if (ins.TryGetProperty("node-name", out var nodeName))
                {
                    var name = nodeName.GetString();
                    if (!string.IsNullOrEmpty(name))
                    {
                        _logger.LogDebug(
                            "VM {VmId}: disk {Index} node={Node}", vmId, index, name);
                        return name;
                    }
                }
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "query-block failed for VM {VmId}", vmId);
        }
        return null;
    }

    public async Task<string> CreateSnapshotAsync(
        string vmId, string driveNode, string snapshotPath, CancellationToken ct = default)
    {
        // Phase J: blockdev-snapshot-sync atomically redirects the VM's write
        // path to a new qcow2 at snapshotPath, making the current disk immutable
        // at this exact point in time.
        //
        // Why this is coherent and drive-backup is not:
        //   drive-backup installs a COW snapshot point at job creation but then
        //   reads clusters sequentially over tens of seconds, unfrozen. Clusters
        //   are individually correct at T=0 but coupled ext4 metadata structures
        //   (journal, inode bitmap, inode table) are read at different wall-clock
        //   moments, producing temporal incoherence. Observed on msi-1867:
        //   journal transactions 9331 and 9332 absent from capture, dozens of
        //   directory entries pointing to "deleted/unused" inodes, VM unbootable.
        //
        //   blockdev-snapshot-sync performs no data movement. The snapshot IS the
        //   original disk file, frozen at the moment of the QMP call. The guest
        //   is frozen for one QMP round-trip; no writes can occur; every byte in
        //   the original file is at the same filesystem transaction boundary.
        //
        // Caller must hold guest-fsfreeze across this call.
        // snapshotPath must be pre-created and AppArmor-granted before this call.
        //
        // The return value is the QEMU block node name of the new live overlay
        // (auto-generated by QEMU). MergeOverlayAsync merges it back afterwards.
        // Node name for the new overlay — unique per VM, short (under QEMU's
        // 31-char node-name limit), identifiable in query-named-block-nodes output.
        var newNodeName = OverlayNode(vmId);

        // QEMU 8.2.2 (libvirt-managed): blockdev-snapshot-sync does not accept
        // the libvirt node-name as a device identifier, and the top-level device
        // field is empty. The correct sequence is:
        //   1. blockdev-add: register the pre-created qcow2 as a named block node
        //   2. blockdev-snapshot: atomically redirect writes from the disk node
        //      to the new overlay node
        // Both tested and confirmed working on QEMU 8.2.2 / libvirt.
        // The overlay file must be chown'd to libvirt-qemu before blockdev-add.
        await SendAsync(vmId, "blockdev-add", new Dictionary<string, object>
        {
            ["driver"] = "qcow2",
            ["node-name"] = newNodeName,
            ["file"] = new Dictionary<string, object>
            {
                ["driver"] = "file",
                ["filename"] = snapshotPath,
            },
        }, ct);

        await SendAsync(vmId, "blockdev-snapshot", new Dictionary<string, object>
        {
            ["node"] = driveNode,       // libvirt-2-format — disk's block node name
            ["overlay"] = newNodeName,  // ls-ov-{vmId[..8]} — just registered above
        }, ct);

        _logger.LogDebug(
            "VM {VmId}: snapshot created via blockdev-add + blockdev-snapshot, " +
            "overlay node={Node}", vmId, newNodeName);

        return newNodeName;
    }

    private static string OverlayNode(string vmId) => $"ls-ov-{vmId[..8]}";

    public async Task<string?> MergeOverlayAsync(string vmId, string diskPath, CancellationToken ct = default)
    {
        // After blockdev-snapshot, the block graph is:
        //   disk.qcow2 (e.g. libvirt-2-format; frozen)
        //     ← ls-ov-* (live, receives all guest writes)
        //
        // Every step looks at what QEMU has now, not at what this agent did before: the
        // merge may have been started by an agent that is gone, or by a command whose
        // answer never came.
        var overlayNode = OverlayNode(vmId);
        var nodes = (await SendAsync(vmId, "query-named-block-nodes",
            new Dictionary<string, object> { ["flat"] = true }, ct)).EnumerateArray().ToList();
        var overlay = nodes.FirstOrDefault(n => NodeName(n) == overlayNode);
        if (overlay.ValueKind == JsonValueKind.Undefined) return null;

        var overlayFile = Regex.Match(FileName(overlay), @"lazysync-overlay-\d+\.qcow2");
        if (!overlayFile.Success)
            throw new InvalidOperationException($"Overlay of VM {vmId} is not a lazysync file: {FileName(overlay)}");
        var overlayPath = Path.Combine(Path.GetDirectoryName(diskPath)!, overlayFile.Value);

        if (await IsLiveAsync(vmId, overlayNode, ct))
        {
            var jobId = $"ls-commit-{vmId[..8]}";
            if (await FindJobAsync(vmId, jobId, ct) == null)
            {
                // The file name can be a "json:{…}" text that has the path inside.
                var diskNode = nodes.Single(n => NodeName(n) != overlayNode
                    && n.GetProperty("drv").GetString() == "qcow2" && FileName(n).Contains(diskPath));
                await SendAsync(vmId, "block-commit", new Dictionary<string, object>
                {
                    ["device"] = overlayNode,
                    ["top-node"] = overlayNode,
                    ["base-node"] = NodeName(diskNode)!,
                    ["job-id"] = jobId,
                }, ct);
            }

            // Once everything is copied the job is "ready"; job-complete then makes
            // disk.qcow2 the live disk again, and the job disappears.
            var deadline = DateTime.UtcNow.AddMinutes(10);
            var completing = false;
            while (await FindJobAsync(vmId, jobId, ct) is { } job)
            {
                if (DateTime.UtcNow > deadline)
                    throw new TimeoutException($"block-commit job {jobId} timed out for VM {vmId}");
                if (!completing && job.TryGetProperty("ready", out var ready) && ready.GetBoolean())
                {
                    await SendAsync(vmId, "job-complete", new Dictionary<string, object> { ["id"] = jobId }, ct);
                    completing = true;
                }
                await Task.Delay(500, ct);
            }

            if (await IsLiveAsync(vmId, overlayNode, ct))
                throw new InvalidOperationException($"block-commit job {jobId} ended without a merge for VM {vmId}");
        }

        // QEMU refuses this while anything uses the node, so the file is free afterwards.
        await SendAsync(vmId, "blockdev-del",
            new Dictionary<string, object> { ["node-name"] = overlayNode }, ct);
        File.Delete(overlayPath);
        _logger.LogDebug("VM {VmId}: overlay merged, disk.qcow2 is the live disk again", vmId);
        return overlayPath;
    }

    private static string? NodeName(JsonElement node) => node.GetProperty("node-name").GetString();

    private static string FileName(JsonElement node) => node.GetProperty("image").GetProperty("filename").GetString() ?? "";

    private async Task<bool> IsLiveAsync(string vmId, string node, CancellationToken ct) =>
        (await GetPrimaryDriveNodeAsync(vmId, ct)
            ?? throw new InvalidOperationException($"QEMU did not say which disk VM {vmId} uses")) == node;

    private async Task<JsonElement?> FindJobAsync(string vmId, string jobId, CancellationToken ct)
    {
        foreach (var job in (await SendAsync(vmId, "query-block-jobs", ct: ct)).EnumerateArray())
            if (job.TryGetProperty("device", out var id) && id.GetString() == jobId)
                return job;
        return null;
    }

    /// <summary>
    /// AppArmor rule for a disk file QEMU opens for writing. "k" (file locking)
    /// is required: QEMU locks every writable image it opens, and without it
    /// blockdev-add fails with "Failed to lock byte 100". Same permissions
    /// libvirt itself grants to the VM's own disks.
    /// </summary>
    private static string ScratchRule(string path) => $"  \"{path}\" rwk,";

    public async Task GrantScratchAppArmorAsync(string vmId, string path, CancellationToken ct = default)
    {
        // libvirt generates /etc/apparmor.d/libvirt/libvirt-<uuid>.files at VM start
        // and updates it on disk attach/detach. We write the same rule format directly,
        // then reload the profile — no PCI slot required, scope remains per-VM.
        var filesProfile = $"/etc/apparmor.d/libvirt/libvirt-{vmId}.files";
        if (!File.Exists(filesProfile))
        {
            _logger.LogDebug("VM {VmId}: AppArmor .files profile not found — skipping grant", vmId);
            return; // AppArmor not active on this host
        }

        await File.AppendAllTextAsync(filesProfile, ScratchRule(path) + "\n", ct);

        var result = await _executor.ExecuteAsync(
            "apparmor_parser",
            $"-r /etc/apparmor.d/libvirt/libvirt-{vmId}",
            TimeSpan.FromSeconds(10), ct);

        if (!result.Success)
            throw new InvalidOperationException(
                $"apparmor_parser reload failed for VM {vmId}: {result.StandardError}");

        _logger.LogDebug("VM {VmId}: AppArmor scratch access granted ({Path})", vmId, path);
    }

    public async Task RevokeScratchAppArmorAsync(string vmId, string path, CancellationToken ct = default)
    {
        var filesProfile = $"/etc/apparmor.d/libvirt/libvirt-{vmId}.files";
        if (!File.Exists(filesProfile)) return;

        var rule = ScratchRule(path);
        var lines = await File.ReadAllLinesAsync(filesProfile, ct);
        var filtered = lines.Where(l => l.TrimEnd() != rule).ToArray();

        if (filtered.Length == lines.Length) return; // rule already absent — nothing to do

        await File.WriteAllLinesAsync(filesProfile, filtered, ct);

        var result = await _executor.ExecuteAsync(
            "apparmor_parser",
            $"-r /etc/apparmor.d/libvirt/libvirt-{vmId}",
            TimeSpan.FromSeconds(10), ct);

        if (!result.Success)
            _logger.LogWarning("VM {VmId}: apparmor_parser reload failed during revoke: {Err}",
                vmId, result.StandardError);
        else
            _logger.LogDebug("VM {VmId}: AppArmor scratch access revoked ({Path})", vmId, path);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Phase D+2: guest agent commands (qemu-agent-command, not qemu-monitor-command)
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Send a raw guest-agent command. Same escaping pattern as SendAsync
    /// but targets qemu-agent-command, which goes to the guest agent socket
    /// (vsock or virtio-serial) rather than the QMP monitor socket.
    /// </summary>
    private async Task<JsonElement> SendAgentAsync(
        string vmId, string execute, object? arguments = null,
        TimeSpan? timeout = null, CancellationToken ct = default)
    {
        var json = arguments == null
            ? $"{{\"execute\":\"{execute}\"}}"
            : $"{{\"execute\":\"{execute}\",\"arguments\":{JsonSerializer.Serialize(arguments)}}}";

        var args = $"qemu-agent-command {vmId} {Quoted(json)}";

        var result = await _executor.ExecuteAsync(
            "virsh", args, timeout ?? TimeSpan.FromSeconds(10), ct);

        if (!result.Success)
            throw new InvalidOperationException(
                $"Guest agent {execute} failed for VM {vmId}: {result.StandardError}");

        using var doc = JsonDocument.Parse(result.StandardOutput.Trim());
        if (doc.RootElement.TryGetProperty("error", out var err))
        {
            var desc = err.TryGetProperty("desc", out var d) ? d.GetString() : "unknown";
            throw new InvalidOperationException(
                $"Guest agent {execute} error for VM {vmId}: {desc}");
        }
        if (doc.RootElement.TryGetProperty("return", out var ret))
            return ret.Clone();

        return doc.RootElement.Clone();
    }

    public async Task<int> FsFreezeAsync(string vmId, CancellationToken ct = default)
    {
        // Generous timeout: freeze drives a sync inside the guest, which on a
        // VM under write pressure can take many seconds. 30s is the floor used
        // by libvirt's own virsh domfsfreeze when no override is given.
        var ret = await SendAgentAsync(
            vmId, "guest-fsfreeze-freeze",
            timeout: TimeSpan.FromSeconds(30), ct: ct);

        var count = ret.ValueKind == JsonValueKind.Number ? ret.GetInt32() : 0;
        _logger.LogDebug("VM {VmId}: froze {Count} filesystem(s)", vmId, count);
        return count;
    }

    public async Task<int> FsThawAsync(string vmId, CancellationToken ct = default)
    {
        var ret = await SendAgentAsync(
            vmId, "guest-fsfreeze-thaw",
            timeout: TimeSpan.FromSeconds(30), ct: ct);

        var count = ret.ValueKind == JsonValueKind.Number ? ret.GetInt32() : 0;
        _logger.LogDebug("VM {VmId}: thawed {Count} filesystem(s)", vmId, count);
        return count;
    }

    public async Task<(int ExitCode, string Output)> RunInGuestAsync(
        string vmId, string script, TimeSpan timeout, CancellationToken ct = default)
    {
        // Encoded: the script then passes every quoting on its way.
        var encoded = Convert.ToBase64String(Encoding.UTF8.GetBytes("exec 2>&1\n" + script));
        var started = await SendAgentAsync(vmId, "guest-exec", new Dictionary<string, object>
        {
            ["path"] = "/bin/sh",
            ["arg"] = new[] { "-c", $"echo {encoded} | base64 -d | sh" },
            ["capture-output"] = true,
        }, ct: ct);
        var pid = started.GetProperty("pid").GetInt64();

        for (var waited = Stopwatch.StartNew(); ;)
        {
            await Task.Delay(waited.Elapsed < TimeSpan.FromSeconds(5) ? 300 : 3000, ct);
            var status = await SendAgentAsync(vmId, "guest-exec-status", new { pid }, ct: ct);
            if (status.GetProperty("exited").GetBoolean())
                return (status.TryGetProperty("exitcode", out var code) ? code.GetInt32() : -1,
                    status.TryGetProperty("out-data", out var output)
                        ? Encoding.UTF8.GetString(Convert.FromBase64String(output.GetString() ?? "")) : "");
            if (waited.Elapsed > timeout)
                throw new TimeoutException($"A script in VM {vmId} was not done after {timeout}");
        }
    }

    public async Task<bool> GuestAgentPingAsync(string vmId, CancellationToken ct = default)
    {
        try
        {
            await SendAgentAsync(
                vmId, "guest-ping",
                timeout: TimeSpan.FromSeconds(2), ct: ct);
            return true;
        }
        catch
        {
            return false;
        }
    }
}