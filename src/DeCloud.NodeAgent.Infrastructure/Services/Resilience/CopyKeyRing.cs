using System.Security.Cryptography;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Utils;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// The keys that a VM's disk is rebuilt with. After a move there can be several. Each is opened
/// once, by the orchestrator, or by the VM's owner if it can't.
/// </summary>
internal sealed class CopyKeyRing(string vmId, IOrchestratorClient orchestrator, ILogger logger)
{
    private readonly Dictionary<string, CopyKey> _open = [];
    private readonly Dictionary<string, LockedCopyKey> _waiting = [];

    internal TimeSpan AskEvery { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>Null if it can't be said; the blocks are then sent again once it can.</summary>
    public async Task<CopyLocks?> LockedForAsync(CancellationToken ct)
    {
        try { return await orchestrator.GetCopyLocksAsync(vmId, ct); }
        catch (HttpRequestException ex)
        {
            logger.LogWarning("VM {VmId}: not known who the copies are to be locked for: {Error}", vmId, ex.Message);
            return null;
        }
    }

    /// <summary>Null if it has to wait.</summary>
    public async Task<CopyKey?> OpenAsync(LockedCopyKey locked, CancellationToken ct)
    {
        var id = Convert.ToHexString(locked.KeyId);
        if (_open.TryGetValue(id, out var known)) return known;
        if (!_waiting.TryAdd(id, locked)) return null;
        return await AskAsync(id, locked, ct);
    }

    public async Task UntilOneOpensAsync(CancellationToken ct)
    {
        logger.LogInformation("VM {VmId}: the disk is built as soon as the copies are opened", vmId);
        while (true)
        {
            await Task.Delay(AskEvery, ct);
            foreach (var (id, locked) in _waiting.ToList())
                if (await AskAsync(id, locked, ct) != null) return;
        }
    }

    private async Task<CopyKey?> AskAsync(string id, LockedCopyKey locked, CancellationToken ct)
    {
        CopyKey? key;
        try { key = await orchestrator.OpenCopyKeyAsync(vmId, locked, ct); }
        catch (HttpRequestException ex) // it may just be restarting
        {
            logger.LogWarning("VM {VmId}: the key of the copies was not opened, asking again: {Error}", vmId, ex.Message);
            return null;
        }
        if (key == null) return null;
        if (!CopyKeyLock.IdOf(key.Key).AsSpan().SequenceEqual(locked.KeyId))
            throw new CryptographicException($"The copies of VM {vmId} were opened with a wrong key");
        _waiting.Remove(id);
        return _open[id] = key;
    }
}
