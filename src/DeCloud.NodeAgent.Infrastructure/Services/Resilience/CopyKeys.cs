using System.Security.Cryptography;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Json;
using DeCloud.Shared.Utils;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// The key that this node encrypts a VM's copies with, kept next to the VM's disk:
/// {VmStoragePath}/{vmId}/copy-key.json. This node can read that disk anyway.
///
/// It is replaced when
///   - the VM was to move and is still here: the other node may have been given it, and must
///     not be able to read what is written from now on;
///   - it has to be locked for someone else, as when the owner signs for the first time or the
///     orchestrator has a new key. Then the blocks that are there have to be encrypted again.
/// A node that a VM came to has no such file yet, so it makes its own.
/// </summary>
public sealed class CopyKeys(IOrchestratorClient orchestrator)
{
    /// <param name="Cipher">Null: the orchestrator doesn't want copies encrypted.</param>
    /// <param name="LockedFor">
    /// Changes with those who can open the copies. Blocks from before then have to be replaced.
    /// </param>
    public sealed record Current(CopyCipher? Cipher, string? LockedFor, CopyReaders Readers);

    private sealed record KeyFile(byte[] Key, LockedCopyKey Locked, CopyLocks LockedFor, bool MayBeKnown);

    /// <summary>
    /// Throws if the orchestrator doesn't say who may open the copies, and there is no key yet:
    /// better no new copies than readable ones.
    /// </summary>
    public async Task<Current> ForAsync(string vmId, string vmFolder, bool moving, CancellationToken ct)
    {
        var path = Path.Combine(vmFolder, "copy-key.json");
        var file = File.Exists(path)
            ? JsonSerializer.Deserialize<KeyFile>(await File.ReadAllTextAsync(path, ct), JsonOptions.Wire)
            : null;

        CopyLocks? wanted;
        try { wanted = await orchestrator.GetCopyLocksAsync(vmId, ct); }
        catch (Exception) when (file != null && !ct.IsCancellationRequested) { wanted = file.LockedFor; }
        wanted ??= file?.LockedFor; // once encrypted, always encrypted
        if (wanted == null) return new(null, null, CopyReaders.Holders);

        if (file == null || NameOf(file.LockedFor) != NameOf(wanted) || file.MayBeKnown && !moving)
        {
            var key = RandomNumberGenerator.GetBytes(CopyKeyLock.KeyBytes);
            file = new KeyFile(key, new LockedCopyKey(
                CopyKeyLock.IdOf(key),
                CopyKeyLock.Lock(key, wanted.Orchestrator, vmId),
                wanted.Owner is { } owner ? CopyKeyLock.Lock(key, owner, vmId) : null), wanted, moving);
            await SaveAsync(path, file, ct);
        }
        else if (moving && !file.MayBeKnown)
        {
            file = file with { MayBeKnown = true };
            await SaveAsync(path, file, ct);
        }
        return new(new CopyCipher(file.Key, file.Locked), NameOf(wanted),
            file.Locked.Owner == null ? CopyReaders.Orchestrator : CopyReaders.OrchestratorAndOwner);
    }

    public static string NameOf(CopyLocks locks) =>
        Convert.ToHexString(SHA256.HashData([.. locks.Orchestrator, .. locks.Owner ?? []]));

    // In one step: a key that was lost halfway would leave blocks behind that nobody can use.
    private static async Task SaveAsync(string path, KeyFile file, CancellationToken ct)
    {
        await using (var stream = new FileStream(path + ".new", new FileStreamOptions
        {
            Mode = FileMode.Create, Access = FileAccess.Write,
            UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite,
        }))
            await JsonSerializer.SerializeAsync(stream, file, JsonOptions.Wire, ct);
        File.Move(path + ".new", path, overwrite: true);
    }
}
