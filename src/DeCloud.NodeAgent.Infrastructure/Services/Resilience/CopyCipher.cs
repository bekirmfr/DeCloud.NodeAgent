using System.Security.Cryptography;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Utils;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// Encrypts the blocks of one VM's copies, so that nobody who only keeps them can read them.
///
/// The same content gives the same block: otherwise a block that is sent again would count as
/// changed. The nonce therefore comes from the content and a second key, so two different
/// contents never share one.
///
/// Every block says which key opens it and carries that key, locked for the orchestrator and
/// the VM's owner. So blocks of different keys can be mixed, as after a move, and nothing else
/// has to be kept with the copies.
///
/// Layout: magic (16) | key id (16) | lock of the orchestrator (113) | lock of the owner
/// (113, or all zeros) | nonce (12) | content | tag (16)
/// </summary>
public sealed class CopyCipher : IDisposable
{
    private static ReadOnlySpan<byte> Magic => [0x44, 0x43, 0x43, 0x4f, 0x50, 0x59, 0x00, 0x01, 0xd6, 0x1b, 0x8e, 0x73, 0xa9, 0x40, 0xf2, 0x5c];
    private const int IdBytes = 16, NonceBytes = 12, TagBytes = 16;
    private const int LocksAt = 16 + IdBytes;
    private const int NonceAt = LocksAt + 2 * CopyKeyLock.LockBytes;
    internal const int HeaderBytes = NonceAt + NonceBytes;

    private readonly AesGcm _aes;
    private readonly byte[] _nonceKey;
    private readonly byte[] _start; // of every block: all up to the nonce

    public CopyCipher(byte[] key, LockedCopyKey locks)
    {
        _aes = new AesGcm(BlockKey(key), TagBytes);
        _nonceKey = Derive(key, "decloud copy nonce v1"u8);
        _start = new byte[NonceAt];
        Magic.CopyTo(_start);
        locks.KeyId.CopyTo(_start, 16);
        locks.Orchestrator.CopyTo(_start, LocksAt);
        locks.Owner?.CopyTo(_start, LocksAt + CopyKeyLock.LockBytes);
    }

    public byte[] Encrypt(ReadOnlySpan<byte> content)
    {
        var block = new byte[HeaderBytes + content.Length + TagBytes];
        _start.CopyTo(block, 0);
        HMACSHA256.HashData(_nonceKey, content).AsSpan(0, NonceBytes).CopyTo(block.AsSpan(NonceAt));
        _aes.Encrypt(
            block.AsSpan(NonceAt, NonceBytes), content,
            block.AsSpan(HeaderBytes, content.Length), block.AsSpan(HeaderBytes + content.Length), block.AsSpan(0, NonceAt));
        return block;
    }

    /// <summary>The locked key of an encrypted block, null if the block isn't encrypted.</summary>
    public static LockedCopyKey? LocksOf(ReadOnlySpan<byte> block)
    {
        if (block.Length < HeaderBytes + TagBytes || !block.StartsWith(Magic)) return null;
        var owner = block.Slice(LocksAt + CopyKeyLock.LockBytes, CopyKeyLock.LockBytes);
        return new LockedCopyKey(
            block.Slice(16, IdBytes).ToArray(),
            block.Slice(LocksAt, CopyKeyLock.LockBytes).ToArray(),
            owner.ContainsAnyExcept((byte)0) ? owner.ToArray() : null);
    }

    /// <summary>Throws <see cref="CryptographicException"/> if the key or the block is wrong.</summary>
    public static byte[] Decrypt(ReadOnlySpan<byte> block, byte[] key)
    {
        using var aes = new AesGcm(BlockKey(key), TagBytes);
        var content = new byte[block.Length - HeaderBytes - TagBytes];
        aes.Decrypt(block.Slice(NonceAt, NonceBytes), block.Slice(HeaderBytes, content.Length), block[^TagBytes..], content, block[..NonceAt]);
        return content;
    }

    public void Dispose() => _aes.Dispose();

    private static byte[] BlockKey(byte[] key) => Derive(key, "decloud copy block v1"u8);

    private static byte[] Derive(byte[] key, ReadOnlySpan<byte> purpose)
    {
        var derived = new byte[32];
        HKDF.DeriveKey(HashAlgorithmName.SHA256, key, derived, default, purpose);
        return derived;
    }
}
