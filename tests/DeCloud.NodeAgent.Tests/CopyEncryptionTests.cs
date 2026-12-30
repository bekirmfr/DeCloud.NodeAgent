using System.Security.Cryptography;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Utils;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>The copies of a VM on other nodes can be read by nobody who only keeps them.</summary>
public sealed class CopyEncryptionTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("copy-keys-").FullName;
    private readonly ECDiffieHellman _orchestrator = ECDiffieHellman.Create(ECCurve.NamedCurves.nistP256);
    private readonly ECDiffieHellman _owner = ECDiffieHellman.Create(ECCurve.NamedCurves.nistP256);
    private readonly Mock<IOrchestratorClient> _client = new();
    private CopyLocks? _locks;

    public CopyEncryptionTests()
    {
        _locks = new(CopyKeyLock.PointOf(_orchestrator), CopyKeyLock.PointOf(_owner));
        _client.Setup(c => c.GetCopyLocksAsync("vm", It.IsAny<CancellationToken>())).ReturnsAsync(() => _locks);
    }

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private Task<CopyKeys.Current> KeyAsync(bool moving = false) =>
        new CopyKeys(_client.Object).ForAsync("vm", _folder, moving, default);

    private async Task<byte[]> BlockAsync(byte[] content, bool moving = false)
    {
        using var cipher = (await KeyAsync(moving)).Cipher!;
        return cipher.Encrypt(content);
    }

    private static byte[] IdOf(byte[] block) => CopyCipher.LocksOf(block)!.KeyId;

    [Fact]
    public async Task Block_OpensWithEitherLock_AndHidesItsContent()
    {
        var content = new byte[4096];
        "a customer's secret"u8.CopyTo(content.AsSpan(100));
        var block = await BlockAsync(content);

        Assert.Equal(-1, block.AsSpan().IndexOf("customer"u8));
        var locks = CopyCipher.LocksOf(block)!;
        Assert.Equal(content, CopyCipher.Decrypt(block, CopyKeyLock.Open(locks.Orchestrator, _orchestrator, "vm")));
        Assert.Equal(content, CopyCipher.Decrypt(block, CopyKeyLock.Open(locks.Owner!, _owner, "vm")));
    }

    [Fact]
    public async Task Readers_AreThoseWithALock()
    {
        Assert.Equal(CopyReaders.OrchestratorAndOwner, (await KeyAsync()).Readers);
        _locks = _locks! with { Owner = null };
        Assert.Equal(CopyReaders.Orchestrator, (await KeyAsync()).Readers);
    }

    [Fact]
    public async Task Readers_AreAllHolders_WhileNothingIsEncrypted()
    {
        _locks = null;
        Assert.Equal(CopyReaders.Holders, (await KeyAsync()).Readers);
    }

    /// <summary>A node must not get another VM's key by calling the lock one of its own VM.</summary>
    [Fact]
    public async Task Lock_OpensForItsReceiverAndVmOnly()
    {
        var locks = CopyCipher.LocksOf(await BlockAsync([1]))!;

        Assert.ThrowsAny<CryptographicException>(() => CopyKeyLock.Open(locks.Orchestrator, _orchestrator, "another vm"));
        Assert.ThrowsAny<CryptographicException>(() => CopyKeyLock.Open(locks.Orchestrator, _owner, "vm"));
    }

    [Fact]
    public async Task ChangedBlock_DoesNotOpen()
    {
        var block = await BlockAsync([1, 2, 3]);
        var key = CopyKeyLock.Open(CopyCipher.LocksOf(block)!.Orchestrator, _orchestrator, "vm");
        block[^20] ^= 1;

        Assert.ThrowsAny<CryptographicException>(() => CopyCipher.Decrypt(block, key));
    }

    [Fact]
    public async Task SameContent_GivesTheSameBlock_AlsoAfterARestart()
    {
        var first = await BlockAsync([1, 2, 3]);

        Assert.Equal(first, await BlockAsync([1, 2, 3]));
        Assert.NotEqual(first, await BlockAsync([1, 2, 4]));
        Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(Path.Combine(_folder, "copy-key.json")));
    }

    /// <summary>The other node may have the key, so it must not open what is written afterwards.</summary>
    [Fact]
    public async Task AfterAMoveThatFailed_ThereIsANewKey()
    {
        var before = IdOf(await BlockAsync([1]));

        Assert.Equal(before, IdOf(await BlockAsync([1], moving: true)));
        var after = IdOf(await BlockAsync([1]));

        Assert.NotEqual(before, after);
        Assert.Equal(after, IdOf(await BlockAsync([1])));
    }

    [Fact]
    public async Task OwnerWhoSignsLater_GetsALockOnEveryBlock()
    {
        _locks = _locks! with { Owner = null };
        var before = await KeyAsync();
        Assert.Null(CopyCipher.LocksOf(before.Cipher!.Encrypt([1]))!.Owner);

        _locks = _locks with { Owner = CopyKeyLock.PointOf(_owner) };
        var after = await KeyAsync();

        Assert.NotEqual(before.LockedFor, after.LockedFor);
        Assert.NotNull(CopyCipher.LocksOf(after.Cipher!.Encrypt([1]))!.Owner);
    }

    [Fact]
    public async Task WithoutAnAnswer_ThereAreNoReadableCopies()
    {
        _client.Setup(c => c.GetCopyLocksAsync("vm", It.IsAny<CancellationToken>())).ThrowsAsync(new HttpRequestException());
        await Assert.ThrowsAsync<HttpRequestException>(() => KeyAsync());

        _client.Setup(c => c.GetCopyLocksAsync("vm", It.IsAny<CancellationToken>())).ReturnsAsync(() => _locks);
        var id = IdOf(await BlockAsync([1]));
        _client.Setup(c => c.GetCopyLocksAsync("vm", It.IsAny<CancellationToken>())).ThrowsAsync(new HttpRequestException());
        Assert.Equal(id, IdOf(await BlockAsync([1])));
        _client.Setup(c => c.GetCopyLocksAsync("vm", It.IsAny<CancellationToken>())).ReturnsAsync((CopyLocks?)null);
        Assert.Equal(id, IdOf(await BlockAsync([1])));
    }

    /// <summary>An unchanged disk copies nothing, also not on the node that a VM came to.</summary>
    [Fact]
    public async Task Scan_FindsOnlyWhatChanged()
    {
        var path = Path.Combine(_folder, "disk.qcow2");
        FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "4M");
        FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", "-c", "write -P 6 1M 1M", path);
        var state = new LazysyncState();
        using var cipher = (await KeyAsync()).Cipher!;
        async Task<List<long>> ScanAsync(CopyCipher with, params string[] lost)
        {
            using var disk = await FrozenDisk.OpenAsync(path, Path.Combine(_folder, "disk.sock"), default);
            var prints = new Dictionary<long, string>();
            var (changed, _, _) = await LazysyncDaemon.ScanChunksAsync(disk, state, [.. lost], with, prints, default);
            foreach (var (offset, cid) in changed) state.Chunks[offset] = cid;
            state.Prints = prints;
            return changed.Select(c => c.Offset).ToList();
        }

        Assert.Equal([0L, 1 << 20], await ScanAsync(cipher));
        Assert.Empty(await ScanAsync(cipher));

        await KeyAsync(moving: true);
        using var next = (await KeyAsync()).Cipher!; // another key
        Assert.Empty(await ScanAsync(next));
        FrozenDiskTests.Run("qemu-io", "-c", "write -P 7 1M 1M", path);
        Assert.Equal([1L << 20], await ScanAsync(next));
        Assert.Equal([0L], await ScanAsync(next, state.Chunks[0]));
    }

    [Fact]
    public async Task Rebuild_WaitsForTheOwner_AndChecksTheKey()
    {
        var locks = CopyCipher.LocksOf(await BlockAsync([1]))!;
        var key = CopyKeyLock.Open(locks.Owner!, _owner, "vm");
        var answers = new Queue<CopyKey?>([null, null, new CopyKey(key, ByOwner: true)]);
        _client.Setup(c => c.OpenCopyKeyAsync("vm", It.IsAny<LockedCopyKey>(), It.IsAny<CancellationToken>())).ReturnsAsync(answers.Dequeue);
        var ring = new CopyKeyRing("vm", _client.Object, NullLogger.Instance) { AskEvery = TimeSpan.FromMilliseconds(1) };

        Assert.Null(await ring.OpenAsync(locks, default));
        Assert.Null(await ring.OpenAsync(locks, default)); // not asked for each block
        await ring.UntilOneOpensAsync(default);
        Assert.Equal(key, (await ring.OpenAsync(locks, default))!.Key);
        Assert.Empty(answers);

        answers.Enqueue(new CopyKey(new byte[32], ByOwner: true));
        ring = new CopyKeyRing("vm", _client.Object, NullLogger.Instance);
        await Assert.ThrowsAsync<CryptographicException>(() => ring.OpenAsync(locks, default));
    }
}
