using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Infrastructure.Services.Snapshots;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using DeCloud.Shared.Utils;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// Taking a snapshot of a VM's disk and going back to it. The disks and qemu-img are real;
/// libvirt is played by <see cref="Run"/>, the block store by <see cref="Store"/>.
/// </summary>
[Collection("Port 5090")]
public sealed class SnapshotTests : IAsyncLifetime
{
    private const string VmId = "aac16611-0000-0000-0000-000000000000";
    private const string SnapshotId = "5aa90000-0000-0000-0000-000000000001";
    private readonly string _storage = Directory.CreateTempSubdirectory("snapshots-").FullName;
    private readonly ECDiffieHellman _key = ECDiffieHellman.Create(ECCurve.NamedCurves.nistP256);
    private readonly Store _store = new();
    private readonly Mock<IOrchestratorClient> _orchestrator = new();
    private readonly Mock<IResourceDiscoveryService> _host = new();
    private bool _starts = true;
    private VmRepository _repository = null!;
    private LibvirtVmManager _vms = null!;
    private SnapshotMaker _maker = null!;
    private VmInstance _vm = null!;

    private string Disk => Path.Combine(_storage, VmId, "disk.qcow2");

    public async Task InitializeAsync()
    {
        Directory.CreateDirectory(Path.Combine(_storage, VmId));
        FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", Disk, "8M");
        Write("write -P 5 0 1M", "write -P 6 1M 1M", "write -P 5 3M 1M");

        var commands = new Mock<ICommandExecutor>();
        commands.Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string arguments, CancellationToken _) => Run(arguments));
        commands.Setup(c => c.ExecuteAsync("qemu-img", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string program, string arguments, TimeSpan _, CancellationToken _) =>
            {
                FrozenDiskTests.Run("bash", "-c", $"{program} {arguments}");
                return new CommandResult();
            });
        _orchestrator.Setup(o => o.GetCopyLocksAsync(VmId, It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CopyLocks(CopyKeyLock.PointOf(_key), null));
        _orchestrator.Setup(o => o.OpenCopyKeyAsync(VmId, It.IsAny<LockedCopyKey>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, LockedCopyKey locked, CancellationToken _) =>
                new CopyKey(CopyKeyLock.Open(locked.Orchestrator, _key, VmId), ByOwner: false));
        _host.Setup(h => h.GetFreeDiskBytes(It.IsAny<string>())).Returns(1L << 40);

        _repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        await _repository.SaveVmAsync(new VmInstance
        {
            VmId = VmId, Status = VmStatus.Stopped, Spec = new VmSpec { Id = VmId, Name = "vm", DiskBytes = 8 << 20 }
        });
        await _repository.SaveVmAsync(new VmInstance
        {
            VmId = "store", Status = VmStatus.Running,
            Spec = new VmSpec { Id = "store", Name = "store", Role = VmRole.BlockStore, IpAddress = "127.0.0.1" }
        });
        var options = Options.Create(new LibvirtVmManagerOptions
        {
            VmStoragePath = _storage, ImageCachePath = Path.Combine(_storage, "images"), ReconcileOnStartup = false,
        });
        _vms = new LibvirtVmManager(
            commands.Object, Mock.Of<IImageManager>(), Mock.Of<ICloudInitCleaner>(), options,
            _repository, Mock.Of<INodeStateService>(s => s.IsFullyInitialized), Mock.Of<IObligationStateService>(), new Lazy<IOrchestratorClient>(() => _orchestrator.Object),
            new GpuProxyService(commands.Object, _host.Object, NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 16),
            NullLogger<LibvirtVmManager>.Instance);
        await _vms.InitializeAsync();
        _vm = _vms.GetAllVms().Single(v => v.VmId == VmId);
        _maker = new SnapshotMaker(
            _vms, new VmDiskFreezer(commands.Object, Mock.Of<IQmpClient>(), options, VmDiskLimitsTests.Limits(_storage, 16), NullLogger<VmDiskFreezer>.Instance),
            new CopyKeys(_orchestrator.Object), _orchestrator.Object, Mock.Of<IObligationStateService>(), _host.Object, options)
        {
            SocketPath = Path.Combine(_storage, "disk.sock")
        };
    }

    public Task DisposeAsync()
    {
        _store.Dispose();
        _repository.Dispose();
        SqliteConnection.ClearAllPools();
        Directory.Delete(_storage, recursive: true);
        return Task.CompletedTask;
    }

    private void Write(params string[] commands) =>
        FrozenDiskTests.Run("qemu-io", [.. commands.SelectMany(c => new[] { "-c", c }), Disk]);

    private void AssertDisk(params string[] reads) => // "-P" makes qemu-io fail if the content is another
        FrozenDiskTests.Run("bash", "-c",
            $"! qemu-io {string.Join(" ", reads.Select(r => $"-c '{r}'"))} '{Disk}' | grep -q 'verification failed'");

    private CommandResult Run(string arguments) => arguments switch
    {
        _ when arguments.StartsWith("domstate") => new() { StandardOutput = "shut off\n" },
        _ when arguments.StartsWith("dumpxml") => new()
        {
            StandardOutput = $"<domain><devices><disk type='file' device='disk'><source file='{Disk}'/></disk></devices></domain>"
        },
        _ when arguments.StartsWith("start") && !_starts => new() { ExitCode = 1, StandardError = "no" },
        _ => new()
    };

    private async Task<SnapshotSource> TakeAsync()
    {
        var work = await _maker.TakeAsync(_vm, SnapshotId, _ => { }, default);
        Assert.Equal(SnapshotWorkState.Ready, work.State);
        return new SnapshotSource { Id = SnapshotId, Lists = work.Lists! };
    }

    [Fact]
    public async Task VmGoesBackToASnapshot()
    {
        var reports = new List<SnapshotWork>();
        var taken = await _maker.TakeAsync(_vm, SnapshotId, reports.Add, default);

        Assert.Equal((2, 2, CopyReaders.Orchestrator), (taken.BlocksDone, taken.BlocksTotal, taken.Readers)); // one is there twice
        Assert.Equal([0, 1, 2], reports.Select(r => r.BlocksDone));
        Assert.All(_store.Blocks.Where(b => !taken.Lists!.Contains(b.Key)), b => Assert.NotNull(CopyCipher.LocksOf(b.Value)));

        Write("write -P 9 0 1M", "write -P 9 5M 1M");
        await _maker.BuildDiskAsync(_vm, new SnapshotSource { Id = SnapshotId, Lists = taken.Lists! }, reports.Add, default);
        Assert.Equal((3, 3), (reports[^1].BlocksDone, reports[^1].BlocksTotal));
        AssertDisk("read -P 9 0 1M"); // it is only next to it so far
        var started = await _vms.StartVmFromSnapshotAsync(VmId, SnapshotId);

        Assert.True(started.Success, started.ErrorMessage);
        AssertDisk("read -P 5 0 1M", "read -P 6 1M 1M", "read -P 0 2M 1M", "read -P 5 3M 1M", "read -P 0 4M 4M");
        Assert.Equal(["disk.qcow2"], Directory.GetFiles(Path.Combine(_storage, VmId), "disk*").Select(Path.GetFileName));
    }

    [Fact]
    public async Task NewVm_ReportsHowMuchOfItsDiskIsThere()
    {
        const string newId = "bbc16611-0000-0000-0000-000000000000";
        _orchestrator.Setup(o => o.OpenCopyKeyAsync(newId, It.IsAny<LockedCopyKey>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, LockedCopyKey locked, CancellationToken _) =>
                new CopyKey(CopyKeyLock.Open(locked.Orchestrator, _key, VmId), ByOwner: false));
        var source = await TakeAsync();
        DiskBuildReport? Report() => _vms.GetAllVms().SingleOrDefault(v => v.VmId == newId)?.DiskBuild;
        var seen = new List<DiskBuildReport?>();
        _store.Asked = () => // for the list, and for each of the two blocks
        {
            if (seen.Count == 2) SpinWait.SpinUntil(() => Report() is { Done: > 0 }, TimeSpan.FromSeconds(10));
            seen.Add(Report());
        };

        var made = await _vms.CreateVmAsync(new VmSpec { Id = newId, Name = "new", DiskBytes = 8 << 20, Snapshot = source });

        Assert.True(seen.Count > 0, made.ErrorMessage);
        Assert.Equal([null, new(0, 3)], seen[..2]);
        Assert.InRange(seen[2]!.Done, 1, 2); // either block can come first, and one is there twice
        Assert.Null(Report());
    }

    [Fact]
    public async Task SecondSnapshot_SendsOnlyWhatIsNew()
    {
        await TakeAsync();
        Write("write -P 7 2M 1M");
        _store.Sent = 0;
        await TakeAsync();
        Assert.Equal(1, _store.Sent);
    }

    [Fact]
    public async Task VmThatDoesNotStart_KeepsItsDisk()
    {
        var source = await TakeAsync();
        Write("write -P 9 0 1M");
        await _maker.BuildDiskAsync(_vm, source, _ => { }, default);

        _starts = false;
        Assert.False((await _vms.StartVmFromSnapshotAsync(VmId, SnapshotId)).Success);
        AssertDisk("read -P 9 0 1M");
        Assert.Equal("NO_SNAPSHOT_DISK", (await _vms.StartVmFromSnapshotAsync(VmId, SnapshotId)).ErrorCode);

        // The agent was killed right after it had put the disk aside.
        File.Move(Disk, Disk + ".before");
        _starts = true;
        Assert.True((await _vms.StartVmAsync(VmId)).Success);
        AssertDisk("read -P 9 0 1M");
    }

    [Fact]
    public async Task OwnerIsToldWhatIsWrong()
    {
        var snapshots = new VmSnapshots(_vms, _maker, Options.Create(new LibvirtVmManagerOptions { VmStoragePath = _storage }), NullLogger<VmSnapshots>.Instance);
        File.WriteAllText(Disk + ".snapshot-old", "left over");
        await snapshots.StartAsync(default);
        async Task<SnapshotWork> DoneAsync(bool disk)
        {
            while (snapshots.Get(VmId, SnapshotId, disk) is { State: SnapshotWorkState.Working }) await Task.Delay(20);
            return snapshots.Get(VmId, SnapshotId, disk);
        }

        Assert.Equal(SnapshotWorkState.None, snapshots.Get(VmId, SnapshotId, false).State);
        Assert.Throws<SnapshotException>(() => snapshots.Take(VmId, "../../etc"));
        _store.Full = true;
        snapshots.Take(VmId, SnapshotId);
        Assert.Equal((SnapshotWorkState.Failed, "The block store of this VM's node is full."), ((await DoneAsync(false)).State, (await DoneAsync(false)).Error));
        _store.Full = false;
        snapshots.Take(VmId, SnapshotId);
        var taken = await DoneAsync(false);
        Assert.Equal(SnapshotWorkState.Ready, taken.State);
        Assert.False(File.Exists(Disk + ".snapshot-old"));

        _host.Setup(h => h.GetFreeDiskBytes(It.IsAny<string>())).Returns(1 << 20);
        snapshots.BuildDisk(VmId, new SnapshotSource { Id = SnapshotId, Lists = taken.Lists! });
        Assert.Contains("not enough free disk space", (await DoneAsync(true)).Error);

        _vm.ComplianceHold = true;
        Assert.Throws<SnapshotException>(() => snapshots.Take(VmId, SnapshotId));
        await snapshots.StopAsync(default);
    }

    /// <summary>The part of blockstore/src that a snapshot needs, on the port that every store has.</summary>
    private sealed class Store : IDisposable
    {
        private readonly HttpListener _http = new();
        public readonly ConcurrentDictionary<string, byte[]> Blocks = new();
        public int Sent;
        public bool Full;
        public Action Asked = () => { };

        public Store()
        {
            _http.Prefixes.Add("http://127.0.0.1:5090/");
            _http.Start();
            _ = Task.Run(async () =>
            {
                while (_http.IsListening) Answer(await _http.GetContextAsync());
            });
        }

        private void Answer(HttpListenerContext context)
        {
            using var body = new MemoryStream();
            context.Request.InputStream.CopyTo(body);
            var path = context.Request.Url!.AbsolutePath;
            byte[] answer = [];
            if (path.StartsWith("/snapshots/"))
            {
                var places = JsonDocument.Parse(body.ToArray()).RootElement.GetProperty("chunkMap").EnumerateObject()
                    .ToDictionary(p => long.Parse(p.Name), p => p.Value.GetString()!);
                var missing = places.Values.Distinct().Where(b => !Blocks.ContainsKey(b)).ToList();
                var list = string.Concat(places.OrderBy(p => p.Key).Select(p => $"{p.Key} {p.Value}\n"));
                answer = JsonSerializer.SerializeToUtf8Bytes(new { missing, lists = missing.Count > 0 ? null : new[] { Keep(System.Text.Encoding.UTF8.GetBytes(list)) } });
            }
            else if (context.Request.HttpMethod == "POST")
            {
                if (Full) context.Response.StatusCode = 507;
                else Keep(body.ToArray());
                Sent++;
            }
            else if (Ask() && !Blocks.TryGetValue(path["/blocks/".Length..], out answer!) || context.Request.QueryString["owner"] != SnapshotId)
                (answer, context.Response.StatusCode) = ([], 404);
            context.Response.Close(answer, willBlock: true);
        }

        private bool Ask()
        {
            Asked();
            return true;
        }

        private string Keep(byte[] block)
        {
            var name = LazysyncDaemon.ComputeCidV1(block);
            Blocks[name] = block;
            return name;
        }

        public void Dispose() => _http.Close();
    }
}
