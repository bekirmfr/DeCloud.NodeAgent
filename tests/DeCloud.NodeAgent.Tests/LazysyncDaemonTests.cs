using System.Net;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class LazysyncDaemonTests
{
    private readonly List<int> _reported = new();
    private int? _confirmed;

    /// <summary>
    /// A rebuilt VM starts counting at 1 on its new node. The orchestrator still holds
    /// the old node's number and ignores lower ones, so the node must continue from it.
    /// </summary>
    [Fact]
    public async Task RebuiltVm_ContinuesFromTheVersionTheOrchestratorHolds()
    {
        var state = await ReportAsync(new LazysyncState { Version = 1 }, orchestratorHolds: 34);

        Assert.Equal(new[] { 1, 35 }, _reported);
        Assert.Equal(35, state.Version);
        Assert.Equal(33, _confirmed);
    }

    [Fact]
    public async Task NextVersion_IsReportedOnce()
    {
        var state = await ReportAsync(new LazysyncState { Version = 35 }, orchestratorHolds: 34);

        Assert.Equal(new[] { 35 }, _reported);
        Assert.Equal(35, state.Version);
    }

    [Fact]
    public async Task FailedReport_KeepsTheVersion()
    {
        var state = await ReportAsync(new LazysyncState { Version = 1 }, orchestratorHolds: null);

        Assert.Equal(new[] { 1 }, _reported);
        Assert.Equal(1, state.Version);
        Assert.Null(_confirmed); // the block store must not take this for "none"
    }

    /// <summary>
    /// The version must not be reported: it would name a block that no store has, and
    /// that is not pushed again as long as the disk does not change there.
    /// </summary>
    [Fact]
    public async Task RefusedBlock_EndsTheCycle()
    {
        var folder = Directory.CreateTempSubdirectory("lazysync-").FullName;
        try
        {
            var path = Path.Combine(folder, "disk.qcow2");
            FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "1M");
            using var disk = await FrozenDisk.OpenAsync(path, Path.Combine(folder, "disk.sock"), default);
            var daemon = Daemon(Mock.Of<IOrchestratorClient>(), new HttpClient(new FullStore()));

            var error = await Assert.ThrowsAsync<InvalidOperationException>(() => daemon.PushBlocksAsync(
                "vm", disk, new() { (0, "bafkreiaaaaaaaaaaaaaaaa") }, null, "http://store", manifestVersion: 2, default));

            Assert.Contains("507", error.Message);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    /// <summary>
    /// A rebuilt disk is zeros wherever the list names no block. A block that is overwritten
    /// with zeros must leave the list, or the rebuild would bring its old content back.
    /// </summary>
    [Fact]
    public async Task BlockThatBecameZeros_LeavesTheList()
    {
        var folder = Directory.CreateTempSubdirectory("lazysync-").FullName;
        try
        {
            var path = Path.Combine(folder, "disk.qcow2");
            FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "4M");
            FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", path);
            using var disk = await FrozenDisk.OpenAsync(path, Path.Combine(folder, "disk.sock"), default);
            // At the last sync the first three blocks had content, the fourth never did.
            var state = new LazysyncState { Chunks = new() { [0] = "old", [1 << 20] = "old", [2 << 20] = "old" } };

            var (changed, zeroed, totalBytes) = await LazysyncDaemon.ScanChunksAsync(disk, state, lost: ["old"], cipher: null, new(), default);

            Assert.Equal(0, Assert.Single(changed).Offset);
            Assert.Equal(new long[] { 1 << 20, 2 << 20 }, zeroed);
            Assert.Equal(1 << 20, totalBytes);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    /// <summary>
    /// The signed confirmations go to the orchestrator byte for byte, and it gets the block
    /// lists that it doesn't have. One that the store lost must not keep the others from it.
    /// </summary>
    [Fact]
    public async Task Confirmations_ArePassedOnWithMissingLists()
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator.Setup(o => o.ReportConfirmationsAsync(It.IsAny<byte[]>(), default)).ReturnsAsync(["lost", "cid-2"]);
        var store = new Store(new() { ["/confirmations"] = "{\"confirmations\":{}}", ["/blocks/cid-2"] = "0 a\n" });

        await Daemon(orchestrator.Object, new HttpClient(store)).ReportConfirmationsAsync("http://store", default);

        orchestrator.Verify(o => o.ReportConfirmationsAsync(It.Is<byte[]>(b => Text(b) == "{\"confirmations\":{}}"), default), Times.Once);
        orchestrator.Verify(o => o.SendBlockListAsync(It.Is<byte[]>(b => Text(b) == "0 a\n"), default), Times.Once);
    }

    /// <summary>Neither an earlier block store nor an orchestrator that is away may end the round.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Confirmations_ThatCantBeReported_DontStopTheRound(bool storeAnswers)
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator.Setup(o => o.ReportConfirmationsAsync(It.IsAny<byte[]>(), default)).ThrowsAsync(new HttpRequestException("away"));
        var store = new Store(storeAnswers ? new() { ["/confirmations"] = "{}" } : new());

        var storeConfirms = await Daemon(orchestrator.Object, new HttpClient(store)).ReportConfirmationsAsync("http://store", default);

        Assert.Equal(storeAnswers, storeConfirms);
        orchestrator.Verify(o => o.ReportConfirmationsAsync(It.IsAny<byte[]>(), default), Times.Exactly(storeAnswers ? 1 : 0));
        orchestrator.Verify(o => o.SendBlockListAsync(It.IsAny<byte[]>(), default), Times.Never);
    }

    /// <summary>
    /// A new version waits only while the last one can still be completed. In every other case,
    /// also when the store gives no answer, the round goes on as usual.
    /// </summary>
    [Theory]
    [InlineData(true, "still being copied", 7, 6, "a b", "a b")]
    [InlineData(true, "never confirmed", 7, null, "a b", "a b")]
    [InlineData(false, "confirmed", 7, 7, "a b", "a b")]
    [InlineData(false, "the store lost a block", 7, 6, "a b", "a")]
    [InlineData(false, "the store wasn't told about version 7", 6, 6, "a b", "a b")]
    [InlineData(false, "the store lost the VM", null, null, "", "")]
    [InlineData(false, "the store can't say what it has", 7, 6, "a b", null)]
    public async Task NextVersion_WaitsWhileTheLastOneIsCopied(
        bool waits, string because, int? stored, int? confirmed, string blocks, string? held)
    {
        static string List(string cids) => JsonSerializer.Serialize(cids.Split(' '));
        var answers = new Dictionary<string, string>();
        if (stored != null)
        {
            var confirmation = "";
            if (confirmed != null)
            {
                var statement = Convert.ToBase64String(System.Text.Encoding.UTF8.GetBytes($$"""{"vmId":"vm","version":{{confirmed}}}"""));
                confirmation = $$""","confirmation":{"statement":"{{statement}}","signature":"AA=="}""";
            }
            answers["/owners/vm"] = $$"""{"vmId":"vm","cids":{{List(blocks)}},"hosting":true,"version":{{stored}}{{confirmation}}}""";
        }
        if (held != null) answers["/blocks/has"] = $$"""{"present":{{List(held)}}}""";

        var daemon = Daemon(Mock.Of<IOrchestratorClient>(), new HttpClient(new Store(answers)));

        Assert.True(waits == await daemon.IsStillBeingCopiedAsync("http://store", "vm", version: 7, default), because);
    }

    private static string Text(byte[] bytes) => System.Text.Encoding.UTF8.GetString(bytes);

    private class Store(Dictionary<string, string> answers) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(answers.TryGetValue(request.RequestUri!.AbsolutePath, out var answer)
                ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(answer) }
                : new HttpResponseMessage(HttpStatusCode.NotFound));
    }

    /// <summary>
    /// The new node builds the disk from the last version. So there has to be one for each
    /// shutdown, also if nothing changed, and it only counts once the block store has its list.
    /// </summary>
    [Fact]
    public async Task MovingVm_GetsOneLastVersionForEachShutdown()
    {
        var folder = Directory.CreateTempSubdirectory("lazysync-").FullName;
        try
        {
            var path = Path.Combine(folder, "vm", "disk.qcow2");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "4M");
            FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", path);
            var orchestrator = Orchestrator(() => 0);
            var store = new RecordingStore();
            var daemon = Daemon(orchestrator.Object, new HttpClient(store), folder);
            var vm = new VmInstance { VmId = "vm", Status = VmStatus.Stopped, Spec = new VmSpec { ReplicationFactor = 0 } };

            store.TakesLists = false;
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Null(vm.StoppedVersion);

            store.TakesLists = true;
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Equal(2, vm.StoppedVersion);
            Assert.Equal([(1, 1), (2, 1)], store.Lists); // one copy, although it has none otherwise

            vm.StoppedVersion = null; // it ran and was shut down again
            FrozenDiskTests.Run("qemu-io", "-c", "write -P 6 1M 1M", path);
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(1));
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Equal(3, vm.StoppedVersion);
            Assert.Equal(2, store.Blocks);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    /// <summary>
    /// The first version on a new node starts at 1. If its report is lost, the orchestrator must
    /// not take it for one that it had long before: the VM would be built from an old disk.
    /// </summary>
    [Fact]
    public async Task ReportThatWasLost_IsRepeatedBeforeTheVersionCounts()
    {
        var folder = Directory.CreateTempSubdirectory("lazysync-").FullName;
        try
        {
            var path = Path.Combine(folder, "vm", "disk.qcow2");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "4M");
            FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", path);
            int? holds = null; // can't be reached
            var orchestrator = Orchestrator(() => holds);
            var store = new RecordingStore { TakesLists = true };
            var daemon = Daemon(orchestrator.Object, new HttpClient(store), folder);
            var vm = new VmInstance { VmId = "vm", Status = VmStatus.Stopped, Spec = new VmSpec { ReplicationFactor = 1 } };

            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Null(vm.StoppedVersion);

            holds = 1040;
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Equal(1041, vm.StoppedVersion);
            Assert.Equal([(1, 1), (1041, 1)], store.Lists);

            _reported.Clear();
            await daemon.SyncStoppedVmAsync(vm, "http://store", default);
            Assert.Empty(_reported);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    /// <summary>
    /// A block that the store lost is on no other node either, if it was lost early enough. The
    /// disk still has it, and only this node can send it again.
    /// </summary>
    [Fact]
    public async Task LostBlock_IsSentAgain()
    {
        var folder = Directory.CreateTempSubdirectory("lazysync-").FullName;
        try
        {
            var path = Path.Combine(folder, "vm", "disk.qcow2");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", path, "4M");
            FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", "-c", "write -P 6 1M 1M", path);
            var store = new RecordingStore { TakesLists = true };
            var daemon = Daemon(Orchestrator(() => 0).Object, new HttpClient(store), folder);
            var vm = new VmInstance { VmId = "vm", Status = VmStatus.Stopped, Spec = new VmSpec { ReplicationFactor = 1 } };
            var minutes = 0;
            Task NextRound()
            {
                File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(++minutes));
                return daemon.SyncStoppedVmAsync(vm, "http://store", default);
            }

            await NextRound();
            await NextRound();
            Assert.Equal(2, store.Blocks); // the store has everything: nothing is sent twice

            var lost = store.Held.First();
            store.Held.Remove(lost);
            await NextRound();
            Assert.Equal(3, store.Blocks);
            Assert.Contains(lost, store.Held);

            store.Held.Remove(lost);
            store.SaysWhatItHas = false;
            await Assert.ThrowsAsync<HttpRequestException>(NextRound);
            Assert.Equal([1, 2, 3], _reported); // no version that may be incomplete
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    private class RecordingStore : HttpMessageHandler
    {
        public bool TakesLists;
        public bool SaysWhatItHas = true;
        public int Blocks;
        public readonly HashSet<string> Held = [];
        public readonly List<(int Version, int Copies)> Lists = [];

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            if (request.RequestUri!.AbsolutePath == "/blocks")
            {
                Blocks++;
                Held.Add(System.Web.HttpUtility.ParseQueryString(request.RequestUri.Query)["cid"]!);
            }
            else if (request.RequestUri.AbsolutePath == "/blocks/has")
                return new HttpResponseMessage(SaysWhatItHas ? HttpStatusCode.OK : HttpStatusCode.ServiceUnavailable)
                    { Content = new StringContent(JsonSerializer.Serialize(new { present = Held })) };
            else
            {
                var list = JsonDocument.Parse(await request.Content!.ReadAsStringAsync(ct)).RootElement;
                Lists.Add((list.GetProperty("version").GetInt32(), list.GetProperty("replicationFactor").GetInt32()));
                if (!TakesLists) return new HttpResponseMessage(HttpStatusCode.InternalServerError);
            }
            return new HttpResponseMessage(HttpStatusCode.OK);
        }
    }

    /// <param name="orchestratorHolds">Null: the call fails.</param>
    private async Task<LazysyncState> ReportAsync(LazysyncState state, int? orchestratorHolds)
    {
        _confirmed = await Daemon(Orchestrator(() => orchestratorHolds).Object, new HttpClient()).RegisterVersionAsync(
            "vm", state, "root", new() { "cid" }, isSeeding: false, replicationFactor: 1, default);
        return state;
    }

    /// <param name="holds">The version it has before it hears of others. Null: the call fails.</param>
    private Mock<IOrchestratorClient> Orchestrator(Func<int?> holds)
    {
        var newest = 0;
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator
            .Setup(o => o.RegisterManifestAsync(
                It.IsAny<string>(), It.IsAny<string>(), It.IsAny<int>(), It.IsAny<List<string>>(),
                It.IsAny<int>(), It.IsAny<int>(), It.IsAny<long>(), It.IsAny<bool>(), It.IsAny<int>(),
                It.IsAny<Dictionary<long, string>?>(), It.IsAny<CopyReaders>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string _, int version, List<string> _, int _, int _, long _, bool _, int _,
                Dictionary<long, string>? _, CopyReaders _, CancellationToken _) =>
            {
                _reported.Add(version);
                if (holds() is not { } held) return null;
                newest = Math.Max(newest, Math.Max(held, version));
                return new ManifestReceipt(newest, ConfirmedVersion: 33);
            });
        return orchestrator;
    }

    private static LazysyncDaemon Daemon(IOrchestratorClient orchestrator, HttpClient blockStore, string storage = "") => new(
        null!, null!, orchestrator, Options.Create(new LibvirtVmManagerOptions { VmStoragePath = storage }),
        Mock.Of<IObligationStateService>(), new CopyKeys(orchestrator), blockStore, NullLogger<LazysyncDaemon>.Instance)
    {
        FrozenDiskSocket = Path.Combine(storage, "disk.sock"),
    };

    private class FullStore : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.InsufficientStorage) { Content = new StringContent("storage full") });
    }
}
