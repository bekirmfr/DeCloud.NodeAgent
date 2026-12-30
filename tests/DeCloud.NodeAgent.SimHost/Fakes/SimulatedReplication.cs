using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services.Snapshots;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;
using Org.BouncyCastle.Crypto.Parameters;
using Org.BouncyCastle.Crypto.Signers;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Plays the parts of disk replication that need real VMs and real disks, towards
/// the orchestrator only. Active on a node that has the BlockStore obligation
/// (Sim:StorageGb of 100 or more):
///
///   1. The DHT and BlockStore VMs: join the orchestrator with the token of this
///      node's obligation, as the real VMs do on boot.
///   2. LazysyncDaemon: reports one version of each running replicated VM, and a new
///      one when its lazysync.json is gone (ReseedVm). Goes on while the orchestrator
///      is away, and passes on which copies the block stores confirmed. A VM that moves
///      is reported too if it has no copies otherwise, and once more after its shutdown.
///   3. The BlockStore VM's HTTP API on port 5090: says which blocks it holds.
///   4. The BlockStore VM of a VM's own node: asks the others which blocks they hold,
///      signs that a version is complete there, and leaves that with them.
///   5. Snapshots: the blocks are those of the VM's newest version. Every other block store
///      has a copy at once, and signs for it itself.
///   6. The DHT VM's HTTP API on port 8080: says which peers hold a block.
///
/// The orchestrator accepts only a mesh address (10.20.x.x) from these VMs, so
/// copies are confirmed only when Node:PublicIp is one.
///
/// No block is stored or sent. This node's block store "holds" every block it is
/// asked about, except that one which replaces an earlier one starts empty and has
/// them all after Sim:RefillSeconds. The DHT names this node, the other block stores
/// the orchestrator knows, and Sim:BlockCopies invented peers that belong to no node;
/// like the real one, it goes on naming a block store that has lost its blocks.
/// </summary>
public sealed class SimulatedReplication : BackgroundService, ISnapshotMaker
{
    private const int DhtApiPort = 8080;   // fixed in the orchestrator's VmSchedulerService
    private const int BlockStoreApiPort = 5090;
    private const int BlockSizeKb = 1024;

    private readonly IVmManager _vms;
    private readonly IObligationStateService _obligations;
    private readonly INodeMetadataService _node;
    private readonly IOrchestratorClient _orchestrator;
    private readonly SimOptions _sim;
    private readonly string _orchestratorUrl;
    private readonly string _vmStoragePath;
    private readonly ILogger<SimulatedReplication> _logger;

    private readonly Dictionary<string, DateTime> _readySince = new();
    private readonly HashSet<string> _joined = new();
    private volatile string _blockStorePeerId = "";
    private volatile string[] _otherPeerIds = [];

    /// <summary>The other block stores: peer id and address.</summary>
    private volatile (string PeerId, string Ip)[] _otherStores = [];

    /// <summary>The newest version of each VM on this node.</summary>
    private readonly Dictionary<string, (int Version, Dictionary<long, string> Chunks)> _versions = new();

    /// <summary>
    /// A complete copy: what the block store of the VM's own node signed about it, and the
    /// lists that say which block belongs where on the disk.
    /// </summary>
    private sealed record Copy(byte[] Statement, byte[] Signature, List<byte[]> Lists);

    /// <summary>What this node's block store knows of, for its own VMs and for those it keeps copies of.</summary>
    private readonly ConcurrentDictionary<string, Copy> _copies = new();

    /// <summary>The block store VM seen last, and since when it holds the blocks.</summary>
    private volatile Tuple<string, DateTime>? _store;

    public SimulatedReplication(
        IVmManager vms, IObligationStateService obligations, INodeMetadataService node,
        IOrchestratorClient orchestrator, IOptions<SimOptions> sim, IOptions<LibvirtVmManagerOptions> libvirt, IConfiguration config,
        ILogger<SimulatedReplication> logger)
    {
        _vms = vms;
        _obligations = obligations;
        _node = node;
        _orchestrator = orchestrator;
        _sim = sim.Value;
        _orchestratorUrl = config["OrchestratorClient:BaseUrl"]!.TrimEnd('/');
        _vmStoragePath = libvirt.Value.VmStoragePath;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
        Task? apis = null;

        while (!stoppingToken.IsCancellationRequested)
        {
            try
            {
                if (_vms.GetRunningSystemVm(VmRole.Dht) is { } dht &&
                    _vms.GetRunningSystemVm(VmRole.BlockStore) is { } store)
                {
                    if (_store?.Item1 != store.VmId)
                    {
                        _copies.Clear();
                        _store = Tuple.Create(store.VmId, _store == null
                            ? DateTime.UtcNow
                            : DateTime.UtcNow.AddSeconds(_sim.RefillSeconds));
                    }
                    apis ??= Task.WhenAll(
                        ServeAsync(DhtApiPort, AnswerProviders, stoppingToken),
                        ServeAsync(BlockStoreApiPort, AnswerBlockStore, stoppingToken));
                    if (await JoinDhtAsync(http, dht.VmId, stoppingToken) &&
                        await JoinBlockStoreAsync(http, store.VmId, stoppingToken))
                    {
                        await ReportManifestsAsync(stoppingToken);
                        await ConfirmCopiesAsync(http, stoppingToken);
                        await ReportCopiesAsync(stoppingToken);
                    }
                }
            }
            catch (Exception ex) when (!stoppingToken.IsCancellationRequested)
            {
                _logger.LogWarning(ex, "Sim: block store cycle failed; trying again");
            }
            await Task.Delay(TimeSpan.FromSeconds(2), stoppingToken).ContinueWith(_ => { });
        }
    }

    private async Task<bool> JoinDhtAsync(HttpClient http, string vmId, CancellationToken ct)
    {
        if (_joined.Contains(vmId)) return true;
        if (await StateAsync<DhtObligationState>(ObligationRole.Dht, ct) is not { } state) return false;

        return await JoinAsync(http, "dht", "X-DHT-Token", state.AuthToken, vmId, new
        {
            nodeId = _node.NodeId, vmId, peerId = state.PeerId, advertiseIp = _node.PublicIp,
        }, ct);
    }

    private async Task<bool> JoinBlockStoreAsync(HttpClient http, string vmId, CancellationToken ct)
    {
        // Like the real VM, ask again until the orchestrator names another block store.
        if (_joined.Contains(vmId) && _otherPeerIds.Length > 0) return true;
        if (await StateAsync<BlockStoreObligationState>(ObligationRole.BlockStore, ct) is not { } state) return false;

        _blockStorePeerId = state.PeerId;
        return await JoinAsync(http, "blockstore", "X-BlockStore-Token", state.AuthToken, vmId, new
        {
            nodeId = _node.NodeId, vmId, peerId = state.PeerId, advertiseIp = _node.PublicIp,
            capacityBytes = state.StorageQuotaBytes, usedBytes = 0L,
        }, ct);
    }

    private async Task<T?> StateAsync<T>(string role, CancellationToken ct) where T : class =>
        await _obligations.GetStateJsonAsync(role, ct) is { } json
            ? JsonSerializer.Deserialize<T>(json, JsonOptions.Wire)
            : null;

    private async Task<bool> JoinAsync(
        HttpClient http, string api, string tokenHeader, string secret, string vmId, object body, CancellationToken ct)
    {
        using var hmac = new HMACSHA256(Encoding.UTF8.GetBytes(secret));
        var token = Convert.ToBase64String(hmac.ComputeHash(Encoding.UTF8.GetBytes($"{_node.NodeId}:{vmId}")));

        using var request = new HttpRequestMessage(HttpMethod.Post, $"{_orchestratorUrl}/api/{api}/join")
        {
            Content = JsonContent.Create(body),
        };
        request.Headers.Add(tokenHeader, token);

        using var response = await http.SendAsync(request, ct);
        if (!response.IsSuccessStatusCode)
        {
            _logger.LogWarning("Sim: {Api} join refused: HTTP {Status}", api, (int)response.StatusCode);
            return false;
        }
        if (api == "blockstore")
        {
            // Addresses end in /p2p/<peer id>.
            var answer = await response.Content.ReadFromJsonAsync<JsonElement>(ct);
            _otherStores = answer.GetProperty("bootstrapPeers").EnumerateArray()
                .Select(a => a.GetString()!.Split('/')).Select(a => (a[^1], a[2])).ToArray();
            _otherPeerIds = _otherStores.Select(s => s.PeerId).ToArray();
        }
        if (_joined.Add(vmId)) _logger.LogInformation("Sim: {Api} VM {VmId} joined", api, vmId);
        return true;
    }

    // One block more than there are different ones: real disks repeat
    // content too, and a repeated block is stored only once.
    private Dictionary<long, string> ChunksOf(string vmId, int version) => Enumerable.Range(0, _sim.VmDiskBlocks + 1).ToDictionary(
        i => (long)i * BlockSizeKb * 1024,
        i => FakeCid($"{vmId}/{version}/{i % _sim.VmDiskBlocks}"));

    /// <summary>The lists of the snapshots taken here, by name. The other stores get theirs from <see cref="_copies"/>.</summary>
    private readonly ConcurrentDictionary<string, byte[]> _snapshotLists = new();

    public async Task<SnapshotWork> TakeAsync(VmInstance vm, string snapshotId, Action<SnapshotWork> report, CancellationToken ct)
    {
        report(new SnapshotWork { State = SnapshotWorkState.Working, BlocksDone = 1, BlocksTotal = _sim.VmDiskBlocks });
        await Task.Delay(TimeSpan.FromSeconds(1), ct); // long enough to be seen
        var version = _versions.TryGetValue(vm.VmId, out var current) ? current.Version : 1;
        var list = Encoding.UTF8.GetBytes(string.Concat(ChunksOf(vm.VmId, version).OrderBy(c => c.Key).Select(c => $"{c.Key} {c.Value}\n")));
        var name = LazysyncDaemon.ComputeCidV1(list);
        _snapshotLists[name] = list;
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
        foreach (var store in _otherStores)
            (await http.PostAsJsonAsync($"http://{store.Ip}:{BlockStoreApiPort}/whole/{snapshotId}", new { list }, ct)).EnsureSuccessStatusCode();
        return new SnapshotWork
        {
            State = SnapshotWorkState.Ready, BlocksDone = _sim.VmDiskBlocks, BlocksTotal = _sim.VmDiskBlocks, TakenAt = DateTime.UtcNow, Lists = [name],
        };
    }

    public Task BuildDiskAsync(VmInstance vm, SnapshotSource snapshot, Action<SnapshotWork> report, CancellationToken ct)
    {
        report(new SnapshotWork { State = SnapshotWorkState.Working, BlocksDone = 1, BlocksTotal = _sim.VmDiskBlocks });
        return Task.Delay(TimeSpan.FromSeconds(1), ct);
    }

    /// <summary>This store got a whole copy of a snapshot, and says so.</summary>
    private async Task<Copy> SignForAsync(string snapshotId, byte[] list)
    {
        var blocks = Encoding.UTF8.GetString(list).Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => l.Split(' ')[1]).Distinct().Count();
        var statement = JsonSerializer.SerializeToUtf8Bytes(new
        {
            vmId = snapshotId, version = 1, copies = 1, blocks, lists = new[] { LazysyncDaemon.ComputeCidV1(list) }, blockSizeKb = BlockSizeKb,
            totalBytes = 0L, holders = new Dictionary<string, int> { [_blockStorePeerId] = blocks + 1 }, host = _blockStorePeerId, countedAt = DateTime.UtcNow,
        });
        return new Copy(statement, await SignAsync(statement, CancellationToken.None), [list]);
    }

    private async Task ReportManifestsAsync(CancellationToken ct)
    {
        // The same VMs LazysyncDaemon would pick.
        var moving = _orchestrator.MovingVmIds ?? new HashSet<string>();
        foreach (var vm in _vms.GetAllVms().Where(v => v.Spec.Role == VmRole.General))
        {
            // Where the real daemon keeps its state. ReseedVm deletes it to have
            // everything reported again.
            var state = Path.Combine(_vmStoragePath, vm.VmId, "lazysync.json");
            var stopped = vm.Status == VmStatus.Stopped;
            if (stopped && moving.Contains(vm.VmId) && vm.StoppedVersion == null) Forget();
            else if (stopped || !vm.IsFullyReady) continue;
            if (vm.Spec.ReplicationFactor == 0 && !moving.Contains(vm.VmId))
            {
                Forget();
                continue;
            }
            if (File.Exists(state)) continue;

            void Forget()
            {
                if (File.Exists(state)) File.Delete(state);
            }

            _readySince.TryAdd(vm.VmId, DateTime.UtcNow);
            if (DateTime.UtcNow - _readySince[vm.VmId] < TimeSpan.FromSeconds(_sim.FirstSyncSeconds)) continue;

            Task<ManifestReceipt?> ReportAsync(int v, Dictionary<long, string> chunks) =>
                _orchestrator.RegisterManifestAsync(
                    vm.VmId, rootCid: FakeCid($"{vm.VmId}/{v}"), version: v,
                    changedBlockCids: chunks.Values.Distinct().ToList(),
                    blockCount: chunks.Count, blockSizeKb: BlockSizeKb,
                    totalBytes: (long)chunks.Count * BlockSizeKb * 1024,
                    replicationFactor: Math.Max(1, vm.Spec.ReplicationFactor), chunkMap: chunks, ct: ct);

            var version = _versions.GetValueOrDefault(vm.VmId).Version + 1;
            var receipt = await ReportAsync(version, ChunksOf(vm.VmId, version));
            if (receipt?.Version > version) // the VM was on another node before
            {
                version = receipt.Version + 1;
                receipt = await ReportAsync(version, ChunksOf(vm.VmId, version));
            }
            _versions[vm.VmId] = (version, ChunksOf(vm.VmId, version));
            Directory.CreateDirectory(Path.GetDirectoryName(state)!);
            await File.WriteAllTextAsync(state, "{}", ct);
            if (stopped && receipt != null) vm.StoppedVersion = version;
            _logger.LogInformation("Sim: v{Version} of VM {VmId} has {Count} different blocks{Away}",
                version, vm.VmId, _sim.VmDiskBlocks, receipt == null ? ", not reported: no answer" : "");
        }
    }

    /// <summary>
    /// As the block store does for the VMs of its own node (blockstore/src/confirm.go in
    /// DeCloud.Builds).
    /// </summary>
    private async Task ConfirmCopiesAsync(HttpClient http, CancellationToken ct)
    {
        foreach (var vm in _vms.GetRunningVms())
        {
            if (!_versions.TryGetValue(vm.VmId, out var current)) continue;
            var blocks = current.Chunks.Values.Distinct().ToArray();
            var holders = new List<(string PeerId, string Ip)>();
            foreach (var store in _otherStores)
                if (await HoldsAllAsync(http, store.Ip, blocks, ct)) holders.Add(store);
            var copies = Math.Min(vm.Spec.ReplicationFactor, _otherStores.Length);
            if (copies == 0 || holders.Count < copies) continue;

            // One list, as a simulated disk is smaller than the part that a list covers.
            var list = Encoding.UTF8.GetBytes(string.Concat(
                current.Chunks.OrderBy(c => c.Key).Select(c => $"{c.Key} {c.Value}\n")));
            var statement = new
            {
                vmId = vm.VmId, version = current.Version, copies, blocks = blocks.Length,
                lists = new[] { LazysyncDaemon.ComputeCidV1(list) }, blockSizeKb = BlockSizeKb,
                totalBytes = (long)current.Chunks.Count * BlockSizeKb * 1024,
                holders = holders.Take(copies).ToDictionary(h => h.PeerId, _ => blocks.Length + 1),
                host = _blockStorePeerId, countedAt = DateTime.UtcNow,
            };
            if (!_copies.TryGetValue(vm.VmId, out var copy) || !SaysTheSame(copy.Statement, statement.version, statement.host))
            {
                var bytes = JsonSerializer.SerializeToUtf8Bytes(statement);
                copy = new Copy(bytes, await SignAsync(bytes, ct), [list]);
                _copies[vm.VmId] = copy;
                _logger.LogInformation("Sim: v{Version} of VM {VmId} confirmed", current.Version, vm.VmId);
            }
            foreach (var holder in holders.Take(copies))
                (await http.PostAsJsonAsync($"http://{holder.Ip}:{BlockStoreApiPort}/copies/{vm.VmId}", copy, ct)).Dispose();
        }
    }

    private static bool SaysTheSame(byte[] statement, int version, string host)
    {
        var said = JsonDocument.Parse(statement).RootElement;
        return said.GetProperty("version").GetInt32() == version && said.GetProperty("host").GetString() == host;
    }

    private async Task<bool> HoldsAllAsync(HttpClient http, string ip, string[] cids, CancellationToken ct)
    {
        try
        {
            using var response = await http.PostAsJsonAsync($"http://{ip}:{BlockStoreApiPort}/blocks/has", new { cids }, ct);
            return response.IsSuccessStatusCode &&
                   (await response.Content.ReadFromJsonAsync<JsonElement>(ct)).GetProperty("missing").GetArrayLength() == 0;
        }
        catch (Exception ex) when (!ct.IsCancellationRequested && ex is HttpRequestException or TaskCanceledException)
        {
            return false;
        }
    }

    private async Task<byte[]> SignAsync(byte[] statement, CancellationToken ct)
    {
        var state = await StateAsync<BlockStoreObligationState>(ObligationRole.BlockStore, ct);
        var signer = new Ed25519Signer();
        signer.Init(true, new Ed25519PrivateKeyParameters(Convert.FromBase64String(state!.Ed25519PrivateKeyBase64)));
        byte[] message = [.. "decloud: copies confirmed\n"u8, .. statement];
        signer.BlockUpdate(message, 0, message.Length);
        return signer.GenerateSignature();
    }

    /// <summary>LazysyncDaemon.ReportConfirmationsAsync, without a block store VM to ask.</summary>
    private async Task ReportCopiesAsync(CancellationToken ct)
    {
        if (_copies.IsEmpty) return;
        var lists = _copies.Values.SelectMany(c => c.Lists).ToList();
        var confirmations = _copies.ToDictionary(c => c.Key, c => new { statement = c.Value.Statement, signature = c.Value.Signature });
        foreach (var cid in await _orchestrator.ReportConfirmationsAsync(
                     JsonSerializer.SerializeToUtf8Bytes(new { confirmations }), ct))
            if (lists.FirstOrDefault(l => LazysyncDaemon.ComputeCidV1(l) == cid) is { } list)
                await _orchestrator.SendBlockListAsync(list, ct);
    }

    /// <summary>GET /providers/{cid}, as the DHT VM answers it.</summary>
    private object? AnswerProviders(HttpListenerRequest request) => new
    {
        providers = Enumerable.Range(1, _sim.BlockCopies).Select(i => $"sim-remote-peer-{i}")
            .Concat(_otherPeerIds)
            .Prepend(_blockStorePeerId),
    };

    /// <summary>
    /// GET /health and POST /blocks/has, as the BlockStore VM answers them, and POST
    /// /copies/{vmId}, which real ones exchange over libp2p. No answer while none runs.
    /// </summary>
    private object? AnswerBlockStore(HttpListenerRequest request)
    {
        if (_store is not { } store || _vms.GetRunningSystemVm(VmRole.BlockStore)?.VmId != store.Item1) return null;

        if (request.Url!.AbsolutePath == "/health") return new { status = "ok", peerId = _blockStorePeerId };
        if (request.Url.AbsolutePath.StartsWith("/copies/", StringComparison.Ordinal) && DateTime.UtcNow >= store.Item2)
        {
            _copies[request.Url.Segments[^1]] = JsonSerializer.Deserialize<Copy>(request.InputStream, JsonOptions.Wire)!;
            return new { };
        }
        if (request.Url.AbsolutePath.StartsWith("/whole/", StringComparison.Ordinal))
        {
            var list = JsonDocument.Parse(request.InputStream).RootElement.GetProperty("list").GetBytesFromBase64();
            _copies[request.Url.Segments[^1]] = SignForAsync(request.Url.Segments[^1], list).GetAwaiter().GetResult();
            return new { };
        }
        if (request.HttpMethod == "GET" && request.Url.AbsolutePath.StartsWith("/blocks/", StringComparison.Ordinal))
        {
            // Only the lists of snapshots are real, and only for whoever knows this store's login.
            var token = StateAsync<BlockStoreObligationState>(ObligationRole.BlockStore, CancellationToken.None).GetAwaiter().GetResult()?.AuthToken;
            return request.Headers["Authorization"] == $"Bearer {token}" ? _snapshotLists.GetValueOrDefault(request.Url.Segments[^1]) : null;
        }
        if (request.Url.AbsolutePath != "/blocks/has") return null;

        var asked = JsonDocument.Parse(request.InputStream).RootElement.GetProperty("cids")
            .EnumerateArray().Select(c => c.GetString()!).ToArray();
        return DateTime.UtcNow >= store.Item2
            ? new { present = asked, missing = Array.Empty<string>() }
            : new { present = Array.Empty<string>(), missing = asked };
    }

    /// <summary>Serves JSON on a port of this node. A null answer becomes HTTP 503.</summary>
    private async Task ServeAsync(int port, Func<HttpListenerRequest, object?> answer, CancellationToken ct)
    {
        using var listener = new HttpListener();
        listener.Prefixes.Add($"http://{_node.PublicIp}:{port}/");
        try
        {
            listener.Start();
            using var stop = ct.Register(listener.Stop);
            while (!ct.IsCancellationRequested)
            {
                var context = await listener.GetContextAsync();
                try
                {
                    if (answer(context.Request) is { } body)
                    {
                        context.Response.ContentType = "application/json";
                        await context.Response.OutputStream.WriteAsync(body as byte[] ?? JsonSerializer.SerializeToUtf8Bytes(body), ct);
                    }
                    else context.Response.StatusCode = (int)HttpStatusCode.ServiceUnavailable;
                    context.Response.Close();
                }
                catch (Exception ex) when (!ct.IsCancellationRequested)
                {
                    // Usually this caller hung up, e.g. while the node was frozen. Whatever it was, the next one gets an answer.
                    _logger.LogWarning(ex, "Sim: a request on port {Port} got no answer", port);
                    context.Response.Abort();
                }
            }
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            _logger.LogError(ex, "Sim: API on port {Port} stopped; no copy will be confirmed", port);
        }
        catch (Exception) { /* shutting down */ }
    }

    private static string FakeCid(string content) =>
        LazysyncDaemon.ComputeCidV1(Encoding.UTF8.GetBytes(content));
}
