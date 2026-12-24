using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Plays the parts of disk replication that need real VMs and real disks, towards
/// the orchestrator only. Active on a node that has the BlockStore obligation
/// (Sim:StorageGb of 100 or more):
///
///   1. The DHT and BlockStore VMs: join the orchestrator with the token of this
///      node's obligation, as the real VMs do on boot.
///   2. LazysyncDaemon: reports one manifest for each running replicated VM, and
///      again when the orchestrator asks to start over (ReseedVm).
///   3. The BlockStore VM's HTTP API on port 5090: says which blocks it holds.
///   4. The DHT VM's HTTP API on port 8080: says which peers hold a block.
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
public sealed class SimulatedReplication : BackgroundService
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
                        _store = Tuple.Create(store.VmId, _store == null
                            ? DateTime.UtcNow
                            : DateTime.UtcNow.AddSeconds(_sim.RefillSeconds));
                    apis ??= Task.WhenAll(
                        ServeAsync(DhtApiPort, AnswerProviders, stoppingToken),
                        ServeAsync(BlockStoreApiPort, AnswerBlockStore, stoppingToken));
                    if (await JoinDhtAsync(http, dht.VmId, stoppingToken) &&
                        await JoinBlockStoreAsync(http, store.VmId, stoppingToken))
                        await ReportManifestsAsync(stoppingToken);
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
            _otherPeerIds = answer.GetProperty("bootstrapPeers").EnumerateArray()
                .Select(a => a.GetString()!.Split('/')[^1]).ToArray();
        }
        if (_joined.Add(vmId)) _logger.LogInformation("Sim: {Api} VM {VmId} joined", api, vmId);
        return true;
    }

    private async Task ReportManifestsAsync(CancellationToken ct)
    {
        // The same VMs LazysyncDaemon would pick.
        foreach (var vm in _vms.GetRunningVms().Where(v =>
                     v.Spec.Role == VmRole.General && v.Spec.ReplicationFactor > 0 &&
                     v.IsFullyReady))
        {
            // Where the real daemon keeps its state. ReseedVm deletes it to have
            // everything reported again.
            var state = Path.Combine(_vmStoragePath, vm.VmId, "lazysync.json");
            if (File.Exists(state)) continue;

            _readySince.TryAdd(vm.VmId, DateTime.UtcNow);
            if (DateTime.UtcNow - _readySince[vm.VmId] < TimeSpan.FromSeconds(_sim.FirstSyncSeconds)) continue;

            // One block more than there are different ones: real disks repeat
            // content too, and a repeated block is stored only once.
            var chunks = Enumerable.Range(0, _sim.VmDiskBlocks + 1).ToDictionary(
                i => (long)i * BlockSizeKb * 1024,
                i => FakeCid($"{vm.VmId}/{i % _sim.VmDiskBlocks}"));

            if (await _orchestrator.RegisterManifestAsync(
                    vm.VmId, rootCid: FakeCid(vm.VmId), version: 1,
                    changedBlockCids: chunks.Values.Distinct().ToList(),
                    blockCount: chunks.Count, blockSizeKb: BlockSizeKb,
                    totalBytes: (long)chunks.Count * BlockSizeKb * 1024,
                    replicationFactor: vm.Spec.ReplicationFactor, chunkMap: chunks, ct: ct) != null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(state)!);
                await File.WriteAllTextAsync(state, "{}", ct);
                _logger.LogInformation("Sim: reported {Count} different blocks for VM {VmId}", _sim.VmDiskBlocks, vm.VmId);
            }
        }
    }

    /// <summary>GET /providers/{cid}, as the DHT VM answers it.</summary>
    private object? AnswerProviders(HttpListenerRequest request) => new
    {
        providers = Enumerable.Range(1, _sim.BlockCopies).Select(i => $"sim-remote-peer-{i}")
            .Concat(_otherPeerIds)
            .Prepend(_blockStorePeerId),
    };

    /// <summary>GET /health and POST /blocks/has, as the BlockStore VM answers them. No answer while none runs.</summary>
    private object? AnswerBlockStore(HttpListenerRequest request)
    {
        if (_store is not { } store || _vms.GetRunningSystemVm(VmRole.BlockStore)?.VmId != store.Item1) return null;

        if (request.Url!.AbsolutePath == "/health") return new { status = "ok", peerId = _blockStorePeerId };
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
                        await context.Response.OutputStream.WriteAsync(JsonSerializer.SerializeToUtf8Bytes(body), ct);
                    }
                    else context.Response.StatusCode = (int)HttpStatusCode.ServiceUnavailable;
                    context.Response.Close();
                }
                catch (Exception ex) when (ex is HttpListenerException or IOException)
                {
                    // This caller hung up, e.g. while the node was frozen. The next one may not.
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
        "bafkrei" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(content))).ToLowerInvariant();
}
