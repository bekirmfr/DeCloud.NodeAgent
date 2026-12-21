using System.Collections.Concurrent;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.UserNetwork;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Core.Models.UserNetwork;
using DeCloud.NodeAgent.Infrastructure.Services;

namespace DeCloud.NodeAgent.SimHost.Fakes;

// In the simulated stack no packets flow: these stand-ins accept every networking
// request and remember just enough state for the agent's own logic (IP allocation,
// "does this rule exist") to behave consistently. Real WireGuard, iptables and
// relay paths are out of scope for level one (see the design doc, section 9).

public sealed class NoopNetworkManager : INetworkManager
{
    private readonly string _publicKey = Convert.ToBase64String(Guid.NewGuid().ToByteArray().Concat(Guid.NewGuid().ToByteArray()).ToArray());

    public Task<string> GetWireGuardPublicKeyAsync(CancellationToken ct = default) => Task.FromResult(_publicKey);
    public Task AddPeerAsync(string interfaceName, string publicKey, string endpoint, string allowedIps, CancellationToken ct = default) => Task.CompletedTask;
    public Task RemovePeerAsync(string interfaceName, string publicKey, CancellationToken ct = default) => Task.CompletedTask;
    public Task<List<WireGuardPeer>> GetPeersAsync(string interfaceName, CancellationToken ct = default) => Task.FromResult(new List<WireGuardPeer>());
    public Task<string> CreateVmNetworkAsync(string vmId, VmNetworkConfig config, CancellationToken ct = default) => Task.FromResult($"sim-{vmId[..Math.Min(8, vmId.Length)]}");
    public Task DeleteVmNetworkAsync(string vmId, CancellationToken ct = default) => Task.CompletedTask;
    public Task<bool> StartWireGuardInterfaceAsync(string interfaceName, CancellationToken ct = default) => Task.FromResult(true);
}

public sealed class NoopUserWireGuardManager : IUserWireGuardManager
{
    private readonly ConcurrentDictionary<string, UserWireGuardConfig> _networks = new();
    private int _nextSubnet;

    public Task<UserWireGuardConfig> EnsureUserNetworkAsync(string userId, CancellationToken ct = default)
        => Task.FromResult(_networks.GetOrAdd(userId, id =>
        {
            var n = Interlocked.Increment(ref _nextSubnet);
            return new UserWireGuardConfig
            {
                UserId = id,
                InterfaceName = $"wg-u{n}",
                Subnet = $"10.200.{n}",
                LocalIp = $"10.200.{n}.1",
                CreatedAt = DateTime.UtcNow,
                LastModified = DateTime.UtcNow,
            };
        }));

    public async Task<string> AllocateVmIpAsync(string userId, string vmId, CancellationToken ct = default)
    {
        var net = await EnsureUserNetworkAsync(userId, ct);
        lock (net)
        {
            var existing = net.VmPeers.FirstOrDefault(p => p.VmId == vmId);
            if (existing != null) return existing.VmIp;
            var ip = $"{net.Subnet}.{net.VmPeers.Count + 2}";
            net.VmPeers.Add(new VmPeerInfo { VmId = vmId, VmIp = ip });
            return ip;
        }
    }

    public Task AddVmPeerAsync(string userId, string vmId, string vmIp, CancellationToken ct = default) => Task.CompletedTask;

    public Task RemoveVmPeerAsync(string userId, string vmId, CancellationToken ct = default)
    {
        if (_networks.TryGetValue(userId, out var net))
            lock (net) net.VmPeers.RemoveAll(p => p.VmId == vmId);
        return Task.CompletedTask;
    }

    public Task CleanupUserNetworkIfEmptyAsync(string userId, CancellationToken ct = default)
    {
        if (_networks.TryGetValue(userId, out var net) && net.VmPeers.Count == 0)
            _networks.TryRemove(userId, out _);
        return Task.CompletedTask;
    }

    public Task<UserWireGuardConfig?> GetUserNetworkAsync(string userId, CancellationToken ct = default)
        => Task.FromResult(_networks.TryGetValue(userId, out var net) ? net : null);

    public Task<List<UserWireGuardConfig>> ListUserNetworksAsync(CancellationToken ct = default)
        => Task.FromResult(_networks.Values.ToList());
}

public sealed class NoopNatRuleManager : INatRuleManager
{
    private readonly ConcurrentDictionary<string, byte> _rules = new();
    private static string Key(string ip, int port, string proto) => $"{ip}:{port}/{proto}";

    public Task<bool> AddPortForwardingAsync(string vmIp, int port, string protocol = "udp", CancellationToken ct = default)
    { _rules[Key(vmIp, port, protocol)] = 0; return Task.FromResult(true); }
    public Task<bool> RemovePortForwardingAsync(string vmIp, int port, string protocol = "udp", CancellationToken ct = default)
        => Task.FromResult(_rules.TryRemove(Key(vmIp, port, protocol), out _) || true);
    public Task<bool> RuleExistsAsync(string vmIp, int port, string protocol = "udp", CancellationToken ct = default)
        => Task.FromResult(_rules.ContainsKey(Key(vmIp, port, protocol)));
    public Task<bool> HasRulesForVmAsync(string vmIp, CancellationToken ct = default)
        => Task.FromResult(_rules.Keys.Any(k => k.StartsWith(vmIp + ":", StringComparison.Ordinal)));
    public Task<bool> SaveRulesAsync(CancellationToken ct = default) => Task.FromResult(true);
    public Task<bool> RemoveAllRelayNatRulesAsync(CancellationToken ct = default) { _rules.Clear(); return Task.FromResult(true); }
    public Task<List<string>> GetExistingRulesAsync(CancellationToken ct = default) => Task.FromResult(_rules.Keys.ToList());
}

public sealed class NoopPortForwardingManager : IPortForwardingManager
{
    private readonly ConcurrentDictionary<int, string> _byPublicPort = new();

    public Task<bool> CreateForwardingAsync(string vmIp, int vmPort, int publicPort, PortProtocol protocol, CancellationToken ct = default)
    { _byPublicPort[publicPort] = vmIp; return Task.FromResult(true); }
    public Task<bool> RemoveForwardingAsync(string vmIp, int vmPort, int publicPort, PortProtocol protocol, CancellationToken ct = default)
    { _byPublicPort.TryRemove(publicPort, out _); return Task.FromResult(true); }
    public Task<string?> GetRelayVmIpAsync(CancellationToken ct) => Task.FromResult<string?>(null);
    public Task<bool> RemoveAllForVmAsync(string vmIp, CancellationToken ct = default)
    {
        foreach (var kv in _byPublicPort.Where(kv => kv.Value == vmIp).ToList()) _byPublicPort.TryRemove(kv.Key, out _);
        return Task.FromResult(true);
    }
    public Task ReconcileRulesAsync(CancellationToken ct = default) => Task.CompletedTask;
    public Task<bool> RuleExistsAsync(int publicPort, CancellationToken ct = default) => Task.FromResult(_byPublicPort.ContainsKey(publicPort));
}
