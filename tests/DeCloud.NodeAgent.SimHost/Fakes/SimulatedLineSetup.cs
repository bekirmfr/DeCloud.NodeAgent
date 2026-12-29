using System.Security.Cryptography;
using DeCloud.NodeAgent.Infrastructure.Services.Lines;
using DeCloud.Shared.Contracts;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Simulated VMs have no inside. Each gets a key like a real one, and a line to every VM that it
/// calls counts as up. What a VM is to be set up with is in the log, for the tests.
/// </summary>
public sealed class SimulatedLineSetup(ILogger<SimulatedLineSetup> logger) : IVmLineSetup
{
    private readonly Dictionary<string, string> _keys = [];

    public Task<VmLinesReport> SyncAsync(string vmId, VmLines wanted, CancellationToken ct)
    {
        lock (_keys)
        {
            if (wanted.Address == null)
            {
                if (_keys.Remove(vmId)) logger.LogInformation("Sim: VM {VmId} has no lines any more", vmId);
                return Task.FromResult(new VmLinesReport(null, [], null));
            }
            if (!_keys.TryGetValue(vmId, out var key))
                key = _keys[vmId] = Convert.ToBase64String(RandomNumberGenerator.GetBytes(32));
            _ = new VmLineSetup.Files(wanted); // refuses what a real node would refuse
            return Task.FromResult(new VmLinesReport(
                key, wanted.Peers.Where(p => p.Port != null).Select(p => p.PublicKey).ToList(), null));
        }
    }
}
