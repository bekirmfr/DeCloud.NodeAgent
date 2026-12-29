using System.Collections.Concurrent;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services.Lines;

/// <summary>
/// Keeps the private lines of the VMs on this node as the orchestrator wants them
/// (<see cref="IOrchestratorClient.VmLines"/>), and notes how they are for the next heartbeat.
/// </summary>
public sealed class VmLineKeeper(
    IOrchestratorClient orchestrator, IVmManager vms, IVmLineSetup setup, ILogger<VmLineKeeper> logger) : BackgroundService
{
    private static readonly TimeSpan Interval = TimeSpan.FromSeconds(15);
    private readonly ConcurrentDictionary<string, Task> _working = new();

    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(Interval);
        while (await timer.WaitForNextTickAsync(ct))
            foreach (var (vmId, wanted) in orchestrator.VmLines ?? new Dictionary<string, VmLines>())
                // Each VM by itself: installing WireGuard in one takes minutes.
                if (!_working.ContainsKey(vmId) && vms.GetAllVms().FirstOrDefault(v => v.VmId == vmId) is { } vm)
                {
                    var work = _working[vmId] = LookAfterAsync(vm, wanted, ct);
                    _ = work.ContinueWith(_ => _working.TryRemove(vmId, out Task? _), TaskScheduler.Default);
                }
    }

    internal async Task LookAfterAsync(VmInstance vm, VmLines wanted, CancellationToken ct)
    {
        await Task.Yield();
        if (vm.Status != VmStatus.Running)
        {
            // Without a key it would say that nothing is left in the VM. Nobody has looked.
            vm.Lines = vm.Lines?.PublicKey is { } key ? new VmLinesReport(key, [], null) : null;
            return;
        }
        // Still being set up: its own installation comes first.
        if (vm.Services.Find(s => s.Name == "System") is { Status: ServiceStatus.Pending or ServiceStatus.Checking }) return;

        try
        {
            vm.Lines = await setup.SyncAsync(vm.VmId, wanted, ct);
            if (vm.Lines.Problem is { } problem) logger.LogWarning("VM {VmId}: {Problem}", vm.VmId, problem);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            logger.LogWarning("VM {VmId}: its private connections could not be looked at: {Error}", vm.VmId, ex.Message);
            vm.Lines = new VmLinesReport(vm.Lines?.PublicKey, [], "The helper program in this VM (qemu-guest-agent) doesn't answer.");
        }
    }
}
