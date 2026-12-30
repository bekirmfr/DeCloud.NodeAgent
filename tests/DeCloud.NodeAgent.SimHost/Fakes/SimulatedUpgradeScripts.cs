using System.Collections.Concurrent;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services.Upgrades;
using DeCloud.Shared.Contracts;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Simulated VMs have no inside, so nothing runs. A script takes a moment, and one that contains
/// "exit 1" fails. Which scripts a VM got is in the log, for the tests.
/// </summary>
public sealed class SimulatedUpgradeScripts(IVmManager vms, ILogger<SimulatedUpgradeScripts> logger) : IVmUpgradeScripts
{
    private sealed record Run(string? BootId, DateTime StartedAt, int FailsAt, int Steps, bool ChecksBegun);
    private readonly ConcurrentDictionary<string, Run> _runs = new();

    public async Task<ScriptsLook> LookAsync(string vmId, string upgradeId, CancellationToken ct)
    {
        if (!_runs.TryGetValue(vmId + upgradeId, out var run)) return new ScriptsLook(ScriptsState.NotStarted);
        if (DateTime.UtcNow - run.StartedAt < TimeSpan.FromSeconds(3)) return new ScriptsLook(ScriptsState.Running, 1);
        if (run.FailsAt > 0) return new ScriptsLook(ScriptsState.Failed, run.FailsAt, "simulated failure");
        return new ScriptsLook(
            await vms.GetBootIdAsync(vmId, ct) == run.BootId ? ScriptsState.Done : ScriptsState.DoneAndRestarted,
            run.Steps, ChecksBegun: run.ChecksBegun);
    }

    public async Task StartAsync(string vmId, string upgradeId, IReadOnlyList<VmUpgradeStep> steps, CancellationToken ct)
    {
        _runs[vmId + upgradeId] = new Run(
            await vms.GetBootIdAsync(vmId, ct), DateTime.UtcNow,
            steps.ToList().FindIndex(s => s.Script.Contains("exit 1")) + 1, steps.Count, false);
        logger.LogInformation("Sim: VM {VmId} runs the scripts to {Versions}", vmId, string.Join(", ", steps.Select(s => s.Version)));
    }

    public Task NoteChecksBegunAsync(string vmId, string upgradeId, CancellationToken ct)
    {
        if (_runs.TryGetValue(vmId + upgradeId, out var run)) _runs[vmId + upgradeId] = run with { ChecksBegun = true };
        return Task.CompletedTask;
    }
}
