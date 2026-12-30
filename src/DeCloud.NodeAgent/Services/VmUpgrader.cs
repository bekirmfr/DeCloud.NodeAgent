using System.Collections.Concurrent;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Upgrades;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Brings VMs to a newer version of their template, as the orchestrator asks
/// (<see cref="IOrchestratorClient.VmUpgrades"/>), and notes how far each is for the next
/// heartbeat. The orchestrator restarts the VM in between, and goes back if it fails.
/// </summary>
public sealed class VmUpgrader(
    IOrchestratorClient orchestrator, IVmManager vms, IVmUpgradeScripts scripts, IArtifactCacheService files,
    VmRepository repository, ILogger<VmUpgrader> logger) : BackgroundService
{
    private static readonly TimeSpan Interval = TimeSpan.FromSeconds(5);
    private readonly ConcurrentDictionary<string, Task> _working = new();
    private readonly ConcurrentDictionary<string, VmUpgradeJob> _jobs = new();

    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(Interval);
        while (await timer.WaitForNextTickAsync(ct))
        {
            if (orchestrator.VmUpgrades is not { } wanted) continue;
            foreach (var vm in vms.GetAllVms())
                if (!wanted.TryGetValue(vm.VmId, out var upgradeId))
                {
                    vm.Upgrade = null;
                    _jobs.TryRemove(vm.VmId, out _);
                }
                else if (!_working.ContainsKey(vm.VmId)) // each VM by itself: fetching files can take minutes
                {
                    var work = _working[vm.VmId] = LookAfterAsync(vm, upgradeId, ct);
                    _ = work.ContinueWith(_ => _working.TryRemove(vm.VmId, out Task? _), TaskScheduler.Default);
                }
        }
    }

    internal async Task LookAfterAsync(VmInstance vm, string upgradeId, CancellationToken ct)
    {
        await Task.Yield();
        if (vm.Upgrade?.Id != upgradeId) vm.Upgrade = null;
        // While the VM restarts nobody can look into it. What was seen last still counts.
        if (vm.Upgrade?.State is VmUpgradeState.Ready or VmUpgradeState.Failed || vm.Status != VmStatus.Running) return;

        try
        {
            if (!_jobs.TryGetValue(vm.VmId, out var job) || job.Id != upgradeId)
            {
                if (await orchestrator.GetVmUpgradeAsync(vm.VmId, ct) is not { } fetched || fetched.Id != upgradeId) return;
                job = _jobs[vm.VmId] = fetched;
            }
            // Not asked again: a VM whose helper program is broken now would never be done.
            if (vm.Upgrade?.State != VmUpgradeState.Checking && !await AdvanceScriptsAsync(vm, job, ct)) return;
            await CheckServicesAsync(vm, job);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            // Tried again. The orchestrator has the patience, and goes back when it is over.
            logger.LogWarning("VM {VmId}: its upgrade got no further this time: {Error}", vm.VmId, ex.Message);
        }
    }

    /// <summary>Whether the VM was restarted after the scripts, and its services are being checked.</summary>
    private async Task<bool> AdvanceScriptsAsync(VmInstance vm, VmUpgradeJob job, CancellationToken ct)
    {
        var look = await scripts.LookAsync(vm.VmId, job.Id, ct);
        if (look.State == ScriptsState.NotStarted)
        {
            await FetchFilesAsync(job, ct);
            await scripts.StartAsync(vm.VmId, job.Id, job.Steps, ct);
            logger.LogInformation("VM {VmId}: upgrade {UpgradeId} started, {Count} script(s)", vm.VmId, job.Id, job.Steps.Count);
            look = new ScriptsLook(ScriptsState.Running, 1);
        }
        if (look.State == ScriptsState.DoneAndRestarted && !look.ChecksBegun)
        {
            // The old services stay "ready" through a restart, so they are looked at anew.
            await SetServicesAsync(vm, job.Services);
            await scripts.NoteChecksBegunAsync(vm.VmId, job.Id, ct);
        }
        Note(vm, new VmUpgradeReport(job.Id, look.State switch
        {
            ScriptsState.Failed => VmUpgradeState.Failed,
            ScriptsState.Done => VmUpgradeState.ScriptsDone,
            ScriptsState.DoneAndRestarted => VmUpgradeState.Checking,
            _ => VmUpgradeState.Running,
        }, job.Steps.ElementAtOrDefault(look.Step - 1)?.Version, look.State == ScriptsState.Failed ? look.Output : null));
        return look.State == ScriptsState.DoneAndRestarted;
    }

    private async Task CheckServicesAsync(VmInstance vm, VmUpgradeJob job)
    {
        // The old ones are back: it failed, and this program was restarted before the orchestrator knew.
        if (!vm.Services.Select(What).SequenceEqual(CommandProcessorService.ToServiceStatuses(job.Services).Select(What)))
            Note(vm, vm.Upgrade! with { State = VmUpgradeState.Failed, Output = "The new version didn't get ready." });
        else if (vm.Services.All(s => s.Status == ServiceStatus.Ready))
            Note(vm, vm.Upgrade! with { State = VmUpgradeState.Ready });
        else if (vm.Services.Where(s => s.Status is ServiceStatus.TimedOut or ServiceStatus.Failed).ToList() is { Count: > 0 } broken)
        {
            var output = string.Join("\n", broken.Select(s =>
                $"{(s.Name == "System" ? "The VM's own system" : s.Name)} isn't ready{(s.StatusMessage is { Length: > 0 } why ? $": {why}" : ".")}"));
            await SetServicesAsync(vm, job.ServicesBefore);
            Note(vm, vm.Upgrade! with { State = VmUpgradeState.Failed, Output = output });
        }
    }

    private static object What(VmServiceModel s) => (s.Name, s.Port, s.CheckType, s.HttpPath, s.ExecCommand);

    private async Task SetServicesAsync(VmInstance vm, List<VmServiceDefinition> services)
    {
        vm.Services = CommandProcessorService.ToServiceStatuses(services);
        await repository.SaveVmAsync(vm);
    }

    private async Task FetchFilesAsync(VmUpgradeJob job, CancellationToken ct)
    {
        var architecture = ResourceDiscoveryService.GetArchitectureNormalised();
        var needed = job.Artifacts.Where(a =>
            a.Architecture == null || a.Architecture.Equals(architecture, StringComparison.OrdinalIgnoreCase)).ToList();
        await files.PrefetchAsync(needed, architecture, ct);
        foreach (var file in needed)
            if (await files.GetLocalPathAsync(file.Sha256, ct) == null)
                throw new InvalidOperationException($"the file {file.Name} could not be fetched");
    }

    private void Note(VmInstance vm, VmUpgradeReport report)
    {
        if (vm.Upgrade?.State != report.State)
            logger.LogInformation("VM {VmId}: upgrade {UpgradeId} is now {State}", vm.VmId, report.Id, report.State);
        vm.Upgrade = report;
    }
}
