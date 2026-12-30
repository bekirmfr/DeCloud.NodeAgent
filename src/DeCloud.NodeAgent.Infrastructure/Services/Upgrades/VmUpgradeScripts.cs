using System.Text;
using System.Text.RegularExpressions;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.Shared.Contracts;

namespace DeCloud.NodeAgent.Infrastructure.Services.Upgrades;

public enum ScriptsState { NotStarted, Running, Failed, Done, DoneAndRestarted }

/// <param name="Step">The script that runs or ran last, counted from 1. 0 before the first.</param>
/// <param name="Output">The last lines that the scripts wrote.</param>
/// <param name="ChecksBegun">See <see cref="IVmUpgradeScripts.NoteChecksBegunAsync"/>.</param>
public sealed record ScriptsLook(ScriptsState State, int Step = 0, string Output = "", bool ChecksBegun = false);

/// <summary>Runs the scripts of an upgrade inside a VM. Throws if its helper program doesn't answer.</summary>
public interface IVmUpgradeScripts
{
    Task<ScriptsLook> LookAsync(string vmId, string upgradeId, CancellationToken ct);
    Task StartAsync(string vmId, string upgradeId, IReadOnlyList<VmUpgradeStep> steps, CancellationToken ct);

    /// <summary>Writes into the VM that its services are being checked, so that it isn't begun again.</summary>
    Task NoteChecksBegunAsync(string vmId, string upgradeId, CancellationToken ct);
}

/// <summary>
/// The scripts run in the VM on their own: neither a restart of this program nor one of the VM's
/// helper program (a script may update it) ends them. The VM itself keeps how far they are.
/// </summary>
public sealed partial class VmUpgradeScripts(IQmpClient guest) : IVmUpgradeScripts
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(30);

    /// <summary>Another one only in tests.</summary>
    internal string Root { get; init; } = "/var/lib/decloud/upgrade";

    public async Task<ScriptsLook> LookAsync(string vmId, string upgradeId, CancellationToken ct)
    {
        var (_, output) = await guest.RunInGuestAsync(vmId, $"cd {Folder(upgradeId)} 2>/dev/null || exit 0\n{HowFar}", Patience, ct);
        var said = output.Split('\n').Select(l => l.Split(' ', 2)).Where(l => l.Length == 2)
            .ToLookup(l => l[0], l => l[1].Trim());
        return new ScriptsLook(
            said["state"].FirstOrDefault() switch
            {
                "running" => ScriptsState.Running,
                "failed" => ScriptsState.Failed,
                "done" => ScriptsState.Done,
                "restarted" => ScriptsState.DoneAndRestarted,
                _ => ScriptsState.NotStarted,
            },
            int.TryParse(said["step"].FirstOrDefault(), out var step) ? step : 0,
            said["log"].FirstOrDefault() is { Length: > 0 } log ? Encoding.UTF8.GetString(Convert.FromBase64String(log)).Trim() : "",
            said["checks"].Any());
    }

    public async Task StartAsync(string vmId, string upgradeId, IReadOnlyList<VmUpgradeStep> steps, CancellationToken ct)
    {
        var folder = Folder(upgradeId);
        // One by one: all together could be too long for one call.
        for (var i = 0; i < steps.Count; i++)
            await RunAsync($"umask 077; mkdir -p {folder} && cd {folder} && echo {Encoded(Runnable(steps[i].Script))} | base64 -d >step-{i + 1} && chmod 700 step-{i + 1}");
        await RunAsync($"cd {folder} && echo {Encoded(Runner(folder, steps.Count))} | base64 -d >run && {Start(folder)}");

        async Task RunAsync(string script)
        {
            var (exitCode, output) = await guest.RunInGuestAsync(vmId, script, Patience, ct);
            if (exitCode != 0) throw new InvalidOperationException($"The upgrade could not be started in the VM: {output.Trim()}");
        }
    }

    public Task NoteChecksBegunAsync(string vmId, string upgradeId, CancellationToken ct) =>
        guest.RunInGuestAsync(vmId, $"cd {Folder(upgradeId)} && : >checks && sync", Patience, ct);

    /// <summary>The id ends up in scripts that run as root.</summary>
    private string Folder(string upgradeId) =>
        IdPattern().IsMatch(upgradeId) ? $"{Root}/{upgradeId}" : throw new FormatException("Not an id");

    [GeneratedRegex(@"^[A-Za-z0-9-]{1,64}\z")]
    private static partial Regex IdPattern();

    /// <summary>A script that doesn't say what runs it is run by sh, and ends at its first error.</summary>
    internal static string Runnable(string script)
    {
        script = script.Replace("\r\n", "\n");
        return (script.StartsWith("#!") ? script : "#!/bin/sh -e\n" + script) + "\n";
    }

    // The folder "started" can be made only once, so the scripts never run twice, even if this
    // program stops right after starting them. "boot" says that the scripts have begun.
    internal static string Runner(string folder, int steps) => $"""
        cd {folder} && mkdir started 2>/dev/null || exit 0
        export HOME=/root DEBIAN_FRONTEND=noninteractive PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
        echo $$ >pid
        cat /proc/sys/kernel/random/boot_id >boot
        step=1; code=0
        while [ $step -le {steps} ] && [ $code -eq 0 ]; do
          echo $step >step
          (cd /root 2>/dev/null; {folder}/step-$step) </dev/null >>log 2>&1
          code=$?
          step=$((step + 1))
        done
        sync
        echo $code >exit.new; mv exit.new exit; sync

        """;

    private static string Start(string folder) => $$"""
        { if command -v systemd-run >/dev/null; then systemd-run -q --unit=decloud-upgrade-$(basename {{folder}}) sh {{folder}}/run
        else setsid sh {{folder}}/run </dev/null >/dev/null 2>&1 & fi; } || exit 1
        for i in 1 2 3 4 5 6 7 8 9 10; do [ -s boot ] && exit 0; sleep 1; done
        echo "nothing started"; exit 1
        """;

    // Without "exit" and without a process, the VM went off in the middle of a script.
    internal const string HowFar = """
        [ -s boot ] || exit 0
        [ "$(cat boot)" = "$(cat /proc/sys/kernel/random/boot_id)" ] && same=1 || same=
        if [ ! -s exit ] && [ -n "$same" ] && kill -0 "$(cat pid)" 2>/dev/null; then echo "state running"
        elif [ ! -s exit ]; then
          echo "state failed"
          [ -n "$same" ] || echo "The VM restarted while the script ran." >>log
        elif [ "$(cat exit)" != 0 ]; then echo "state failed"
        elif [ -n "$same" ]; then echo "state done"
        else echo "state restarted"; fi
        [ -s step ] && echo "step $(cat step)"
        [ -e checks ] && echo "checks begun"
        [ -s log ] && echo "log $(tail -n 20 log | tail -c 2000 | base64 | tr -d '\n')"
        exit 0
        """;

    private static string Encoded(string text) => Convert.ToBase64String(Encoding.UTF8.GetBytes(text));
}
