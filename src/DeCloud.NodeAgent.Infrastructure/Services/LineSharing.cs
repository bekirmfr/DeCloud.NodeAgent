using System.Diagnostics;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Shares this node's line among its VMs. A VM never gets more than its customer chose, and when the
/// line is full, each gets a part by its plan (<see cref="NodeNetwork"/>). What one doesn't use, the
/// others get.
///
/// Linux does it, outside the VMs (tc): everything that goes to or from a VM's network card takes a
/// detour through one queue for each direction. How much goes through both is what the node learns from
/// the VMs' own traffic (<see cref="LineSpeed"/>).
/// </summary>
public sealed partial class LineSharing(
    IOrchestratorClient orchestrator, IVmManager vms, ICommandExecutor executor, LineSpeed speed, ILogger<LineSharing> logger) : BackgroundService
{
    private static readonly TimeSpan Interval = TimeSpan.FromSeconds(1);
    /// <summary>So many intervals until it looks for new VMs and plans, and until it saves what it learned.</summary>
    private const int Look = 15, Save = 60;
    private const string Bridge = "virbr0", ThisNode = "192.168.122.1";
    private const string ToVms = "vms-in", FromVms = "vms-out";

    /// <summary>
    /// A relay sends on what it gets, so it may get a bit less than it can send. Then what is too much
    /// waits before the relay, where each node behind it has a tunnel of its own and so an equal turn.
    /// After the relay, all that goes to the server is in one tunnel, and the loudest node would win.
    /// </summary>
    private const double RelayTakes = 0.95;

    /// <summary>A customer's VM that the orchestrator didn't name yet gets the slowest plan, not an unlimited one.</summary>
    private static readonly VmNetworkPlan Slowest = new(10, 1);

    /// <summary>The node's own work, such as VM copies: as much as a big plan, and without a limit of its own.</summary>
    private static readonly VmNetworkPlan OwnWork = new(null, 10);

    /// <summary>
    /// What a VM fetches from this node itself never sees the line: its installation files and the shared
    /// graphics card. Websites that visitors open through this node do, and come from other ports.
    /// </summary>
    private static readonly int[] OwnPorts = [5100, GpuProxyService.DefaultPort];

    internal sealed record Card(string Device, VmNetworkPlan Plan, bool IsRelay = false);

    /// <summary>What was asked for when nothing was left to do; which cards are shared; why that failed.</summary>
    private string? _settled, _applied, _problem;
    private List<Card> _cards = [];
    private (long Down, long Up) _limits;
    private (long Got, long Sent, long At)? _counted;

    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(Interval);
        for (var tick = 1; await timer.WaitForNextTickAsync(ct); tick++)
            try
            {
                if (tick % Look == 0 && orchestrator.Network is { } network) await ShareAsync(network, Devices(), ct);
                await LearnAsync(ct);
                if (tick % Save == 0) speed.Save();
            }
            catch (Exception ex) when (!ct.IsCancellationRequested)
            {
                logger.LogWarning(ex, "The network line could not be shared among the VMs");
            }
    }

    private async Task LearnAsync(CancellationToken ct)
    {
        if (_applied == null || _cards.Count == 0)
        {
            _counted = null;
            return;
        }
        var ping = await PingAsync(orchestrator.Host);
        var (got, sent, at) = (Passed(ToVms), Passed(FromVms), Stopwatch.GetTimestamp());
        if (_counted is { } before)
        {
            var seconds = Stopwatch.GetElapsedTime(before.At, at).TotalSeconds;
            var (down, up) = ((got - before.Got) * 8 / seconds, (sent - before.Sent) * 8 / seconds);
            speed.Next(down, up, ping);
            logger.LogDebug("Line: {Down:F1}/{Up:F1} Mbps, ping {Ping:F0} ms, now at most {MostDown:F1}/{MostUp:F1} Mbps",
                down / 1e6, up / 1e6, ping, speed.Limits.Down / 1e6, speed.Limits.Up / 1e6);
            await ChangeAsync(ct);
        }
        _counted = (got, sent, at);

        static long Passed(string queue) => long.Parse(File.ReadAllText($"/sys/class/net/{queue}/statistics/tx_bytes"));
    }

    /// <summary>To the orchestrator: every node reaches it, and only changes count, so it may be far away.</summary>
    private static async Task<double?> PingAsync(string host)
    {
        try
        {
            using var ping = new Ping();
            var clock = Stopwatch.StartNew();
            return (await ping.SendPingAsync(host, 1000)) is { Status: IPStatus.Success } ? clock.Elapsed.TotalMilliseconds : null;
        }
        catch (Exception ex) when (ex is PingException or SocketException)
        {
            return null;
        }
    }

    /// <summary>The network cards of running VMs. The number tells a new card with an old name from the old one.</summary>
    private static List<(string Name, string Number)> Devices()
    {
        var folder = $"/sys/class/net/{Bridge}/brif";
        return Directory.Exists(folder)
            ? [.. Directory.GetDirectories(folder).Select(d => Path.GetFileName(d)!).Order()
                .Select(name => (name, File.ReadAllText($"/sys/class/net/{name}/ifindex").Trim()))]
            : [];
    }

    /// <param name="devices">What is on the VMs' bridge now.</param>
    internal async Task ShareAsync(NodeNetwork network, List<(string Name, string Number)> devices, CancellationToken ct)
    {
        speed.Tested(network);
        var all = vms.GetAllVms();
        var asked = $"{string.Join(' ', devices)} " +
            string.Join(' ', network.Vms.OrderBy(v => v.Key)) + string.Join(' ', all.Where(IsBeingSetUp).Select(v => v.VmId).Order());
        if (asked == _settled)
        {
            await ChangeAsync(ct);
            return;
        }

        var cards = new List<Card>();
        foreach (var vm in all)
        {
            var list = await executor.ExecuteAsync("virsh", $"domiflist {vm.VmId}", ct);
            var name = list.Success ? DeviceName().Match(list.StandardOutput).Value : "";
            if (devices.Any(d => d.Name == name))
                cards.Add(new Card(name, PlanOf(vm, network), vm.Spec.Role == VmRole.Relay));
        }

        // A VM that is only just starting may be on the bridge and not known yet: look again next time.
        var complete = cards.Count == devices.Count;
        var wanted = $"{string.Join(' ', devices.Where(d => cards.Any(c => c.Device == d.Name)))}\n{string.Join('\n', cards)}";
        if (wanted == _applied)
        {
            _settled = complete ? asked : null;
            await ChangeAsync(ct);
            return;
        }

        _applied = _settled = null;
        _counted = null;
        await TakeAwayAsync(devices, ct);
        var limits = speed.Limits;
        var problem = await SetUpAsync(Rules(limits, cards), ct);
        if (problem == null)
        {
            (_applied, _cards, _limits) = (wanted, cards, limits);
            _settled = complete ? asked : null;
            logger.LogInformation("Network line of {Down}/{Up} Mbps shared among {Vms}",
                limits.Down / 1_000_000, limits.Up / 1_000_000,
                string.Join(", ", cards.Select(c => $"{c.Device} ({c.Plan.MaxMbps?.ToString() ?? "no"} Mbps limit, share {c.Plan.Share})")));
        }
        else
        {
            // VMs without a limit are better than VMs without a network.
            await TakeAwayAsync(devices, ct);
            if (problem != _problem) logger.LogWarning("The VMs have no network limits: {Problem}", problem);
        }
        _problem = problem;
    }

    /// <summary>Gives the queues that are there their new limits. Nothing that is on its way gets lost.</summary>
    private async Task ChangeAsync(CancellationToken ct)
    {
        var limits = speed.Limits;
        if (_applied == null || limits == _limits) return;
        var failed = await BatchAsync(Classes("change", limits, _cards), ct);
        if (failed == null)
        {
            _limits = limits;
            return;
        }
        // Somebody else took the queues away. The next look sets them up again.
        logger.LogWarning("The VMs' network limits could not be changed: {Problem}", failed);
        _applied = _settled = null;
    }

    private static VmNetworkPlan PlanOf(VmInstance vm, NodeNetwork network)
    {
        if (vm.Spec.Category == VmCategory.System) return OwnWork;
        var plan = network.Vms.GetValueOrDefault(vm.VmId, Slowest);
        return IsBeingSetUp(vm) ? plan with { MaxMbps = null } : plan;
    }

    /// <summary>
    /// A new VM installs its programs as fast as the line allows, with no more than its part when that is
    /// full. It ends when the VM is ready or the time for that is over, so a VM can't stay in it.
    /// </summary>
    private static bool IsBeingSetUp(VmInstance vm) =>
        vm.Services.Find(s => s.Name == "System") is { Status: ServiceStatus.Pending or ServiceStatus.Checking };

    private async Task TakeAwayAsync(List<(string Name, string Number)> devices, CancellationToken ct)
    {
        // First the detours, then what they lead to. What isn't there needs no removing.
        foreach (var (name, _) in devices) await executor.ExecuteAsync("tc", $"qdisc del dev {name} clsact", ct);
        foreach (var queue in new[] { ToVms, FromVms }) await executor.ExecuteAsync("ip", $"link del {queue}", ct);
    }

    private async Task<string?> SetUpAsync(string rules, CancellationToken ct)
    {
        foreach (var queue in new[] { ToVms, FromVms })
            foreach (var step in new[] { $"link add {queue} type ifb", $"link set {queue} up" })
                if (await executor.ExecuteAsync("ip", step, ct) is { Success: false } failed) return failed.StandardError.Trim();

        return await BatchAsync(rules, ct);
    }

    private async Task<string?> BatchAsync(string rules, CancellationToken ct)
    {
        var file = Path.GetTempFileName();
        try
        {
            await File.WriteAllTextAsync(file, rules, ct);
            var run = await executor.ExecuteAsync("tc", $"-batch {file}", ct);
            return run.Success ? null : run.StandardError.Trim();
        }
        finally
        {
            File.Delete(file);
        }
    }

    /// <summary>The commands for tc.</summary>
    internal static string Rules((long Down, long Up) limits, List<Card> cards)
    {
        var rules = new StringBuilder();
        foreach (var card in cards) rules.Append($"qdisc add dev {card.Device} clsact\n");
        foreach (var queue in new[] { ToVms, FromVms }) rules.Append($"qdisc add dev {queue} root handle 1: htb\n");
        rules.Append(Classes("add", limits, cards));
        // Seen from the network card, what goes to the VM is leaving.
        Lead(ToVms, "egress", "src {0}/32 match ip sport {1} 0xffff");
        Lead(FromVms, "ingress", "dst {0}/32 match ip dport {1} 0xffff");
        return rules.ToString();

        void Lead(string queue, string way, string own)
        {
            for (var i = 0; i < cards.Count; i++)
            {
                var (device, id) = (cards[i].Device, Id(i));
                rules.Append($"qdisc add dev {queue} parent {id} fq_codel\n");
                foreach (var port in OwnPorts)
                    rules.Append($"filter add dev {device} {way} protocol ip prio 1 u32 match ip {string.Format(own, ThisNode, port)} flowid 1:1\n");
                rules.Append($"filter add dev {device} {way} protocol all prio 2 u32 match u32 0 0 " +
                             $"action skbedit priority {id} pipe action mirred egress redirect dev {queue}\n");
            }
        }
    }

    private static string Id(int card) => $"1:{card + 2:x}";

    /// <param name="what">"add" or "change".</param>
    private static string Classes(string what, (long Down, long Up) limits, List<Card> cards)
    {
        var rules = new StringBuilder();
        Add(ToVms, limits.Down);
        Add(FromVms, limits.Up);
        return rules.ToString();

        void Add(string queue, long line)
        {
            var shares = cards.Sum(c => c.Plan.Share);
            rules.Append($"class {what} dev {queue} parent 1: classid 1:1 htb rate {line}bit {Burst(line)} quantum 60000\n");
            for (var i = 0; i < cards.Count; i++)
            {
                var (_, plan, isRelay) = cards[i];
                var most = Math.Min(line, plan.MaxMbps * 1_000_000L ?? line);
                if (isRelay && queue == ToVms) most = Math.Min(most, (long)(limits.Up * RelayTakes));
                var part = Math.Clamp(line / shares * plan.Share, 8000, most);
                rules.Append($"class {what} dev {queue} parent 1:1 classid {Id(i)} htb rate {part}bit ceil {most}bit {Burst(most)} quantum {1514 * plan.Share}\n");
            }
        }

        // What may go out at once: 5 ms worth, or fast lines wait for the clock more than they send.
        static string Burst(long rate)
        {
            var bytes = Math.Max(rate / 8 / 200, 16_000);
            return $"burst {bytes}b cburst {bytes}b";
        }
    }

    [GeneratedRegex(@"\bvnet\d+\b")]
    private static partial Regex DeviceName();
}
