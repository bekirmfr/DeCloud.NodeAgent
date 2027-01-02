using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class LineSharingTests
{
    private static readonly VmNetworkPlan Up10 = new(10, 1), Up50 = new(50, 5), NoLimit = new(null, 20);

    private readonly List<string> _calls = [];
    private readonly Dictionary<string, string> _cards = [];
    private readonly List<VmInstance> _vms = [];
    private string? _tcSays;
    private readonly LineSpeed _speed = new(
        Microsoft.Extensions.Options.Options.Create(new LibvirtVmManagerOptions { VmStoragePath = Directory.CreateTempSubdirectory("line").FullName }),
        NullLogger<LineSpeed>.Instance);

    private LineSharing Sharing()
    {
        var executor = new Mock<ICommandExecutor>();
        executor.Setup(e => e.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) =>
            {
                if (command == "virsh")
                    return new CommandResult { StandardOutput = _cards.TryGetValue(arguments.Split(' ')[1], out var name)
                        ? $" Interface   Type      Source    Model    MAC\n---\n {name}       network   default   virtio   52:54:00:00:00:01\n" : " -  network  default  virtio  52:54:00:00:00:01" };
                _calls.Add($"{command} {(arguments.StartsWith("-batch") ? File.ReadAllText(arguments.Split(' ')[1]) : arguments)}");
                return arguments.StartsWith("-batch") && _tcSays != null
                    ? new CommandResult { ExitCode = 1, StandardError = _tcSays } : new CommandResult();
            });
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(It.IsAny<VmRole?>(), It.IsAny<VmStatus?>())).Returns(() => _vms);
        return new LineSharing(Mock.Of<IOrchestratorClient>(), vms.Object, executor.Object, _speed, NullLogger<LineSharing>.Instance);
    }

    private void Vm(string id, string? card, VmCategory category = VmCategory.Tenant)
    {
        _vms.Add(new VmInstance { VmId = id, Spec = new VmSpec { Id = id, Category = category } });
        if (card != null) _cards[id] = card;
    }

    private static string Class(string rules, string queue, string id) =>
        rules.Split('\n').Single(l => l.StartsWith($"class add dev {queue} ") && l.Contains($" classid {id} "));

    [Fact]
    public void A_full_line_is_shared_by_plan_and_nobody_gets_more_than_the_plan()
    {
        var rules = LineSharing.Rules((95_000_000, 19_000_000), [new("vnet0", Up10), new("vnet1", Up50), new("vnet2", NoLimit)]);

        // In 26 parts.
        Assert.Contains("rate 95000000bit", Class(rules, "vms-in", "1:1"));
        Assert.Contains("rate 3653846bit ceil 10000000bit", Class(rules, "vms-in", "1:2"));
        Assert.Contains("rate 18269230bit ceil 50000000bit", Class(rules, "vms-in", "1:3"));
        Assert.Contains("rate 73076920bit ceil 95000000bit", Class(rules, "vms-in", "1:4"));
        // The other direction is slower than a plan: the line is the limit then.
        Assert.Contains("ceil 19000000bit", Class(rules, "vms-out", "1:3"));
        Assert.Contains("filter add dev vnet1 ingress protocol all prio 2 u32 match u32 0 0 action skbedit priority 1:3 pipe action mirred egress redirect dev vms-out", rules);
    }

    [Fact]
    public void Without_a_measured_line_only_the_plans_count()
    {
        var rules = LineSharing.Rules((LearnedLimit.Unknown, LearnedLimit.Unknown), [new("vnet0", Up10), new("vnet1", NoLimit)]);

        Assert.Contains("rate 10000000bit ceil 10000000bit", Class(rules, "vms-in", "1:2"));
        Assert.Contains("ceil 10000000000bit", Class(rules, "vms-in", "1:3"));
    }

    [Theory]
    [InlineData(200, 50, 45_125_000)]    // less than it can send, so that the nodes behind it wait for their turn before it
    [InlineData(20, 50, 19_000_000)]     // the download is the slower one: nothing to do
    [InlineData(200, null, 190_000_000)] // not measured
    public async Task A_relay_gets_a_bit_less_than_it_can_send_and_no_other_vm_does(int down, int? up, long most)
    {
        Vm("relay", "vnet0", VmCategory.System); Vm("store", "vnet1", VmCategory.System);
        _vms[0].Spec.Role = VmRole.Relay;
        var network = new NodeNetwork(down * 1_000_000L, up * 1_000_000L, []);
        await Sharing().ShareAsync(network, [("vnet0", "5"), ("vnet1", "6")], default);

        var rules = _calls.Single(c => c.Contains("qdisc add"));
        Assert.Contains($"ceil {most}bit", Class(rules, "vms-in", "1:2"));
        Assert.Contains($"ceil {down * 950_000L}bit", Class(rules, "vms-in", "1:3"));
        Assert.Equal(Class(rules, "vms-out", "1:2").Replace("1:2", "1:3"), Class(rules, "vms-out", "1:3"));
    }

    [Fact]
    public async Task A_vm_nobody_named_gets_the_slowest_plan_and_the_nodes_own_work_no_limit()
    {
        Vm("known", "vnet0"); Vm("unknown", "vnet1"); Vm("store", "vnet2", VmCategory.System); Vm("off", null);
        await Sharing().ShareAsync(new NodeNetwork(null, null, new() { ["known"] = Up50 }),
            [("vnet0", "5"), ("vnet1", "6"), ("vnet2", "7")], default);

        var rules = _calls.Single(c => c.Contains("qdisc add"));
        Assert.Contains("ceil 50000000bit", Class(rules, "vms-in", "1:2"));
        Assert.Contains("ceil 10000000bit", Class(rules, "vms-in", "1:3"));
        Assert.Contains("ceil 10000000000bit", Class(rules, "vms-in", "1:4"));
        Assert.DoesNotContain("1:5", rules);
    }

    [Theory]
    [InlineData(ServiceStatus.Ready)]
    [InlineData(ServiceStatus.TimedOut)]
    public async Task The_limit_starts_when_the_setup_is_over(ServiceStatus over)
    {
        Vm("new", "vnet0");
        var system = new VmServiceModel { Name = "System", Status = ServiceStatus.Checking };
        _vms[0].Services.Add(system);
        var sharing = Sharing();
        var network = new NodeNetwork(100_000_000, 100_000_000, new() { ["new"] = Up10 });

        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Contains("ceil 95000000bit", Class(_calls.Single(c => c.Contains("qdisc add")), "vms-in", "1:2"));

        _calls.Clear();
        system.Status = over;
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Contains("ceil 10000000bit", Class(_calls.Single(c => c.Contains("qdisc add")), "vms-in", "1:2"));
    }

    [Fact]
    public async Task Nothing_is_touched_until_something_changes()
    {
        Vm("a", "vnet0");
        var sharing = Sharing();
        var network = new NodeNetwork(100_000_000, 100_000_000, new() { ["a"] = Up10 });
        await sharing.ShareAsync(network, [("vnet0", "5")], default);

        _calls.Clear();
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        await sharing.ShareAsync(network, [("vnet0", "5"), ("vnet9", "9")], default); // not a VM that we know
        Assert.Empty(_calls);

        await sharing.ShareAsync(network, [("vnet0", "8")], default); // the VM was off and has a new card
        Assert.Contains(_calls, c => c.Contains("qdisc add"));
    }

    [Fact]
    public async Task If_it_fails_the_vms_keep_their_network_and_it_is_tried_again()
    {
        Vm("a", "vnet0");
        _tcSays = "Error: Specified qdisc kind is unknown.";
        var sharing = Sharing();
        var network = new NodeNetwork(100_000_000, 100_000_000, new() { ["a"] = Up10 });
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Equal(["tc qdisc del dev vnet0 clsact", "ip link del vms-in", "ip link del vms-out"], _calls.TakeLast(3));

        (_tcSays, var before) = (null, _calls.Count);
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Contains("qdisc add", _calls.Last());
        Assert.True(_calls.Count > before);
    }

    [Fact]
    public async Task A_learned_speed_changes_the_queues_and_doesnt_set_them_up_again()
    {
        Vm("a", "vnet0");
        var sharing = Sharing();
        var network = new NodeNetwork(2_000_000, 100_000_000, new() { ["a"] = Up10 });
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Contains("ceil 1900000bit", Class(_calls.Single(c => c.Contains("qdisc add")), "vms-in", "1:2"));

        _calls.Clear();
        _speed.Downloaded(20_000_000);
        await sharing.ShareAsync(network, [("vnet0", "5")], default);

        var change = Assert.Single(_calls);
        Assert.Contains("class change dev vms-in parent 1: classid 1:1 htb rate 19000000bit", change);
        Assert.Contains("ceil 10000000bit", change.Split('\n').Single(l => l.StartsWith("class change dev vms-in ") && l.Contains("classid 1:2")));
        Assert.DoesNotContain("qdisc", change);
    }

    [Fact]
    public async Task If_the_queues_are_gone_they_are_set_up_again()
    {
        Vm("a", "vnet0");
        var sharing = Sharing();
        var network = new NodeNetwork(2_000_000, 2_000_000, new() { ["a"] = Up10 });
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        _speed.Downloaded(20_000_000);
        _tcSays = "Error: Cannot find device";
        await sharing.ShareAsync(network, [("vnet0", "5")], default);

        _tcSays = null;
        _calls.Clear();
        await sharing.ShareAsync(network, [("vnet0", "5")], default);
        Assert.Contains(_calls, c => c.Contains("qdisc add"));
    }
}
