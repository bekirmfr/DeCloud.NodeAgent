using System.Net;
using System.Text;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>The firewall holds the rules of the ports that are open now, and no others.</summary>
public sealed class PortForwardingRulesTests : IDisposable
{
    private const string TunnelIp = "10.20.1.2";
    private readonly string _dir = Directory.CreateTempSubdirectory("port-rules-").FullName;
    private readonly List<string> _iptables = [];
    private readonly Mock<IVmManager> _vms = new();
    private readonly PortMappingRepository _ports;
    private readonly PortForwardingManager _manager;
    private string _forwardChain = "";

    public PortForwardingRulesTests()
    {
        var commands = new Mock<ICommandExecutor>();
        commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) =>
            {
                if (command == "iptables") _iptables.Add(arguments);
                return new CommandResult { ExitCode = 0, StandardOutput = arguments == "-S FORWARD" ? _forwardChain : "" };
            });
        _vms.Setup(v => v.GetAllVms(VmRole.Relay, VmStatus.Running)).Returns([]);
        _ports = new PortMappingRepository(Path.Combine(_dir, "ports.db"), NullLogger<PortMappingRepository>.Instance);
        _manager = new PortForwardingManager(commands.Object, _ports, _vms.Object,
            Mock.Of<IObligationStateService>(), NullLogger<PortForwardingManager>.Instance);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public async Task Reconciling_starts_from_empty_chains()
    {
        await _ports.AddAsync(new PortMapping
        {
            VmId = "vm", VmPrivateIp = "192.168.122.50", VmPort = 22, PublicPort = 40001, Protocol = PortProtocol.TCP,
        });

        await _manager.ReconcileRulesAsync();

        var emptied = _iptables.IndexOf("-F DECLOUD_FORWARD");
        var added = _iptables.IndexOf("-A DECLOUD_FORWARD -p tcp -d 192.168.122.50 --dport 22 -j ACCEPT");
        Assert.InRange(emptied, 0, added);
        Assert.Contains("-I FORWARD 1 -j DECLOUD_FORWARD", _iptables);
    }

    [Fact]
    public async Task Old_port_rules_leave_the_general_chain_and_nothing_else_does()
    {
        _forwardChain = """
            -P FORWARD ACCEPT
            -A FORWARD -j DECLOUD_FORWARD
            -A FORWARD -d 192.168.122.50/32 -p tcp -m tcp --dport 22 -j ACCEPT
            -A FORWARD -d 192.168.122.51/32 -p udp -m udp --dport 5353 -j ACCEPT
            -A FORWARD -d 192.168.122.60/32 -p udp -m udp --dport 51820 -j ACCEPT
            -A FORWARD -d 192.168.122.50/32 -p tcp -m tcp --dport 22 -j DROP
            -A FORWARD -d 192.168.1.10/32 -p tcp -m tcp --dport 22 -j ACCEPT
            -A FORWARD -i wg-relay -o virbr0 -j ACCEPT
            -A FORWARD -j LIBVIRT_FWI
            """;

        await _manager.ReconcileRulesAsync();

        Assert.Equal(
            ["-D FORWARD -d 192.168.122.50/32 -p tcp -m tcp --dport 22 -j ACCEPT",
             "-D FORWARD -d 192.168.122.51/32 -p udp -m udp --dport 5353 -j ACCEPT"],
            _iptables.Where(a => a.StartsWith("-D FORWARD -d")));
    }

    [Fact]
    public async Task Closing_a_relayed_port_also_closes_it_in_the_relay_VM()
    {
        const string relayIp = "127.0.0.19";
        _vms.Setup(v => v.GetAllVms(VmRole.Relay, VmStatus.Running)).Returns([new VmInstance
        {
            VmId = "relay-vm", Status = VmStatus.Running,
            Spec = new VmSpec { Id = "relay-vm", Role = VmRole.Relay, IpAddress = relayIp },
        }]);
        using var relay = new HttpListener();
        relay.Prefixes.Add($"http://{relayIp}:8080/");
        relay.Start();
        var asked = Task.Run(async () =>
        {
            var call = await relay.GetContextAsync();
            var body = await new StreamReader(call.Request.InputStream, Encoding.UTF8).ReadToEndAsync();
            call.Response.Close();
            return $"{call.Request.Url!.AbsolutePath} {body}";
        });

        Assert.True(await _manager.RemoveForwardingAsync(TunnelIp, 0, 40001, PortProtocol.TCP));

        Assert.Equal("""/api/relay/remove-port-forward {"public_port":40001,"protocol":"tcp"}""",
            await asked.WaitAsync(TimeSpan.FromSeconds(10)));
        Assert.Contains($"-t nat -D DECLOUD_PORT_FWD -p tcp --dport 40001 -m addrtype --dst-type LOCAL -j DNAT --to-destination {relayIp}:40001", _iptables);
        Assert.Contains($"-D DECLOUD_FORWARD -p tcp -d {relayIp} --dport 40001 -j ACCEPT", _iptables);
    }
}
