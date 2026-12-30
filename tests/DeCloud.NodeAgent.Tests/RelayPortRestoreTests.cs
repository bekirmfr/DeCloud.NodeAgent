using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// A customer's custom port reaches a node behind a carrier's NAT through the
/// relay VM. A replaced relay VM has a new address and knows none of the ports.
/// </summary>
public sealed class RelayPortRestoreTests : IDisposable
{
    private const string RelayIp = "127.0.0.9";
    private readonly string _dir = Directory.CreateTempSubdirectory("relay-ports-").FullName;
    private readonly ConcurrentQueue<string> _iptables = new();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_relay_that_reports_in_gets_the_customers_ports_back(bool natRuleExists)
    {
        var commands = new Mock<ICommandExecutor>();
        commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) =>
            {
                if (command == "iptables") _iptables.Enqueue(arguments);
                return new CommandResult { ExitCode = 0 };
            });

        // Just started: running, but its address isn't in its record yet.
        var relay = new VmInstance
        {
            VmId = "relay-vm",
            Spec = new VmSpec { Id = "relay-vm", Role = VmRole.Relay },
            Status = VmStatus.Running,
        };
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(VmRole.Relay, VmStatus.Running)).Returns([relay]);
        vms.Setup(v => v.GetVmIpAddressAsync("relay-vm", It.IsAny<CancellationToken>())).ReturnsAsync(RelayIp);

        var ports = new PortMappingRepository(
            Path.Combine(_dir, "ports.db"), NullLogger<PortMappingRepository>.Instance);
        await ports.AddAsync(new PortMapping
        {
            VmId = "customer-vm",
            VmPrivateIp = "10.20.1.2",
            VmPort = 0,
            PublicPort = 40001,
            Protocol = PortProtocol.TCP,
        });

        var nat = new Mock<INatRuleManager>();
        nat.Setup(n => n.RuleExistsAsync(RelayIp, 51820, "udp", It.IsAny<CancellationToken>())).ReturnsAsync(natRuleExists);
        nat.Setup(n => n.AddPortForwardingAsync(RelayIp, 51820, "udp", It.IsAny<CancellationToken>())).ReturnsAsync(true);

        var controller = new RelayNatCallbackController(
            nat.Object,
            commands.Object,
            new PortForwardingManager(commands.Object, ports, vms.Object,
                Mock.Of<IObligationStateService>(), NullLogger<PortForwardingManager>.Instance),
            NullLogger<RelayNatCallbackController>.Instance)
        {
            ControllerContext = new ControllerContext { HttpContext = new DefaultHttpContext() },
        };

        var secret = File.ReadAllText("/etc/machine-id").Trim();
        var token = Convert.ToBase64String(HMACSHA256.HashData(
            Encoding.UTF8.GetBytes(secret), Encoding.UTF8.GetBytes($"relay-vm:{RelayIp}")));
        var answer = await controller.NatReady(
            new RelayNatNotification("relay-vm", RelayIp), token);

        Assert.IsType<OkObjectResult>(answer);
        var expected = $"-t nat -A DECLOUD_PORT_FWD -p tcp --dport 40001 -m addrtype --dst-type LOCAL -j DNAT --to-destination {RelayIp}:40001";
        for (var i = 0; i < 100 && !_iptables.Contains(expected); i++)
            await Task.Delay(50);

        Assert.Contains(expected, _iptables);
        Assert.Contains($"-A DECLOUD_FORWARD -p tcp -d {RelayIp} --dport 40001 -j ACCEPT", _iptables);
    }
}
