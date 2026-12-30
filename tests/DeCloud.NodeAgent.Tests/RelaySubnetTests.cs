using System.Net;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// The DHT and BlockStore get their address in the subnet of the node's relay, which
/// refuses any other. Two machines with one address push each other out of the relay.
/// </summary>
public class RelaySubnetTests
{
    private const string RelayState =
        """{"tunnelIp":"10.20.236.254","relaySubnet":"10.20.236.0/23","authToken":"t","version":1}""";

    [Theory]
    [InlineData("dht", "10.20.236.199/24")]
    [InlineData("blockstore", "10.20.236.202/24")]
    public async Task System_VMs_join_the_subnet_of_the_relay_next_to_them(string role, string address)
    {
        var config = await Provider(RelayState).TryGetAsync(role, CancellationToken.None);
        Assert.Equal(address, config?.TunnelIp);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("{}")]
    public async Task Without_a_known_subnet_they_wait(string? state) =>
        Assert.Null(await Provider(state).TryGetAsync("dht", CancellationToken.None));

    [Fact]
    public async Task Behind_a_relay_every_machine_has_an_address_of_its_own()
    {
        var taken = new HashSet<string> { "10.20.248.254", "10.20.248.199", "10.20.248.202" };
        for (var n = 1; n <= RelaySubnetLayout.MaxNodes; n++)
        {
            var node = $"10.20.248.{n}";
            Assert.True(taken.Add(node));
            foreach (var role in new[] { "dht", "blockstore" })
            {
                var address = (await Behind(node).TryGetAsync(role, CancellationToken.None))?.TunnelIp.Split('/')[0];
                Assert.Matches(@"^10\.20\.249\.([1-9]|[1-9]\d|1\d\d|2[0-4]\d|25[0-4])$", address);
                Assert.True(taken.Add(address!), $"{address} is given twice");
            }
        }
    }

    [Theory]
    [InlineData("10.20.248.127")]
    [InlineData("10.20.249.2")]
    [InlineData("10.20.0.2")]
    public async Task An_address_that_no_node_can_have_gives_none(string node) =>
        Assert.Null(await Behind(node).TryGetAsync("dht", CancellationToken.None));

    private static NodeRelayConfigProvider Behind(string node)
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator.Setup(o => o.GetLastHeartbeat()).Returns(new HeartbeatDto
        {
            Heartbeat = new Heartbeat
            {
                CgnatInfo = new CgnatNodeInfo { TunnelIp = node, WireGuardConfig = "PublicKey = key\nEndpoint = 198.51.100.1:51820" },
            },
        });
        return new NodeRelayConfigProvider(
            orchestrator.Object, Mock.Of<IPortForwardingManager>(), Mock.Of<IObligationStateService>(),
            new HttpClient(new RelayStatus()), NullLogger<NodeRelayConfigProvider>.Instance);
    }

    private static NodeRelayConfigProvider Provider(string? relayState)
    {
        var ports = new Mock<IPortForwardingManager>();
        ports.Setup(p => p.GetRelayVmIpAsync(It.IsAny<CancellationToken>())).ReturnsAsync("192.168.122.5");
        var states = new Mock<IObligationStateService>();
        states.Setup(s => s.GetStateJsonAsync("relay", It.IsAny<CancellationToken>())).ReturnsAsync(relayState);
        return new NodeRelayConfigProvider(
            Mock.Of<IOrchestratorClient>(), ports.Object, states.Object,
            new HttpClient(new RelayStatus()), NullLogger<NodeRelayConfigProvider>.Instance);
    }

    private sealed class RelayStatus : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"wireguard_public_key":"key"}"""),
            });
    }
}
