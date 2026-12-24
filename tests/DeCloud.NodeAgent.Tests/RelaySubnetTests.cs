using System.Net;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// On a node with its own relay VM, the DHT and BlockStore get their address in
/// that relay's subnet. The relay refuses any other.
/// </summary>
public class RelaySubnetTests
{
    private const string RelayState =
        """{"tunnelIp":"10.20.237.254","relaySubnet":"10.20.237.0/24","authToken":"t","version":1}""";

    [Theory]
    [InlineData("dht", "10.20.237.199/24")]
    [InlineData("blockstore", "10.20.237.202/24")]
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
