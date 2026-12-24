using System.Net;
using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// The watcher in a system VM restarts the program when its address changes, and
/// leaves it alone on any answer but 200. A missing relay is not a new address.
/// </summary>
public class ObligationEnvironmentTests
{
    private const string Template =
        """{"variables":[{"name":"BLOCKSTORE_ADVERTISE_IP","kind":"Dynamic","scope":"Restart"}]}""";

    [Fact]
    public async Task While_the_relay_is_gone_the_VM_is_told_to_ask_again()
    {
        var result = Assert.IsType<ObjectResult>(await Ask(relay: null));
        Assert.Equal(StatusCodes.Status503ServiceUnavailable, result.StatusCode);
    }

    [Fact]
    public async Task With_a_relay_the_VM_gets_its_address()
    {
        var result = Assert.IsType<OkObjectResult>(await Ask(
            new NodeRelayConfig("192.168.122.5:51820", "key", "http://192.168.122.5:8080", "10.20.248.202/24", 1420)));
        var environment = Assert.IsType<ObligationEnvironment>(result.Value);
        Assert.Equal("10.20.248.202", environment.Values["BLOCKSTORE_ADVERTISE_IP"]);
    }

    private static Task<IActionResult> Ask(NodeRelayConfig? relay)
    {
        var states = new Mock<IObligationStateService>();
        states.Setup(s => s.GetSystemTemplateJsonAsync("blockstore", It.IsAny<CancellationToken>())).ReturnsAsync(Template);
        var relays = new Mock<INodeRelayConfigProvider>();
        relays.Setup(r => r.TryGetAsync("blockstore", It.IsAny<CancellationToken>())).ReturnsAsync(relay);

        var http = new DefaultHttpContext();
        http.Connection.RemoteIpAddress = IPAddress.Parse("192.168.122.9");
        return new ObligationEnvironmentController(
            states.Object, relays.Object, Mock.Of<INodeMetadataService>(),
            NullLogger<ObligationEnvironmentController>.Instance)
        {
            ControllerContext = new ControllerContext { HttpContext = http },
        }.GetEnvironment("blockstore", CancellationToken.None);
    }
}
