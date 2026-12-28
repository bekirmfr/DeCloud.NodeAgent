using System.Net;
using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.Shared.Enums;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// The node keeps a system VM's keys while that VM is replaced or off. Customers'
/// VMs are on the same bridge, so the keys go only to a caller known to be that VM.
/// </summary>
public class ObligationStateAccessTests
{
    private const string Keys = """{"wireGuardPrivateKey":"secret"}""";
    private const string RelayIp = "192.168.122.5";
    private const string CustomerIp = "192.168.122.77";

    [Theory]
    [InlineData(VmStatus.Running)]
    [InlineData(VmStatus.Provisioning)] // booting: this is when it asks
    public async Task The_relay_gets_its_keys(VmStatus status) =>
        AssertKeys(await Ask(RelayIp, Relay(status, RelayIp)));

    [Fact]
    public async Task A_new_relay_is_known_by_its_lease_before_its_record_has_the_address() =>
        AssertKeys(await Ask(RelayIp, Relay(VmStatus.Running, ip: null), leasedIp: RelayIp));

    [Fact]
    public async Task A_customers_VM_is_refused_while_the_relay_runs() =>
        AssertRefused(await Ask(CustomerIp, Relay(VmStatus.Running, RelayIp)));

    [Fact]
    public async Task Nobody_gets_the_keys_while_there_is_no_relay() =>
        AssertRefused(await Ask(CustomerIp, relay: null));

    [Theory]
    [InlineData(VmStatus.Stopping)]
    [InlineData(VmStatus.Stopped)]
    [InlineData(VmStatus.Deleting)]
    [InlineData(VmStatus.Error)]
    public async Task Nobody_gets_the_keys_while_the_relay_is_not_running(VmStatus status) =>
        AssertRefused(await Ask(CustomerIp, Relay(status, RelayIp)));

    [Fact]
    public async Task Nobody_gets_the_keys_while_the_relays_address_is_unknown() =>
        AssertRefused(await Ask(CustomerIp, Relay(VmStatus.Running, ip: null)));

    private static void AssertKeys(IActionResult result) =>
        Assert.Equal(Keys, Assert.IsType<ContentResult>(result).Content);

    private static void AssertRefused(IActionResult result) =>
        Assert.Equal(StatusCodes.Status403Forbidden, Assert.IsType<ObjectResult>(result).StatusCode);

    private static VmInstance Relay(VmStatus status, string? ip) => new()
    {
        VmId = "relay-vm-1",
        Spec = new VmSpec { Id = "relay-vm-1", Role = VmRole.Relay, IpAddress = ip },
        Status = status,
    };

    private static Task<IActionResult> Ask(string callerIp, VmInstance? relay, string? leasedIp = null)
    {
        var states = new Mock<IObligationStateService>();
        states.Setup(s => s.GetStateJsonAsync("relay", It.IsAny<CancellationToken>())).ReturnsAsync(Keys);

        var customer = new VmInstance
        {
            VmId = "customer-vm",
            Spec = new VmSpec { Id = "customer-vm", Role = VmRole.General, IpAddress = CustomerIp },
            Status = VmStatus.Running,
        };
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(null, null)).Returns(relay is null ? [customer] : [customer, relay]);
        vms.Setup(v => v.GetVmIpAddressAsync("relay-vm-1", It.IsAny<CancellationToken>())).ReturnsAsync(leasedIp);

        var http = new DefaultHttpContext();
        http.Connection.RemoteIpAddress = IPAddress.Parse(callerIp);
        return new ObligationStateController(
            states.Object, Mock.Of<INodeRelayConfigProvider>(), Mock.Of<IOrchestratorClient>(),
            Mock.Of<IPortForwardingManager>(), vms.Object, Mock.Of<IHttpClientFactory>(),
            NullLogger<ObligationStateController>.Instance)
        {
            ControllerContext = new ControllerContext { HttpContext = http },
        }.GetState("relay", CancellationToken.None);
    }
}
