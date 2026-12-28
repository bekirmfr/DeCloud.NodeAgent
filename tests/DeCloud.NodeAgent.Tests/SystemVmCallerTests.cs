using System.Net;
using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.Shared.Enums;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// The node keeps a system VM's keys while that VM is replaced or off, and it can
/// add anyone to the relay's network. Customers' VMs are on the same bridge, so both
/// are only for a caller known to be the right system VM.
/// </summary>
public class SystemVmCallerTests
{
    private const string Keys = """{"wireGuardPrivateKey":"secret"}""";
    private const string SystemVmIp = "192.168.122.5";
    private const string CustomerIp = "192.168.122.77";

    [Theory]
    [InlineData(VmStatus.Running)]
    [InlineData(VmStatus.Provisioning)] // booting: this is when it asks
    public async Task The_relay_gets_its_keys(VmStatus status) =>
        AssertKeys(await Ask(SystemVmIp, SystemVm(VmRole.Relay, status, SystemVmIp)));

    [Fact]
    public async Task A_new_relay_is_known_by_its_lease_before_its_record_has_the_address() =>
        AssertKeys(await Ask(SystemVmIp, SystemVm(VmRole.Relay, VmStatus.Running, ip: null), leasedIp: SystemVmIp));

    [Fact]
    public async Task A_customers_VM_is_refused_while_the_relay_runs() =>
        AssertRefused(await Ask(CustomerIp, SystemVm(VmRole.Relay, VmStatus.Running, SystemVmIp)));

    [Fact]
    public async Task Nobody_gets_the_keys_while_there_is_no_relay() =>
        AssertRefused(await Ask(CustomerIp, relay: null));

    [Theory]
    [InlineData(VmStatus.Stopping)]
    [InlineData(VmStatus.Stopped)]
    [InlineData(VmStatus.Deleting)]
    [InlineData(VmStatus.Error)]
    public async Task Nobody_gets_the_keys_while_the_relay_is_not_running(VmStatus status) =>
        AssertRefused(await Ask(CustomerIp, SystemVm(VmRole.Relay, status, SystemVmIp)));

    [Fact]
    public async Task Nobody_gets_the_keys_while_the_relays_address_is_unknown() =>
        AssertRefused(await Ask(CustomerIp, SystemVm(VmRole.Relay, VmStatus.Running, ip: null)));

    [Theory]
    [InlineData(VmRole.Dht)]
    [InlineData(VmRole.BlockStore)]
    public async Task A_system_VM_joins_the_relays_network(VmRole role) =>
        Assert.True(await Join(SystemVmIp, SystemVm(role, VmStatus.Running, SystemVmIp)));

    [Fact]
    public async Task A_customers_VM_cannot_join_the_relays_network()
    {
        Assert.False(await Join(CustomerIp, SystemVm(VmRole.Dht, VmStatus.Running, SystemVmIp)));
        Assert.False(await Join(CustomerIp, systemVm: null));
    }

    private static void AssertKeys(IActionResult result) =>
        Assert.Equal(Keys, Assert.IsType<ContentResult>(result).Content);

    private static void AssertRefused(IActionResult result) =>
        Assert.Equal(StatusCodes.Status403Forbidden, Assert.IsType<ObjectResult>(result).StatusCode);

    private static VmInstance SystemVm(VmRole role, VmStatus status, string? ip) => new()
    {
        VmId = "system-vm",
        Spec = new VmSpec { Id = "system-vm", Role = role, IpAddress = ip },
        Status = status,
    };

    private static Task<IActionResult> Ask(string callerIp, VmInstance? relay, string? leasedIp = null)
    {
        var states = new Mock<IObligationStateService>();
        states.Setup(s => s.GetStateJsonAsync("relay", It.IsAny<CancellationToken>())).ReturnsAsync(Keys);
        return new ObligationStateController(
            states.Object, Mock.Of<INodeRelayConfigProvider>(), Mock.Of<IOrchestratorClient>(),
            Mock.Of<IPortForwardingManager>(), Vms(relay, leasedIp), Mock.Of<IHttpClientFactory>(),
            NullLogger<ObligationStateController>.Instance)
        {
            ControllerContext = From(callerIp),
        }.GetState("relay", CancellationToken.None);
    }

    /// <summary>Whether the relay was asked to add this caller.</summary>
    private static async Task<bool> Join(string callerIp, VmInstance? systemVm)
    {
        var states = new Mock<IObligationStateService>();
        states.Setup(s => s.GetStateJsonAsync("relay", It.IsAny<CancellationToken>()))
            .ReturnsAsync("""{"authToken":"token"}""");
        var ports = new Mock<IPortForwardingManager>();
        ports.Setup(p => p.GetRelayVmIpAsync(It.IsAny<CancellationToken>())).ReturnsAsync("192.168.122.6");
        var relay = new FakeRelay();
        var http = new Mock<IHttpClientFactory>();
        http.Setup(h => h.CreateClient(It.IsAny<string>())).Returns(() => new HttpClient(relay, disposeHandler: false));

        await new WgMeshEnrollController(
            ports.Object, http.Object, states.Object, Mock.Of<INodeRelayConfigProvider>(),
            Vms(systemVm), NullLogger<WgMeshEnrollController>.Instance)
        {
            ControllerContext = From(callerIp),
        }.WgMeshEnroll(new WgMeshEnrollRequest("a-public-key", "10.20.1.2/32", null, null, null), CancellationToken.None);
        return relay.PeerAdded;
    }

    private static SystemVmService Vms(VmInstance? systemVm, string? leasedIp = null)
    {
        var customer = new VmInstance
        {
            VmId = "customer-vm",
            Spec = new VmSpec { Id = "customer-vm", Role = VmRole.General, IpAddress = CustomerIp },
            Status = VmStatus.Running,
        };
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(null, null)).Returns(systemVm is null ? [customer] : [customer, systemVm]);
        vms.Setup(v => v.GetSetAsideVms()).Returns([]);
        vms.Setup(v => v.GetVmIpAddressAsync("system-vm", It.IsAny<CancellationToken>())).ReturnsAsync(leasedIp);
        return new SystemVmService(
            vms.Object, Mock.Of<IObligationStateService>(), Mock.Of<ICommandExecutor>(),
            Mock.Of<IVmGuestDiagnostics>(), NullLogger<SystemVmService>.Instance);
    }

    private static ControllerContext From(string ip)
    {
        var http = new DefaultHttpContext();
        http.Connection.RemoteIpAddress = IPAddress.Parse(ip);
        return new ControllerContext { HttpContext = http };
    }

    private sealed class FakeRelay : HttpMessageHandler
    {
        public bool PeerAdded { get; private set; }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            PeerAdded |= request.RequestUri!.AbsolutePath == "/api/relay/add-peer";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("{}") });
        }
    }
}
