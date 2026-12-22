using System.Net;
using System.Reflection;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Security;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class AgentCallerTests
{
    [Theory]
    [InlineData("127.0.0.1", AgentCaller.Local)]
    [InlineData("::1", AgentCaller.Local)]
    [InlineData("::ffff:127.0.0.1", AgentCaller.Local)]
    [InlineData("192.168.122.1", AgentCaller.Local)]          // the host's own bridge address
    [InlineData("192.168.122.57", AgentCaller.Bridge)]
    [InlineData("::ffff:192.168.122.57", AgentCaller.Bridge)]
    [InlineData("203.0.113.9", AgentCaller.Orchestrator)]
    [InlineData("10.20.1.254", AgentCaller.Orchestrator)]     // relay tunnel
    public void Callers_are_classified_by_address(string ip, AgentCaller expected) =>
        Assert.Equal(expected, AgentCallerMiddleware.Classify(IPAddress.Parse(ip)));

    [Fact]
    public void A_caller_with_no_address_is_nobody() =>
        Assert.Equal(AgentCaller.None, AgentCallerMiddleware.Classify(null));

    private const string NodeKey = "3f1c0d9e8b7a6f5e4d3c2b1a09f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6";

    /// <summary>Runs one request through the middleware; returns the status, 200 if it got through.</summary>
    private static async Task<int> Call(string ip, string? presentedKey, string? nodeKey, AgentCaller endpointServes,
        bool https = false)
    {
        var context = new DefaultHttpContext();
        context.Connection.RemoteIpAddress = IPAddress.Parse(ip);
        context.Request.IsHttps = https;
        if (presentedKey != null) context.Request.Headers[AgentCallerMiddleware.KeyHeader] = presentedKey;
        context.SetEndpoint(new Endpoint(null,
            new EndpointMetadataCollection(new AllowCallersAttribute(endpointServes)), "test"));

        var state = new Mock<INodeStateService>();
        state.SetupGet(s => s.AgentKey).Returns(nodeKey);

        var reached = false;
        var middleware = new AgentCallerMiddleware(_ => { reached = true; return Task.CompletedTask; },
            NullLogger<AgentCallerMiddleware>.Instance);
        await middleware.InvokeAsync(context, state.Object);
        return reached ? 200 : context.Response.StatusCode;
    }

    [Fact]
    public async Task The_orchestrator_gets_through_over_https_with_the_node_key() =>
        Assert.Equal(200, await Call("203.0.113.9", NodeKey, NodeKey, AgentCaller.Orchestrator, https: true));

    [Fact]
    public async Task Plain_http_from_the_network_is_refused_even_with_the_key() =>
        Assert.Equal(403, await Call("203.0.113.9", NodeKey, NodeKey, AgentCaller.Orchestrator));

    [Fact]
    public async Task Over_https_only_the_key_counts_not_the_address()
    {
        // A local process or a VM on the bridge without the key gets nothing on the HTTPS port.
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, AgentCaller.Local | AgentCaller.Orchestrator, https: true));
        Assert.Equal(403, await Call("192.168.122.57", null, NodeKey, AgentCaller.Bridge | AgentCaller.Orchestrator, https: true));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("wrong")]
    [InlineData("3f1c0d9e8b7a6f5e4d3c2b1a09f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d7")]
    public async Task A_network_caller_without_the_node_key_is_refused(string? presented) =>
        Assert.Equal(403, await Call("203.0.113.9", presented, NodeKey, AgentCaller.Orchestrator, https: true));

    [Fact]
    public async Task Before_the_node_has_a_key_every_network_caller_is_refused()
    {
        Assert.Equal(403, await Call("203.0.113.9", null, null, AgentCaller.Orchestrator, https: true));
        Assert.Equal(403, await Call("203.0.113.9", "", "", AgentCaller.Orchestrator, https: true));
    }

    [Fact]
    public async Task A_network_caller_without_the_key_is_refused_even_where_every_group_is_served() =>
        Assert.Equal(403, await Call("203.0.113.9", null, NodeKey,
            AgentCaller.Local | AgentCaller.Bridge | AgentCaller.Orchestrator, https: true));

    [Fact]
    public async Task The_key_does_not_widen_what_a_bridge_VM_can_reach() =>
        Assert.Equal(403, await Call("192.168.122.57", NodeKey, NodeKey, AgentCaller.Orchestrator));

    [Fact]
    public async Task Local_and_bridge_callers_need_no_key()
    {
        Assert.Equal(200, await Call("127.0.0.1", null, null, AgentCaller.Local));
        Assert.Equal(200, await Call("192.168.122.57", null, NodeKey, AgentCaller.Bridge));
    }

    private static readonly Type[] Controllers = typeof(AgentCallerMiddleware).Assembly.GetTypes()
        .Where(t => typeof(ControllerBase).IsAssignableFrom(t) && !t.IsAbstract)
        .ToArray();

    /// <summary>What the middleware enforces for one action: its own declaration, else its controller's.</summary>
    private static AgentCaller Allowed(Type controller, MethodInfo action) =>
        action.GetCustomAttribute<AllowCallersAttribute>()?.Callers
        ?? controller.GetCustomAttribute<AllowCallersAttribute>()?.Callers
        ?? AgentCaller.Local;

    [Fact]
    public void Every_controller_declares_its_callers()
    {
        var missing = Controllers.Where(c => c.GetCustomAttribute<AllowCallersAttribute>() == null)
            .Select(c => c.Name).ToList();
        Assert.Empty(missing);
    }

    [Theory]
    [InlineData("SshCertificateController", "SignCertificate")]
    [InlineData("CommandsController", "ReceivePushedCommand")]
    [InlineData("SshProxyController", null)]
    [InlineData("SftpProxyController", null)]
    [InlineData("GenericProxyController", null)]
    [InlineData("VmsController", null)]
    public void VMs_on_the_bridge_cannot_reach_control_endpoints(string controllerName, string? actionName)
    {
        var controller = Controllers.Single(c => c.Name == controllerName);
        var actions = controller.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
            .Where(m => actionName == null || m.Name == actionName)
            .ToList();
        Assert.NotEmpty(actions);
        foreach (var action in actions)
            Assert.False(Allowed(controller, action).HasFlag(AgentCaller.Bridge), $"{controllerName}.{action.Name} is open to the bridge");
    }
}
