using System.Net;
using System.Reflection;
using DeCloud.NodeAgent.Security;
using Microsoft.AspNetCore.Mvc;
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
