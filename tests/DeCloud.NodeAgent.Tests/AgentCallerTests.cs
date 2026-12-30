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
    [InlineData("127.0.0.1", AgentCaller.Loopback)]           // an address proves nothing
    [InlineData("::1", AgentCaller.Loopback)]
    [InlineData("::ffff:127.0.0.1", AgentCaller.Loopback)]
    [InlineData("192.168.122.1", AgentCaller.None)]           // the host's own bridge address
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
        bool https = false, string? tenantProof = null, string? vmId = null, string? port = null,
        bool throughTheSocket = false, string host = "localhost:5100", string? session = null,
        DashboardSignIn? dashboard = null, string? path = null)
    {
        var context = new DefaultHttpContext();
        context.Connection.RemoteIpAddress = throughTheSocket ? null : IPAddress.Parse(ip);
        if (throughTheSocket) LocalDoor.MarkAsLocal(context);
        context.Request.Host = new HostString(host);
        if (session != null) context.Request.Headers.Cookie = $"{DashboardSignIn.Cookie}={session}";
        context.Request.IsHttps = https;
        if (presentedKey != null) context.Request.Headers[AgentCallerMiddleware.KeyHeader] = presentedKey;
        if (tenantProof != null) context.Request.Headers[TenantTraffic.Header] = tenantProof;
        if (vmId != null) context.Request.RouteValues["vmId"] = vmId;
        if (port != null) context.Request.RouteValues["port"] = port;
        if (path == null)
            context.SetEndpoint(new Endpoint(null,
                new EndpointMetadataCollection(new AllowCallersAttribute(endpointServes)), "test"));
        else
            (context.Request.Method, context.Request.Path) = ("GET", path); // a file, no endpoint

        var state = new Mock<INodeStateService>();
        state.SetupGet(s => s.AgentKey).Returns(nodeKey);

        var reached = false;
        var middleware = new AgentCallerMiddleware(_ => { reached = true; return Task.CompletedTask; },
            NullLogger<AgentCallerMiddleware>.Instance);
        await middleware.InvokeAsync(context, state.Object, dashboard ?? SignIn().Service);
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
    public async Task The_tools_socket_and_bridge_VMs_need_no_key()
    {
        Assert.Equal(200, await Call("127.0.0.1", null, null, AgentCaller.Local, throughTheSocket: true));
        Assert.Equal(200, await Call("192.168.122.57", null, NodeKey, AgentCaller.Bridge));
    }

    // ── This machine: the tools' socket, and the owner's browser ────────────

    private const string Owner = "0x12890D2cce102216644c59daE5baed380d84830c";
    private const string OwnerKey = "0xb5b1870957d373ef0eeffecc6e4812c0fd08f554b37b233526acc331bf1544f7";
    private const string StrangerKey = "0x4c0883a69102937d6231471b5dbb6204fe5129617082792ae468d01a3f362318";
    private const AgentCaller WebDashboard = AgentCaller.Local | AgentCaller.Dashboard;

    private sealed class Clock : TimeProvider
    {
        public DateTimeOffset Now = new(2026, 12, 30, 12, 0, 0, TimeSpan.Zero);
        public override DateTimeOffset GetUtcNow() => Now;
    }

    private static (DashboardSignIn Service, Clock Clock) SignIn(string? owner = Owner)
    {
        var node = new Mock<DeCloud.NodeAgent.Core.Interfaces.INodeMetadataService>();
        node.SetupGet(n => n.WalletAddress).Returns(owner!);
        node.SetupGet(n => n.Name).Returns("lab-node");
        var clock = new Clock();
        return (new DashboardSignIn(node.Object, clock), clock);
    }

    private static string Sign(string text, string key = OwnerKey) =>
        new Nethereum.Signer.EthereumMessageSigner().EncodeUTF8AndSign(text, new Nethereum.Signer.EthECKey(key));

    private static string? Session(DashboardSignIn signIn, string key = OwnerKey)
    {
        var challenge = signIn.NewChallenge("localhost:5100")!.Value;
        return signIn.SignIn(challenge.Nonce, Sign(challenge.Text, key));
    }

    [Fact]
    public void The_test_key_belongs_to_the_test_owner() =>
        Assert.Equal(Owner, new Nethereum.Signer.EthECKey(OwnerKey).GetPublicAddress(), ignoreCase: true);

    [Fact]
    public async Task An_address_alone_opens_nothing_that_this_machine_may_do()
    {
        // What a forward on the node, a tunnel or Windows on a WSL node hands on.
        foreach (var ip in new[] { "127.0.0.1", "::1", "::ffff:127.0.0.1", "192.168.122.1" })
        {
            Assert.Equal(403, await Call(ip, null, NodeKey, AgentCaller.Local));
            Assert.Equal(403, await Call(ip, null, NodeKey, AgentCaller.Local | AgentCaller.Orchestrator));
            Assert.Equal(403, await Call(ip, null, NodeKey, WebDashboard));
        }
    }

    [Fact]
    public async Task The_socket_is_this_machine_whatever_else_the_request_says() =>
        Assert.Equal(200, await Call("203.0.113.9", null, NodeKey, AgentCaller.Local, throughTheSocket: true, host: "anything"));

    [Fact]
    public async Task A_browser_gets_the_page_and_the_sign_in_before_it_has_signed_in()
    {
        Assert.Equal(200, await Call("127.0.0.1", null, NodeKey, WebDashboard | AgentCaller.Loopback));
        Assert.Equal(200, await Call("127.0.0.1", null, NodeKey, AgentCaller.Local, path: "/dashboard.js"));
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, AgentCaller.Local, path: "/appsettings.json"));
        Assert.Equal(403, await Call("203.0.113.9", null, NodeKey, AgentCaller.Local, path: "/dashboard.js"));
    }

    [Fact]
    public async Task The_owners_signature_opens_the_dashboard_and_nothing_else()
    {
        var (signIn, _) = SignIn();
        var session = Session(signIn);
        Assert.NotNull(session);

        Assert.Equal(200, await Call("127.0.0.1", null, NodeKey, WebDashboard, session: session, dashboard: signIn));
        // Creating, deleting, commands: the browser never gets what the tools get.
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, AgentCaller.Local, session: session, dashboard: signIn));
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, AgentCaller.Local | AgentCaller.Orchestrator, session: session, dashboard: signIn));
    }

    [Fact]
    public async Task A_session_counts_only_from_this_machine_under_its_own_name()
    {
        var (signIn, _) = SignIn();
        var session = Session(signIn);

        // From the network, from a VM, over the HTTPS port: the cookie is worth nothing.
        Assert.Equal(403, await Call("203.0.113.9", null, NodeKey, WebDashboard, session: session, dashboard: signIn));
        Assert.Equal(403, await Call("192.168.122.57", null, NodeKey, WebDashboard, session: session, dashboard: signIn));
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, WebDashboard, https: true, session: session, dashboard: signIn));
        // A web page that points its own name at 127.0.0.1 is not this machine's browser page.
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, WebDashboard, host: "attacker.example:5100", session: session, dashboard: signIn));
        Assert.Equal(403, await Call("127.0.0.1", null, NodeKey, WebDashboard | AgentCaller.Loopback, host: "attacker.example"));
    }

    [Fact]
    public void Only_a_fresh_signature_of_the_owner_signs_in()
    {
        var (signIn, clock) = SignIn();

        Assert.Null(Session(signIn, StrangerKey));                       // another wallet

        var challenge = signIn.NewChallenge("localhost:5100")!.Value;
        var signature = Sign(challenge.Text);
        Assert.NotNull(signIn.SignIn(challenge.Nonce, signature));
        Assert.Null(signIn.SignIn(challenge.Nonce, signature));           // used a second time

        var other = signIn.NewChallenge("localhost:5100")!.Value;
        Assert.Null(signIn.SignIn(other.Nonce, signature));               // a signature of another text
        Assert.Null(signIn.SignIn("never-handed-out", signature));
        Assert.Null(signIn.SignIn(signIn.NewChallenge("localhost:5100")!.Value.Nonce, "0xnot-a-signature"));

        var late = signIn.NewChallenge("localhost:5100")!.Value;
        clock.Now += DashboardSignIn.ChallengeLifetime + TimeSpan.FromSeconds(1);
        Assert.Null(signIn.SignIn(late.Nonce, Sign(late.Text)));          // too late
    }

    [Fact]
    public void A_session_ends_by_itself_and_on_sign_out()
    {
        var (signIn, clock) = SignIn();
        var session = Session(signIn);
        Assert.True(signIn.HasSession(session));
        Assert.False(signIn.HasSession("made-up"));
        Assert.False(signIn.HasSession(null));

        signIn.SignOut(session);
        Assert.False(signIn.HasSession(session));

        session = Session(signIn);
        clock.Now += DashboardSignIn.SessionLifetime + TimeSpan.FromSeconds(1);
        Assert.False(signIn.HasSession(session));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("0x0000000000000000000000000000000000000000")]
    public void A_node_without_an_owner_wallet_lets_nobody_sign_in(string? owner) =>
        Assert.Null(SignIn(owner).Service.NewChallenge("localhost:5100"));

    [Fact]
    public void Asking_for_sign_in_texts_without_end_does_not_fill_the_memory()
    {
        var (signIn, clock) = SignIn();
        var first = signIn.NewChallenge("localhost:5100")!.Value;
        // Time moves between the requests, as it does outside a test: with a clock that
        // stands still all texts run out at the same moment and none is the oldest.
        for (var i = 0; i < 500; i++)
        {
            clock.Now += TimeSpan.FromMilliseconds(1);
            signIn.NewChallenge("localhost:5100");
        }
        Assert.Null(signIn.SignIn(first.Nonce, Sign(first.Text))); // the oldest ones are dropped
        Assert.NotNull(Session(signIn));
    }

    [Fact]
    public void The_browser_reads_and_never_changes_the_node()
    {
        var open = Controllers
            .SelectMany(c => c.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
                .Where(m => Allowed(c, m).HasFlag(AgentCaller.Dashboard))
                .Select(m => (Name: $"{c.Name}.{m.Name}", Action: m)))
            .ToList();

        // Everything the dashboard's caller reaches that is not a plain GET, by name.
        var changing = open.Where(a => a.Action.GetCustomAttributes<Microsoft.AspNetCore.Mvc.Routing.HttpMethodAttribute>()
                .Any(h => h.HttpMethods.Any(m => m != "GET" && m != "HEAD")))
            .Select(a => a.Name).Order().ToList();
        Assert.Equal(
            ["DashboardSessionController.Delete", "DashboardSessionController.Post", "SystemVmController.ProxyDashboard"],
            changing);

        // Outside the dashboard's own controllers it reads exactly this.
        var elsewhere = open.Select(a => a.Name)
            .Where(n => !n.StartsWith("NodeDashboardController.") && !n.StartsWith("DashboardSessionController."))
            .Order().ToList();
        Assert.Equal(
            ["NodeController.GetAllocation", "NodeController.GetSnapshot", "SystemVmController.ProxyDashboard", "VmsController.GetAll"],
            elsewhere);
    }

    [Fact]
    public void A_browser_that_has_not_signed_in_reaches_the_page_and_the_sign_in_only()
    {
        var open = Controllers
            .SelectMany(c => c.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
                .Where(m => m.GetCustomAttributes<Microsoft.AspNetCore.Mvc.Routing.HttpMethodAttribute>().Any()
                            && Allowed(c, m).HasFlag(AgentCaller.Loopback))
                .Select(m => $"{c.Name}.{m.Name}"))
            .Order().ToList();
        Assert.Equal(
            ["DashboardSessionController.Delete", "DashboardSessionController.Get", "DashboardSessionController.Post",
             "NodeDashboardController.GetDashboard"],
            open);
    }

    // ── Visitors of a VM's web address ──────────────────────────────────────

    private const AgentCaller WebForwarding = AgentCaller.Orchestrator | AgentCaller.Tenant;
    private static readonly string Proof = TenantTraffic.For(NodeKey, "vm-a", "80");

    private static Task<int> Visitor(AgentCaller endpointServes, string? vmId, string? port,
        string? proof = null, bool https = true, string? nodeKey = NodeKey) =>
        Call("203.0.113.9", null, nodeKey, endpointServes, https, proof ?? Proof, vmId, port);

    [Fact]
    public async Task A_visitor_reaches_the_website_the_proof_was_made_for() =>
        Assert.Equal(200, await Visitor(WebForwarding, "vm-a", "80"));

    [Theory]
    [InlineData("vm-b", "80")]    // another customer's VM
    [InlineData("vm-a", "22")]    // another port of the same VM
    [InlineData("vm-a", "080")]   // the same port, spelled differently
    [InlineData("VM-A", "80")]
    [InlineData(null, null)]      // an endpoint that is not about a VM's port at all
    public async Task The_proof_opens_nothing_else(string? vmId, string? port) =>
        Assert.Equal(403, await Visitor(WebForwarding, vmId, port));

    [Fact]
    public async Task The_proof_does_not_open_endpoints_that_do_not_serve_visitors()
    {
        // Where a path with "../" lands: commands, SSH certificates, a terminal. Same VM and
        // port in the route or not, these endpoints are the orchestrator's alone.
        Assert.Equal(403, await Visitor(AgentCaller.Orchestrator, "vm-a", "80"));
        Assert.Equal(403, await Visitor(AgentCaller.Orchestrator | AgentCaller.Local, null, null));
    }

    [Fact]
    public async Task The_proof_is_not_the_node_key_and_the_node_key_is_not_a_proof()
    {
        Assert.NotEqual(NodeKey, Proof);
        Assert.Equal(403, await Call("203.0.113.9", Proof, NodeKey, AgentCaller.Orchestrator, https: true));
        Assert.Equal(403, await Visitor(WebForwarding, "vm-a", "80", proof: NodeKey));
    }

    [Fact]
    public async Task A_visitor_is_refused_over_plain_http_and_before_the_node_has_a_key()
    {
        Assert.Equal(403, await Visitor(WebForwarding, "vm-a", "80", https: false));
        Assert.Equal(403, await Visitor(WebForwarding, "vm-a", "80", nodeKey: null));
        Assert.Equal(403, await Visitor(WebForwarding, "vm-a", "80", proof: ""));
    }

    [Fact]
    public async Task The_orchestrator_still_reaches_the_web_forwarding_with_the_node_key() =>
        Assert.Equal(200, await Call("203.0.113.9", NodeKey, NodeKey, WebForwarding, https: true));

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

    [Fact]
    public void Visitors_are_served_by_the_web_forwarding_only()
    {
        var open = Controllers
            .SelectMany(c => c.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
                .Where(m => Allowed(c, m).HasFlag(AgentCaller.Tenant))
                .Select(m => $"{c.Name}.{m.Name}"))
            .ToList();
        Assert.Equal(["GenericProxyController.ProxyHttp"], open);
    }
}
