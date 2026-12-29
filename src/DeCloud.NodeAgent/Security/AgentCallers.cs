using System.Net;
using System.Security.Cryptography;
using System.Text;
using DeCloud.NodeAgent.Core.Interfaces.State;

namespace DeCloud.NodeAgent.Security;

/// <summary>
/// Who may call an agent endpoint: this machine (the decloud CLI, the dashboard),
/// a VM on the libvirt bridge (system VMs fetching artifacts, state and keys), the
/// orchestrator (its own calls), or a visitor of a VM's web address whom the
/// orchestrator's Caddy passes on.
/// </summary>
[Flags]
public enum AgentCaller
{
    None = 0,
    Local = 1,
    Bridge = 2,
    Orchestrator = 4,

    /// <summary>
    /// A visitor of a VM's web address, passed on by the orchestrator's Caddy. The proof
    /// that comes with it is good for one VM and one port only (<see cref="TenantTraffic"/>).
    /// </summary>
    Tenant = 8,
}

/// <summary>
/// Declares which callers an endpoint serves. On a method it replaces the
/// controller's own declaration. An endpoint with none, or a request that
/// matches no endpoint (static files, unknown paths), serves this machine only.
/// </summary>
[AttributeUsage(AttributeTargets.Class | AttributeTargets.Method, Inherited = true)]
public sealed class AllowCallersAttribute(AgentCaller callers) : Attribute
{
    public AgentCaller Callers { get; } = callers;
}

/// <summary>
/// Refuses (403) every request whose caller the endpoint doesn't declare.
/// A caller from the network counts as the orchestrator only over HTTPS
/// (<see cref="AgentTls"/>) and with this node's agent key (<see cref="KeyHeader"/>);
/// otherwise it is no caller at all. Plain HTTP (port 5100) serves only this
/// machine and the VMs on its bridge.
/// Fail closed: an unknown caller or an undeclared endpoint gets nothing more
/// than this machine would.
/// </summary>
public sealed class AgentCallerMiddleware(RequestDelegate next, ILogger<AgentCallerMiddleware> logger)
{
    /// <summary>
    /// Header that carries this node's key on the orchestrator's own calls. Visitors'
    /// traffic never carries it (see <see cref="TenantTraffic"/>).
    /// </summary>
    public const string KeyHeader = "X-DeCloud-Agent-Key";

    /// <summary>The libvirt "default" network every VM on this node is attached to.</summary>
    private static readonly IPNetwork Bridge = IPNetwork.Parse("192.168.122.0/24");

    /// <summary>The host's own address on that bridge.</summary>
    private static readonly IPAddress BridgeHost = IPAddress.Parse("192.168.122.1");

    public async Task InvokeAsync(HttpContext context, INodeStateService nodeState)
    {
        var allowed = context.GetEndpoint()?.Metadata.GetMetadata<AllowCallersAttribute>()?.Callers
                      ?? AgentCaller.Local;
        var caller = Caller(context, nodeState.AgentKey);

        // A visitor's request counts only where the endpoint serves visitors, and only for
        // the VM and port its proof was made for. Whatever path the visitor invents, the
        // proof fits nothing else.
        if (caller == AgentCaller.None && allowed.HasFlag(AgentCaller.Tenant) && context.Request.IsHttps &&
            TenantTraffic.Matches(
                context.Request.Headers[TenantTraffic.Header].ToString(), nodeState.AgentKey,
                context.Request.RouteValues["vmId"] as string, context.Request.RouteValues["port"] as string))
        {
            caller = AgentCaller.Tenant;
        }

        if ((allowed & caller) == 0)
        {
            logger.LogWarning(
                "Refused {Method} {Path} from {Ip}: caller {Caller}, endpoint serves {Allowed}",
                context.Request.Method, context.Request.Path,
                context.Connection.RemoteIpAddress, caller, allowed);
            context.Response.StatusCode = StatusCodes.Status403Forbidden;
            return;
        }

        await next(context);
    }

    /// <summary>
    /// Who is calling. Over HTTPS (the port only the network uses) the caller is
    /// the orchestrator if it sends the key, else nobody. Over plain HTTP it is
    /// this machine or a VM on the bridge; anyone else is nobody.
    /// </summary>
    public static AgentCaller Caller(HttpContext context, string? agentKey)
    {
        if (context.Request.IsHttps)
        {
            return KeyMatches(context.Request.Headers[KeyHeader].ToString(), agentKey)
                ? AgentCaller.Orchestrator
                : AgentCaller.None;
        }

        var caller = Classify(context.Connection.RemoteIpAddress);
        return caller == AgentCaller.Orchestrator ? AgentCaller.None : caller;
    }

    /// <summary>Constant-time check of a presented key. No expected key: no match.</summary>
    public static bool KeyMatches(string? presented, string? expected)
    {
        if (string.IsNullOrEmpty(presented) || string.IsNullOrEmpty(expected)) return false;
        return CryptographicOperations.FixedTimeEquals(
            Encoding.UTF8.GetBytes(presented), Encoding.UTF8.GetBytes(expected));
    }

    public static AgentCaller Classify(IPAddress? remote)
    {
        if (remote is null) return AgentCaller.None;
        if (remote.IsIPv4MappedToIPv6) remote = remote.MapToIPv4();

        if (IPAddress.IsLoopback(remote) || remote.Equals(BridgeHost)) return AgentCaller.Local;
        if (Bridge.Contains(remote)) return AgentCaller.Bridge;

        // Anything else arrives over the network: only the orchestrator and its
        // Caddy have reason to call from there.
        return AgentCaller.Orchestrator;
    }
}

/// <summary>
/// The proof on a visitor's request to a VM's web address. The orchestrator makes one per
/// VM and port from this node's key (HMAC-SHA256, the key never travels with visitors'
/// traffic) and its Caddy adds it. The node makes the same from the VM and port that the
/// request was routed to, so the proof for one VM's website opens nothing else on the node.
/// Keep in step with the orchestrator's NodeAgentKeys.ForTenantTraffic.
/// </summary>
public static class TenantTraffic
{
    public const string Header = "X-DeCloud-Tenant-Key";

    public static string For(string agentKey, string vmId, string port) =>
        Convert.ToHexString(HMACSHA256.HashData(
            Encoding.UTF8.GetBytes(agentKey),
            Encoding.UTF8.GetBytes($"decloud-tenant-traffic|{vmId}|{port}"))).ToLowerInvariant();

    /// <summary>Constant-time. Anything missing: no match.</summary>
    public static bool Matches(string? presented, string? agentKey, string? vmId, string? port) =>
        !string.IsNullOrEmpty(agentKey) && !string.IsNullOrEmpty(vmId) && !string.IsNullOrEmpty(port) &&
        AgentCallerMiddleware.KeyMatches(presented, For(agentKey, vmId, port));
}
