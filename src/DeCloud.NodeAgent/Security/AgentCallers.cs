using System.Net;
using System.Security.Cryptography;
using System.Text;
using DeCloud.NodeAgent.Core.Interfaces.State;

namespace DeCloud.NodeAgent.Security;

/// <summary>
/// Who may call an agent endpoint. Every caller of port 5100 is one of three:
/// this machine (the decloud CLI, the dashboard), a VM on the libvirt bridge
/// (system VMs fetching artifacts, state and keys), or the orchestrator (its
/// own calls, and its Caddy forwarding tenant web traffic).
/// </summary>
[Flags]
public enum AgentCaller
{
    None = 0,
    Local = 1,
    Bridge = 2,
    Orchestrator = 4,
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
    /// Header that carries this node's key on the orchestrator's calls (and on the
    /// tenant traffic its Caddy forwards). The HTTP proxy strips it before anything
    /// reaches a VM.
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
