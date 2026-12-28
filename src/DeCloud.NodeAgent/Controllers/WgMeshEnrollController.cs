using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Mvc;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using DeCloud.NodeAgent.Security;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// Proxies WireGuard mesh enrollment requests from DHT VMs to the relay VM.
///
/// DHT VMs (inside QEMU) cannot reach the relay VM's API at port 8080 because
/// only UDP/51820 is NAT-forwarded from the host. This proxy endpoint runs on
/// the host's NodeAgent (reachable from VMs via virbr0 default gateway on port 5100)
/// and forwards the enrollment request to the relay VM's bridge IP.
///
/// For CGNAT nodes (no local relay), the NodeAgent reaches the relay through
/// the host's WireGuard tunnel at the relay's gateway IP (10.20.x.254).
///
/// Only this node's DHT and block store VMs may enroll: the relay gives a new peer
/// any address of its network, also one that another node has.
/// </summary>
[AllowCallers(AgentCaller.Bridge)]
[ApiController]
[Route("api/relay")]
public class WgMeshEnrollController : ControllerBase
{
    private readonly IPortForwardingManager _portForwardingManager;
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly IObligationStateService _obligationState;
    private readonly INodeRelayConfigProvider _relayConfigProvider;
    private readonly ISystemVmService _systemVmService;
    private readonly ILogger<WgMeshEnrollController> _logger;

    public WgMeshEnrollController(
        IPortForwardingManager portForwardingManager,
        IHttpClientFactory httpClientFactory,
        IObligationStateService obligationState,
        INodeRelayConfigProvider relayConfigProvider,
        ISystemVmService systemVmService,
        ILogger<WgMeshEnrollController> logger)
    {
        _portForwardingManager = portForwardingManager;
        _httpClientFactory = httpClientFactory;
        _obligationState = obligationState;
        _relayConfigProvider = relayConfigProvider;
        _systemVmService = systemVmService;
        _logger = logger;
    }

    [HttpPost("wg-mesh-enroll")]
    public async Task<IActionResult> WgMeshEnroll(
        [FromBody] WgMeshEnrollRequest request,
        CancellationToken ct)
    {
        var callerIp = HttpContext.Connection.RemoteIpAddress?.MapToIPv4().ToString() ?? "unknown";
        if (!await _systemVmService.IsSystemVmAsync(ObligationRole.Dht, callerIp, ct) &&
            !await _systemVmService.IsSystemVmAsync(ObligationRole.BlockStore, callerIp, ct))
        {
            _logger.LogWarning("WG mesh enrollment refused: {Ip} is not a system VM of this node", callerIp);
            return StatusCode(403, new { error = "Only this node's system VMs may join the relay mesh" });
        }

        if (string.IsNullOrEmpty(request.PublicKey) ||
            string.IsNullOrEmpty(request.AllowedIps))
        {
            return BadRequest(new { error = "Missing public_key or allowed_ips" });
        }

        _logger.LogInformation(
            "WG mesh enrollment proxy: registering peer {PubKey} with allowed_ips={AllowedIps}",
            request.PublicKey[..Math.Min(16, request.PublicKey.Length)] + "...",
            request.AllowedIps);

        // Guard: on CGNAT nodes, system VMs (DHT, BlockStore) use the host's
        // tunnel IP as their advertise address and attempt mesh enrollment with
        // allowed_ips matching the host's own WireGuard peer slot on the relay.
        // Proxying this would trigger the relay's stale-peer eviction (duplicate
        // IP, different key) — evicting the CGNAT host registration. The
        // orchestrator then re-adds the host peer, which evicts the system VM.
        // They thrash every ~30s. These VMs already route through the host tunnel
        // and need no separate peer slot on the relay.
        var hostTunnelIp = await GetHostTunnelIpAsync(ct);
        if (!string.IsNullOrEmpty(hostTunnelIp))
        {
            var requestedIp = request.AllowedIps.Split('/')[0].Trim();
            if (hostTunnelIp == requestedIp)
            {
                _logger.LogDebug(
                    "WG mesh enrollment skipped for peer {PubKey}: allowed_ips={AllowedIps} " +
                    "matches host CGNAT tunnel IP {TunnelIp} — VM routes via host tunnel",
                    request.PublicKey[..Math.Min(16, request.PublicKey.Length)] + "...",
                    request.AllowedIps, hostTunnelIp);

                return Ok(new { success = true, skipped = true, reason = "routes-via-host-tunnel" });
            }
        }

        // Strategy 1: Local relay VM (co-located on same host)
        var relayIp = await _portForwardingManager.GetRelayVmIpAsync(ct);
        if (!string.IsNullOrEmpty(relayIp))
        {
            _logger.LogInformation(
                "Found local relay VM at bridge IP {RelayIp}, proxying enrollment",
                relayIp);

            var result = await ProxyToRelayApiAsync(relayIp, request, ct);
            if (result != null)
                return result;
        }

        // Strategy 2: Relay tunnel gateway (CGNAT host with WG tunnel to relay)
        var relayTunnelIp = await DiscoverRelayTunnelGatewayAsync(ct);
        if (!string.IsNullOrEmpty(relayTunnelIp))
        {
            _logger.LogInformation(
                "Found relay tunnel gateway at {TunnelIp}, proxying enrollment via WG tunnel",
                relayTunnelIp);

            var result = await ProxyToRelayApiAsync(relayTunnelIp, request, ct);
            if (result != null)
                return result;
        }

        _logger.LogWarning(
            "WG mesh enrollment proxy failed: no relay reachable " +
            "(no local relay VM, no WG tunnel gateway)");

        return StatusCode(502, new
        {
            error = "No relay reachable",
            message = "Could not find local relay VM or WG tunnel gateway to proxy enrollment"
        });
    }

    private async Task<IActionResult?> ProxyToRelayApiAsync(
        string relayIp, WgMeshEnrollRequest request, CancellationToken ct)
    {
        var relayUrl = $"http://{relayIp}:8080/api/relay/add-peer";

        try
        {
            var client = _httpClientFactory.CreateClient();
            // 3s: fast-fail when relay tunnel isn't up yet (CGNAT timing race).
            // wg-mesh-enroll.sh retries via Strategy 2 using the public relay API.
            client.Timeout = TimeSpan.FromSeconds(3);

            // relay-api.py is fail-closed: every mutating endpoint (incl. add-peer)
            // requires the per-relay Bearer token (RelayObligationState.AuthToken).
            // The orchestrator's RelayNodeService already presents it on the CGNAT
            // path; this local-VM proxy must too, or the relay returns 401 and no
            // system VM can join the mesh. The node agent already holds the relay
            // obligation state locally (the same store served at
            // /api/obligations/relay/state), so no new plumbing is needed.
            // Relay-host nodes hold the relay obligation locally and read the token
            // from it. CGNAT nodes have no relay obligation; the orchestrator delivers
            // the token via the relay assignment (CgnatInfo -> NodeRelayConfig), so
            // fall back to that before giving up.
            var relayToken = ExtractAuthToken(await _obligationState.GetStateJsonAsync("relay", ct));
            if (string.IsNullOrEmpty(relayToken))
                relayToken = await _relayConfigProvider.TryGetRelayApiTokenAsync(ct);
            if (string.IsNullOrEmpty(relayToken))
            {
                _logger.LogWarning(
                    "Relay token unavailable (no local relay obligation, none in relay " +
                    "assignment) - cannot authenticate mesh enrollment to relay at {RelayIp}; " +
                    "returning null so the caller/watchdog retries", relayIp);
                return null; // fail safe: never POST unauthenticated
            }
            client.DefaultRequestHeaders.Authorization =
                new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", relayToken);

            var payload = new
            {
                public_key = request.PublicKey,
                allowed_ips = request.AllowedIps,
                description = request.Description ?? "mesh-peer",
                peer_type = request.PeerType ?? "system-vm",
                parent_node_id = request.ParentNodeId ?? ""
            };

            var json = JsonSerializer.Serialize(payload);
            var content = new StringContent(json, Encoding.UTF8, "application/json");

            var response = await client.PostAsync(relayUrl, content, ct);
            var responseBody = await response.Content.ReadAsStringAsync(ct);

            if (response.IsSuccessStatusCode)
            {
                _logger.LogInformation(
                    "WG mesh enrollment proxied successfully to {RelayIp}",
                    relayIp);

                return Content(responseBody, "application/json");
            }

            _logger.LogWarning(
                "Relay API at {RelayIp} returned {StatusCode}: {Body}",
                relayIp, (int)response.StatusCode, responseBody);

            // Return null to try next strategy
            return null;
        }
        catch (Exception ex)
        {
            if (ex.InnerException is SocketException { SocketErrorCode: SocketError.ConnectionRefused })
            {
                _logger.LogDebug(
                    "Relay at {RelayIp} not reachable (connection refused) — enrollment will retry",
                    relayIp);
            }
            else
            {
                _logger.LogWarning(ex, "Failed to proxy enrollment to relay at {RelayIp}", relayIp);
            }
            return null;
        }
    }

    /// <summary>
    /// Extracts the <c>authToken</c> field from a relay obligation state JSON
    /// blob (serialised camelCase by the orchestrator). Returns null if the JSON
    /// is empty, unparseable, or has no such field. Never logs the token value.
    /// </summary>
    private static string? ExtractAuthToken(string? stateJson)
    {
        if (string.IsNullOrWhiteSpace(stateJson)) return null;
        try
        {
            using var doc = JsonDocument.Parse(stateJson);
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (string.Equals(prop.Name, "authToken", StringComparison.OrdinalIgnoreCase))
                    return prop.Value.GetString();
            }
        }
        catch
        {
            // Malformed or unexpected JSON - treat as no token (fail closed).
        }
        return null;
    }

    /// <summary>
    /// Returns the host's own WireGuard tunnel IP (e.g. "10.20.1.2") if a
    /// 10.20.x.x address is present on any interface, or null otherwise.
    /// Used to skip enrollment requests from system VMs that already route
    /// through the host tunnel and must not claim the same peer slot.
    /// </summary>
    private async Task<string?> GetHostTunnelIpAsync(CancellationToken ct)
    {
        try
        {
            var process = new System.Diagnostics.Process
            {
                StartInfo = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = "ip",
                    Arguments = "-4 -o addr show",
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                }
            };

            process.Start();
            var output = await process.StandardOutput.ReadToEndAsync(ct);
            await process.WaitForExitAsync(ct);

            foreach (var line in output.Split('\n'))
            {
                if (!line.Contains("10.20.")) continue;

                var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                for (int i = 0; i < parts.Length - 1; i++)
                {
                    if (parts[i] == "inet" && parts[i + 1].StartsWith("10.20."))
                        return parts[i + 1].Split('/')[0]; // return bare IP, no CIDR
                }
            }

            return null;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Error reading host tunnel IP");
            return null;
        }
    }

    /// <summary>
    /// Discover the relay's tunnel gateway IP from the host's WireGuard interfaces.
    /// On CGNAT hosts, the host has a WG tunnel to the relay (e.g., 10.20.1.2/24).
    /// The relay gateway is at .254 in the same subnet.
    /// </summary>
    private async Task<string?> DiscoverRelayTunnelGatewayAsync(CancellationToken ct)
    {
        try
        {
            // Look for WG interfaces with 10.20.x.x addresses
            var process = new System.Diagnostics.Process
            {
                StartInfo = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = "ip",
                    Arguments = "-4 -o addr show",
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                }
            };

            process.Start();
            var output = await process.StandardOutput.ReadToEndAsync(ct);
            await process.WaitForExitAsync(ct);

            // Parse lines like: "5: wg-relay-client inet 10.20.1.2/24 scope global wg-relay-client"
            foreach (var line in output.Split('\n'))
            {
                if (!line.Contains("10.20.")) continue;

                var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                for (int i = 0; i < parts.Length - 1; i++)
                {
                    if (parts[i] == "inet" && parts[i + 1].StartsWith("10.20."))
                    {
                        var tunnelIpCidr = parts[i + 1]; // "10.20.1.2/24"
                        var tunnelIp = tunnelIpCidr.Split('/')[0];
                        var octets = tunnelIp.Split('.');

                        if (octets.Length == 4)
                        {
                            // Relay gateway is .254 in the same subnet
                            var gatewayIp = $"{octets[0]}.{octets[1]}.{octets[2]}.254";

                            _logger.LogDebug(
                                "Derived relay tunnel gateway {GatewayIp} from host tunnel IP {TunnelIp}",
                                gatewayIp, tunnelIp);

                            return gatewayIp;
                        }
                    }
                }
            }

            _logger.LogDebug("No WG tunnel with 10.20.x.x address found on host");
            return null;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Error discovering relay tunnel gateway");
            return null;
        }
    }
}

/// <summary>
/// Request body for WG mesh enrollment proxy.
/// Matches the relay API's add-peer format with snake_case JSON.
/// </summary>
public record WgMeshEnrollRequest(
    [property: System.Text.Json.Serialization.JsonPropertyName("public_key")]
    string PublicKey,

    [property: System.Text.Json.Serialization.JsonPropertyName("allowed_ips")]
    string AllowedIps,

    [property: System.Text.Json.Serialization.JsonPropertyName("description")]
    string? Description,

    [property: System.Text.Json.Serialization.JsonPropertyName("peer_type")]
    string? PeerType = null,

    [property: System.Text.Json.Serialization.JsonPropertyName("parent_node_id")]
    string? ParentNodeId = null
);