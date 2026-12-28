using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.NodeAgent.Infrastructure.Services.State;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Mvc;
using System.Net;
using DeCloud.NodeAgent.Security;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// Serves obligation identity state to system VMs over the virbr0 bridge
/// (192.168.122.x — the libvirt internal network).
///
/// SECURITY MODEL
/// ──────────────
/// Layer 1 — Network boundary:
///   virbr0 is not routable externally. Only VMs on this node's libvirt
///   network can reach 192.168.122.1:5100.
///
/// Layer 2 — Subnet check (all endpoints):
///   Every request is validated against the virbr0 subnet (192.168.122.0/24).
///   Rejects requests if a misconfigured firewall rule temporarily exposes
///   port 5100 externally.
///
/// Layer 3 — Caller-IP-to-role binding (/state endpoint only):
///   The /state endpoint requires that the caller's IP matches the IP of the
///   system VM currently assigned to that role. This prevents a tenant VM on
///   the same virbr0 bridge from calling GET /dht/state to exfiltrate the
///   DHT node's Ed25519 private key.
///
///   Enforcement:
///     - VM found and IP known and matches → 200
///     - VM found and IP known and differs → 403 (log Warning)
///     - VM found but IP not yet resolvable → 403
///     - No running VM for role → 403
///
///   Not knowing is a refusal: the state outlives its VM, so while the VM is
///   being replaced or is off, every other VM on the bridge could take its keys.
///   The system VM's program asks again until it gets an answer.
///
/// LOGGING DISCIPLINE
/// ──────────────────
/// State JSON is never written to logs. Only role name, version, and the
/// caller's IP address are logged, and only at DEBUG level on success.
/// A subnet block or a caller that is not the role's VM is logged at WARNING.
///
/// ROUTES
/// ──────
///   GET /api/obligations/{role}/state
///       Returns identity state JSON for the role.
///       404 if no state has been persisted yet (first boot).
///
///   GET /api/obligations/{role}/version
///       Returns the current version integer.
///       Lightweight check — no key material in the response.
///       Returns 0 if no state exists.
/// </summary>
[AllowCallers(AgentCaller.Bridge)]
[ApiController]
[Route("api/obligations")]
public class ObligationStateController : ControllerBase
{
    // virbr0 bridge network — only addresses in this subnet may call this controller.
    private static readonly IPNetwork VirbR0Network = IPNetwork.Parse("192.168.122.0/24");

    private readonly IObligationStateService _obligationState;
    private readonly INodeRelayConfigProvider _relayConfigProvider;
    private readonly IOrchestratorClient _orchestratorClient;
    private readonly IPortForwardingManager _portForwardingManager;
    private readonly ISystemVmService _systemVmService;
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ILogger<ObligationStateController> _logger;

    // Relay /24 mesh addressing — single source of truth in
    // DeCloud.Shared.Models.RelaySubnetLayout. Compile-time aliases: the numbers
    // are defined once there, so this file can never drift from the provider's copy.
    private const int DhtCgnatOffset = DeCloud.Shared.Models.RelaySubnetLayout.DhtCgnatOffset;
    private const int BlockStoreCgnatOffset = DeCloud.Shared.Models.RelaySubnetLayout.BlockStoreCgnatOffset;
    private const int DhtRelayNodeOctet = DeCloud.Shared.Models.RelaySubnetLayout.DhtRelayNodeOctet;
    private const int BlockStoreRelayNodeOctet = DeCloud.Shared.Models.RelaySubnetLayout.BlockStoreRelayNodeOctet;

    public ObligationStateController(
        IObligationStateService obligationState,
        INodeRelayConfigProvider relayConfigProvider,
        IOrchestratorClient orchestratorClient,
        IPortForwardingManager portForwardingManager,
        ISystemVmService systemVmService,
        IHttpClientFactory httpClientFactory,
        ILogger<ObligationStateController> logger)
    {
        _obligationState = obligationState;
        _relayConfigProvider = relayConfigProvider;
        _orchestratorClient = orchestratorClient;
        _portForwardingManager = portForwardingManager;
        _systemVmService = systemVmService;
        _httpClientFactory = httpClientFactory;
        _logger = logger;
    }

    // ----------------------------------------------------------------
    // GET /api/obligations/{role}/wg-config
    // ----------------------------------------------------------------

    /// <summary>
    /// Returns the WireGuard connection parameters needed for a system VM to
    /// enroll in the relay mesh at boot time.
    ///
    /// Called by DHT and BlockStore VMs during cloud-init when the relay assignment
    /// was not yet available at deploy time (CGNAT race). The VM polls this endpoint
    /// until the NodeAgent has relay info, then proceeds with wg-mesh-enroll.sh.
    ///
    /// Returns 202 Accepted with Retry-After header if relay is not yet assigned.
    /// </summary>
    [HttpGet("{role}/wg-config")]
    [ProducesResponseType(200)]
    [ProducesResponseType(202)]
    [ProducesResponseType(400)]
    [ProducesResponseType(403)]
    public async Task<IActionResult> GetWgConfig(string role, CancellationToken ct)
    {
        if (!EnforceVirbr0(out var callerIp))
            return StatusCode(403, "Forbidden: accessible only from the VM bridge network.");

        var canonical = ObligationRole.Canonicalise(role);
        if (canonical is null)
            return BadRequest($"Unknown role '{role}'. Valid values: dht, blockstore.");

        if (canonical == ObligationRole.Relay)
            return BadRequest("Relay VMs are the relay — they do not connect to one.");

        var cfg = await _relayConfigProvider.TryGetAsync(canonical, ct);
        if (cfg is not null)
        {
            _logger.LogInformation(
                "GetWgConfig [{Role}]: endpoint={Endpoint}, tunnel={Tunnel}. Caller: {Ip}",
                canonical, cfg.RelayEndpoint, cfg.TunnelIp, callerIp);

            return Ok(new
            {
                relayEndpoint = cfg.RelayEndpoint,
                relayPublicKey = cfg.RelayPublicKey,
                relayApiUrl = cfg.RelayApiUrl,
                tunnelIp = cfg.TunnelIp,
                mtu = cfg.Mtu
            });
        }

        _logger.LogInformation(
            "GetWgConfig [{Role}]: relay not yet available — returning 202. Caller: {Ip}",
            canonical, callerIp);

        Response.Headers["Retry-After"] = "15";
        return StatusCode(202, new
        {
            status = "pending",
            message = "Relay not yet assigned. Retry in 15 seconds."
        });
    }

    // ----------------------------------------------------------------
    // GET /api/obligations/{role}/state
    // ----------------------------------------------------------------

    /// <summary>
    /// Returns the raw identity state JSON for <paramref name="role"/>.
    /// Called by system VMs at cloud-init time to restore persistent identity
    /// before starting their services.
    /// </summary>
    /// <param name="role">Role name: relay | dht | blockstore (case-insensitive).</param>
    /// <param name="ct">Cancellation token.</param>
    /// <response code="200">State JSON returned successfully.</response>
    /// <response code="400">Unknown role name.</response>
    /// <response code="403">Caller is not on the virbr0 subnet, or is not known to be the role's VM.</response>
    /// <response code="404">No state persisted for this role yet.</response>
    [HttpGet("{role}/state")]
    [ProducesResponseType(typeof(string), 200)]
    [ProducesResponseType(400)]
    [ProducesResponseType(403)]
    [ProducesResponseType(404)]
    public async Task<IActionResult> GetState(string role, CancellationToken ct)
    {
        // Layer 2: subnet check
        if (!EnforceVirbr0(out var callerIp))
            return StatusCode(403, "Forbidden: obligation state is only accessible from the VM bridge network.");

        var canonical = ObligationRole.Canonicalise(role);
        if (canonical is null)
        {
            _logger.LogWarning(
                "GetState: unknown role '{Role}' from {Ip}", role, callerIp);
            return BadRequest($"Unknown role '{role}'. Valid values: relay, dht, blockstore.");
        }

        // Layer 3: caller-IP-to-role binding — only the assigned system VM may read its own keys
        if (!await _systemVmService.IsSystemVmAsync(canonical, callerIp, ct))
        {
            _logger.LogWarning(
                "GetState [{Role}]: refused {Ip} — not known to be this node's {Role} VM",
                canonical, callerIp, canonical);
            return StatusCode(403,
                $"Forbidden: caller IP {callerIp} is not known to be the {canonical} VM of this node.");
        }

        var stateJson = await _obligationState.GetStateJsonAsync(canonical, ct);

        if (stateJson is null)
        {
            _logger.LogDebug(
                "GetState [{Role}]: no state found (first boot?) — returning 404. Caller: {Ip}",
                canonical, callerIp);
            return NotFound($"No obligation state found for role '{canonical}'.");
        }

        // Log access at DEBUG only — never log the state content.
        var version = await _obligationState.GetVersionAsync(canonical, ct);
        _logger.LogDebug(
            "GetState [{Role}] v{Version} served to {Ip}",
            canonical, version, callerIp);

        // Return raw JSON with the correct content-type so the VM can parse it directly.
        return Content(stateJson, "application/json");
    }

    // ----------------------------------------------------------------
    // GET /api/obligations/{role}/version
    // ----------------------------------------------------------------

    /// <summary>
    /// Returns the current stored version for <paramref name="role"/> as a plain integer.
    /// Intended for lightweight checks — no key material is included in the response.
    /// </summary>
    /// <param name="role">Role name: relay | dht | blockstore (case-insensitive).</param>
    /// <param name="ct">Cancellation token.</param>
    /// <response code="200">Version integer (0 if no state persisted).</response>
    /// <response code="400">Unknown role name.</response>
    /// <response code="403">Caller is not on the virbr0 subnet.</response>
    [HttpGet("{role}/version")]
    [ProducesResponseType(typeof(int), 200)]
    [ProducesResponseType(400)]
    [ProducesResponseType(403)]
    public async Task<IActionResult> GetVersion(string role, CancellationToken ct)
    {
        if (!EnforceVirbr0(out var callerIp))
            return StatusCode(403, "Forbidden: obligation state is only accessible from the VM bridge network.");

        var canonical = ObligationRole.Canonicalise(role);
        if (canonical is null)
        {
            _logger.LogWarning(
                "GetVersion: unknown role '{Role}' from {Ip}", role, callerIp);
            return BadRequest($"Unknown role '{role}'. Valid values: relay, dht, blockstore.");
        }

        var version = await _obligationState.GetVersionAsync(canonical, ct);

        _logger.LogDebug(
            "GetVersion [{Role}] → v{Version} served to {Ip}",
            canonical, version, callerIp);

        return Ok(version);
    }

    // ----------------------------------------------------------------
    // Private helpers
    // ----------------------------------------------------------------

    /// <summary>
    /// Validates that the caller's remote IP is within the virbr0 subnet
    /// (192.168.122.0/24). Returns <c>true</c> if the request may proceed.
    /// </summary>
    /// <param name="callerIp">The caller's IP address string (for logging).</param>
    private bool EnforceVirbr0(out string callerIp)
    {
        var remote = HttpContext.Connection.RemoteIpAddress;

        // Unwrap IPv4-mapped-in-IPv6 (::ffff:192.168.122.x)
        if (remote is not null && remote.IsIPv4MappedToIPv6)
            remote = remote.MapToIPv4();

        callerIp = remote?.ToString() ?? "unknown";

        if (remote is null || !VirbR0Network.Contains(remote))
        {
            _logger.LogWarning(
                "ObligationStateController: blocked request from {Ip} — not on virbr0 subnet",
                callerIp);
            return false;
        }

        return true;
    }
}