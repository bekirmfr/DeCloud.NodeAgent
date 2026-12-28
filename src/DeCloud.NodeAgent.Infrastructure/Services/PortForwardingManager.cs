using System.Net.Http.Headers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Manages iptables port forwarding rules for Smart Port Allocation.
/// Creates DNAT rules to forward public ports to VM internal ports.
///
/// Separate from NatRuleManager (which handles Relay VMs).
/// </summary>
public interface IPortForwardingManager
{
    /// <summary>
    /// Create port forwarding rule: PublicPort → VM:VmPort
    /// </summary>
    Task<bool> CreateForwardingAsync(
        string vmIp,
        int vmPort,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct = default);

    /// <summary>
    /// Remove port forwarding rule (both DNAT and FORWARD)
    /// </summary>
    Task<bool> RemoveForwardingAsync(
        string vmIp,
        int vmPort,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct = default);

    /// <summary>
    /// Get the IP address of the local relay VM, if one exists
    /// </summary>
    Task<string?> GetRelayVmIpAsync(CancellationToken ct);

    /// <summary>
    /// Remove all forwarding rules for a VM
    /// </summary>
    Task<bool> RemoveAllForVmAsync(
        string vmIp,
        CancellationToken ct = default);

    /// <summary>
    /// Reconcile iptables rules with the database: after a restart of this
    /// program, and when a relay VM reports in, since a new one has no forwards.
    /// </summary>
    Task ReconcileRulesAsync(CancellationToken ct = default);

    /// <summary>
    /// Check if forwarding rule exists
    /// </summary>
    Task<bool> RuleExistsAsync(int publicPort, CancellationToken ct = default);
}

public class PortForwardingManager : IPortForwardingManager
{
    private readonly ICommandExecutor _executor;
    private readonly PortMappingRepository _repository;
    private readonly IVmManager _vmManager;
    private readonly IObligationStateService _obligationState;
    private readonly ILogger<PortForwardingManager> _logger;
    private readonly bool _isLinux;
    private readonly SemaphoreSlim _lock = new(1, 1);

    // Chain name for port forwarding rules (keeps them organized)
    private const string CHAIN_NAME = "DECLOUD_PORT_FWD";

    // DeCloud tunnel network range (10.20.0.0/16)
    private const string TUNNEL_IP_PREFIX = "10.20.";

    public PortForwardingManager(
        ICommandExecutor executor,
        PortMappingRepository repository,
        IVmManager vmManager,
        IObligationStateService obligationState,
        ILogger<PortForwardingManager> logger)
    {
        _executor = executor;
        _repository = repository;
        _vmManager = vmManager;
        _obligationState = obligationState;
        _logger = logger;
        _isLinux = Environment.OSVersion.Platform == PlatformID.Unix;
    }

    /// <summary>
    /// Reads the relay VM's API token from this node's local relay obligation state
    /// (delivered by the orchestrator at registration and persisted in obligation-state.db).
    /// The relay VM fail-closes every mutating POST without a valid Bearer token; because this
    /// node hosts the relay VM, it already holds that token locally — no per-command delivery
    /// from the orchestrator is required.
    /// </summary>
    private async Task<string?> GetRelayApiTokenAsync(CancellationToken ct)
    {
        var stateJson = await _obligationState.GetStateJsonAsync("relay", ct);
        if (string.IsNullOrWhiteSpace(stateJson))
        {
            _logger.LogError(
                "No local relay obligation state — cannot authenticate to the relay VM API. " +
                "This node may hold no relay obligation, or its state has not been delivered yet.");
            return null;
        }

        try
        {
            // Deserialize the shared RelayObligationState with the platform-wide Wire profile —
            // the same options the state is written with — so casing/format match across the
            // boundary by construction, not by hope. AuthToken is the relay VM's Bearer credential.
            var state = System.Text.Json.JsonSerializer.Deserialize<DeCloud.Shared.Models.RelayObligationState>(
                stateJson,
                DeCloud.Shared.Json.JsonOptions.Wire);

            if (string.IsNullOrEmpty(state?.AuthToken))
            {
                _logger.LogError("Relay obligation state has no AuthToken");
                return null;
            }

            return state.AuthToken;
        }
        catch (System.Text.Json.JsonException ex)
        {
            _logger.LogError(ex, "Failed to parse relay obligation state JSON");
            return null;
        }
    }

    /// <summary>
    /// Attach the relay VM's Bearer token to a client. Returns false if no token is available.
    /// </summary>
    private async Task<bool> TrySetRelayAuthAsync(HttpClient client, CancellationToken ct)
    {
        var token = await GetRelayApiTokenAsync(ct);
        if (string.IsNullOrEmpty(token)) return false;
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", token);
        return true;
    }

    public async Task<bool> CreateForwardingAsync(
        string vmIp,
        int vmPort,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct = default)
    {
        if (!_isLinux)
        {
            _logger.LogWarning("Port forwarding not supported on non-Linux platforms");
            return false;
        }

        bool lockAcquired = false;
        try
        {
            // Don't pass ct to WaitAsync - prevents cancellation from crashing host
            await _lock.WaitAsync();
            lockAcquired = true;

            return await CreateForwardingInternalAsync(vmIp, vmPort, publicPort, protocol, ct);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex,
                "Failed to create port forwarding for {VmIp}:{VmPort} → :{PublicPort}",
                vmIp, vmPort, publicPort);
            return false;
        }
        finally
        {
            if (lockAcquired)
            {
                _lock.Release();
            }
        }
    }

    /// <summary>
    /// Internal method that creates port forwarding WITHOUT acquiring lock.
    /// MUST be called either from CreateForwardingAsync (which holds lock) or from ReconcileRulesAsync (which already holds lock).
    /// </summary>
    private async Task<bool> CreateForwardingInternalAsync(
        string vmIp,
        int vmPort,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct)
    {
        try
        {
            // Ensure our custom chain exists
            await EnsureChainExistsAsync(ct);

            // Check if this is relay forwarding (tunnel IP destination)
            string actualDestination = vmIp;
            int actualPort = vmPort;

            bool isRelayForwarding = false;
            string? relayVmIp = null;

            if (IsTunnelIp(vmIp))
            {
                _logger.LogInformation(
                    "Detected tunnel IP {TunnelIp} - checking for local relay VM...",
                    vmIp);

                relayVmIp = await GetRelayVmIpAsync(ct);
                if (relayVmIp != null)
                {
                    _logger.LogInformation(
                        "Found relay VM at {RelayVmIp} - will forward through it",
                        relayVmIp);

                    // Forward to relay VM on the same public port
                    // The relay VM will then forward to the tunnel IP
                    actualDestination = relayVmIp;
                    actualPort = publicPort;
                    isRelayForwarding = true;

                    _logger.LogInformation(
                        "Creating 2-hop forwarding: :{PublicPort} → {RelayVmIp}:{Port} → {TunnelIp}:{VmPort}",
                        publicPort, relayVmIp, publicPort, vmIp, vmPort);
                }
                else
                {
                    _logger.LogWarning(
                        "Tunnel IP {TunnelIp} detected but no relay VM found - direct forwarding may fail",
                        vmIp);
                }
            }

            _logger.LogInformation(
                "Creating port forwarding: :{PublicPort} → {Destination}:{Port} ({Protocol})",
                publicPort, actualDestination, actualPort, protocol);

            // Create forwarding rules based on protocol
            if (protocol == PortProtocol.TCP || protocol == PortProtocol.Both)
            {
                await CreateIptablesRuleAsync("tcp", actualDestination, actualPort, publicPort, ct);
            }

            if (protocol == PortProtocol.UDP || protocol == PortProtocol.Both)
            {
                await CreateIptablesRuleAsync("udp", actualDestination, actualPort, publicPort, ct);
            }

            // If this is relay forwarding, also create rules INSIDE the relay VM
            if (isRelayForwarding && relayVmIp != null)
            {
                // CRITICAL: For 3-hop forwarding, relay VM forwards to the SAME port on CGNAT node
                // Example: relayVM:40000 → cgnatNode:40000 → VM:22
                // NOT: relayVM:40000 → cgnatNode:22 (bypasses CGNAT node's iptables)
                await CreateRelayVmForwardingAsync(relayVmIp, publicPort, vmIp, publicPort, protocol, ct);
            }

            // Save rules persistently
            await SaveRulesAsync(ct);

            _logger.LogInformation(
                "✓ Port forwarding created: :{PublicPort} → {Destination}:{Port}",
                publicPort, actualDestination, actualPort);

            return true;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex,
                "Failed to create port forwarding for {VmIp}:{VmPort} → :{PublicPort}",
                vmIp, vmPort, publicPort);
            return false;
        }
    }

    public async Task<bool> RemoveForwardingAsync(
        string vmIp,
        int vmPort,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct = default)
    {
        if (!_isLinux)
        {
            return false;
        }

        bool lockAcquired = false;
        try
        {
            await _lock.WaitAsync(ct);
            lockAcquired = true;

            _logger.LogInformation(
                "Removing port forwarding for {VmIp}:{VmPort} → :{PublicPort} ({Protocol})",
                vmIp, vmPort, publicPort, protocol);

            // Determine actual destination port for iptables deletion
            // For relay forwarding (relay node → tunnel IP): destination port = publicPort
            // For direct forwarding (node → VM): destination port = vmPort
            int actualDestPort = vmPort;
            string? relayVmIp = await GetRelayVmIpAsync(ct);
            bool isRelayNodeRules = (relayVmIp != null && vmIp == relayVmIp);

            if (isRelayNodeRules)
            {
                // This is the relay node's own rules (relay node → tunnel IP)
                // Rules were created with destination port = publicPort
                actualDestPort = publicPort;
                _logger.LogInformation(
                    "Detected relay node rules - using publicPort {PublicPort} as destination",
                    publicPort);
            }

            // Check if this is a tunnel IP (CGNAT VM) - need to remove relay VM rules too
            bool isRelayForwarding = IsTunnelIp(vmIp);

            if (isRelayForwarding)
            {
                if (relayVmIp != null)
                {
                    _logger.LogInformation(
                        "Detected tunnel IP {VmIp} - will remove relay VM rules at {RelayVmIp}",
                        vmIp, relayVmIp);

                    // Remove second hop (relay VM -> tunnel IP) FIRST
                    await RemoveRelayVmForwardingAsync(relayVmIp, publicPort, protocol, ct);
                }
                else
                {
                    _logger.LogWarning(
                        "Tunnel IP {VmIp} detected but no relay VM found - only removing host rules",
                        vmIp);
                }
            }

            bool success = true;

            // Remove TCP rules
            if (protocol == PortProtocol.TCP || protocol == PortProtocol.Both)
            {
                // Remove DNAT rule
                var result = await _executor.ExecuteAsync(
                    "iptables",
                    $"-t nat -D {CHAIN_NAME} -p tcp --dport {publicPort} -j DNAT --to-destination {vmIp}:{actualDestPort}",
                    ct);

                if (!result.Success)
                {
                    _logger.LogWarning(
                        "Failed to remove TCP DNAT rule for port {PublicPort}: {Error}",
                        publicPort, result.StandardError);
                    success = false;
                }

                // Remove FORWARD rule
                result = await _executor.ExecuteAsync(
                    "iptables",
                    $"-D FORWARD -p tcp -d {vmIp} --dport {actualDestPort} -j ACCEPT",
                    ct);

                if (!result.Success)
                {
                    _logger.LogWarning(
                        "Failed to remove TCP FORWARD rule: {Error}",
                        result.StandardError);
                    // Don't mark as failure - maybe it was already removed
                }
            }

            // Remove UDP rules
            if (protocol == PortProtocol.UDP || protocol == PortProtocol.Both)
            {
                // Remove DNAT rule
                var result = await _executor.ExecuteAsync(
                    "iptables",
                    $"-t nat -D {CHAIN_NAME} -p udp --dport {publicPort} -j DNAT --to-destination {vmIp}:{actualDestPort}",
                    ct);

                if (!result.Success)
                {
                    _logger.LogWarning(
                        "Failed to remove UDP DNAT rule for port {PublicPort}: {Error}",
                        publicPort, result.StandardError);
                    success = false;
                }

                // Remove FORWARD rule
                result = await _executor.ExecuteAsync(
                    "iptables",
                    $"-D FORWARD -p udp -d {vmIp} --dport {actualDestPort} -j ACCEPT",
                    ct);

                if (!result.Success)
                {
                    _logger.LogWarning(
                        "Failed to remove UDP FORWARD rule: {Error}",
                        result.StandardError);
                    // Don't mark as failure - maybe it was already removed
                }
            }

            if (success)
            {
                await SaveRulesAsync(ct);
                _logger.LogInformation("✓ Port forwarding removed for port {PublicPort}", publicPort);
            }

            return success;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error removing port forwarding for port {PublicPort}", publicPort);
            return false;
        }
        finally
        {
            if (lockAcquired)
            {
                _lock.Release();
            }
        }
    }

    public async Task<bool> RemoveAllForVmAsync(string vmIp, CancellationToken ct = default)
    {
        if (!_isLinux)
        {
            return false;
        }

        await _lock.WaitAsync(ct);
        try
        {
            _logger.LogInformation("Removing all port forwarding rules for VM {VmIp}", vmIp);

            // This is a bit brute-force, but effective:
            // Flush all rules in our chain, then recreate rules for other VMs

            // Get all mappings except for this VM
            var allMappings = await _repository.GetAllActiveAsync();
            var otherVmMappings = allMappings.Where(m => m.VmPrivateIp != vmIp).ToList();

            // Flush our chain
            await _executor.ExecuteAsync("iptables", $"-t nat -F {CHAIN_NAME}", ct);

            // Recreate rules for other VMs
            foreach (var mapping in otherVmMappings)
            {
                await CreateForwardingAsync(
                    mapping.VmPrivateIp,
                    mapping.VmPort,
                    mapping.PublicPort,
                    mapping.Protocol,
                    ct);
            }

            await SaveRulesAsync(ct);

            _logger.LogInformation("✓ Removed all forwarding rules for VM {VmIp}", vmIp);
            return true;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Error removing forwarding rules for VM {VmIp}", vmIp);
            return false;
        }
        finally
        {
            _lock.Release();
        }
    }

    public async Task ReconcileRulesAsync(CancellationToken ct = default)
    {
        if (!_isLinux)
        {
            _logger.LogDebug("Skipping reconciliation on non-Linux platform");
            return;
        }

        await _lock.WaitAsync(ct);
        try
        {
            _logger.LogInformation("Reconciling port forwarding rules from database...");

            // Check if relay VM exists and flush its rules first
            var relayVmIp = await GetRelayVmIpAsync(ct);
            if (relayVmIp != null)
            {
                _logger.LogInformation("Relay VM found at {RelayVmIp}, flushing its port forwarding rules", relayVmIp);
                await FlushRelayVmRulesAsync(relayVmIp, ct);
            }

            // Ensure chain exists
            await EnsureChainExistsAsync(ct);

            // Flush existing rules in our chain
            await _executor.ExecuteAsync("iptables", $"-t nat -F {CHAIN_NAME}", ct);

            // Get all active mappings from database
            var mappings = await _repository.GetAllActiveAsync();

            _logger.LogInformation("Recreating {Count} port forwarding rules", mappings.Count);

            // Recreate all rules
            foreach (var mapping in mappings)
            {
                // Call internal method directly - we already hold the lock
                await CreateForwardingInternalAsync(
                    mapping.VmPrivateIp,
                    mapping.VmPort,
                    mapping.PublicPort,
                    mapping.Protocol,
                    ct);
            }

            await SaveRulesAsync(ct);

            _logger.LogInformation("✓ Reconciliation complete: {Count} rules restored", mappings.Count);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to reconcile port forwarding rules");
        }
        finally
        {
            _lock.Release();
        }
    }

    public async Task<bool> RuleExistsAsync(int publicPort, CancellationToken ct = default)
    {
        if (!_isLinux)
        {
            return false;
        }

        try
        {
            var result = await _executor.ExecuteAsync(
                "iptables",
                $"-t nat -L {CHAIN_NAME} -n --line-numbers",
                ct);

            if (result.Success)
            {
                return result.StandardOutput.Contains($"dpt:{publicPort}");
            }

            return false;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Create iptables DNAT rule for specific protocol
    /// </summary>
    private async Task CreateIptablesRuleAsync(
        string protocol,
        string vmIp,
        int vmPort,
        int publicPort,
        CancellationToken ct)
    {
        // FORWARD: Allow traffic to reach the VM (must be BEFORE DNAT to bypass Libvirt's REJECT rules)
        // Insert at position 1 to ensure it's processed before Docker/Libvirt chains
        var forwardRule = $"-p {protocol} -d {vmIp} --dport {vmPort} -j ACCEPT";

        // Reconciling creates rules that may be there already; don't pile them up.
        await _executor.ExecuteAsync("iptables", $"-D FORWARD {forwardRule}", ct);
        var result = await _executor.ExecuteAsync("iptables", $"-I FORWARD 1 {forwardRule}", ct);
        if (!result.Success)
        {
            _logger.LogWarning(
                "Failed to create FORWARD rule: {Error}",
                result.StandardError);
        }

        // PREROUTING DNAT: Rewrite destination
        var preRoutingRule = $"-t nat -A {CHAIN_NAME} -p {protocol} --dport {publicPort} -j DNAT --to-destination {vmIp}:{vmPort}";

        result = await _executor.ExecuteAsync("iptables", preRoutingRule, ct);
        if (!result.Success)
        {
            throw new Exception($"Failed to create DNAT rule: {result.StandardError}");
        }

        _logger.LogDebug(
            "Created {Protocol} iptables rules (FORWARD + DNAT): :{PublicPort} → {VmIp}:{VmPort}",
            protocol.ToUpper(), publicPort, vmIp, vmPort);
    }

    /// <summary>
    /// Ensure our custom chain exists
    /// </summary>
    private async Task EnsureChainExistsAsync(CancellationToken ct)
    {
        // Create chain if it doesn't exist
        var result = await _executor.ExecuteAsync(
            "iptables",
            $"-t nat -N {CHAIN_NAME}",
            ct);

        // If chain already exists, that's fine (exit code 1)
        if (!result.Success && !result.StandardError.Contains("Chain already exists"))
        {
            _logger.LogWarning("Failed to create chain {Chain}: {Error}",
                CHAIN_NAME, result.StandardError);
        }

        // Ensure our chain is called from PREROUTING
        result = await _executor.ExecuteAsync(
            "iptables",
            $"-t nat -C PREROUTING -j {CHAIN_NAME}",
            ct);

        if (!result.Success)
        {
            // Chain not in PREROUTING, add it
            result = await _executor.ExecuteAsync(
                "iptables",
                $"-t nat -A PREROUTING -j {CHAIN_NAME}",
                ct);

            if (result.Success)
            {
                _logger.LogInformation("✓ Created iptables chain {Chain}", CHAIN_NAME);
            }
        }

        // A customer VM can also call an opened port of another VM on this node. It must see
        // the host as the caller: VMs can't answer each other directly.
        const string throughHost = "POSTROUTING -s 192.168.122.0/24 -d 192.168.122.0/24 " +
                                   "-m conntrack --ctstate DNAT -j MASQUERADE";
        result = await _executor.ExecuteAsync("iptables", $"-t nat -C {throughHost}", ct);
        if (!result.Success)
        {
            result = await _executor.ExecuteAsync("iptables", $"-t nat -I {throughHost}", ct);
            if (!result.Success)
                _logger.LogWarning("VMs on this node can't call each other's opened ports: {Error}", result.StandardError);
        }
    }

    /// <summary>
    /// Save iptables rules persistently
    /// </summary>
    private async Task SaveRulesAsync(CancellationToken ct)
    {
        try
        {
            // Try iptables-save with netfilter-persistent (Debian/Ubuntu)
            var result = await _executor.ExecuteAsync(
                "netfilter-persistent",
                "save",
                ct);

            if (result.Success)
            {
                _logger.LogDebug("Saved iptables rules via netfilter-persistent");
                return;
            }

            // Fallback: iptables-save to file (RHEL/CentOS)
            result = await _executor.ExecuteAsync(
                "sh",
                "-c \"iptables-save > /etc/sysconfig/iptables\"",
                ct);

            if (result.Success)
            {
                _logger.LogDebug("Saved iptables rules to /etc/sysconfig/iptables");
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to save iptables rules persistently");
        }
    }

    /// <summary>
    /// Check if IP is in the DeCloud tunnel network (10.20.0.0/16)
    /// </summary>
    private bool IsTunnelIp(string ip)
    {
        return ip.StartsWith(TUNNEL_IP_PREFIX, StringComparison.Ordinal);
    }

    /// <summary>
    /// Find the local relay VM that manages WireGuard tunnels.
    /// Returns the relay VM's IP address if found, null otherwise.
    /// </summary>
    public async Task<string?> GetRelayVmIpAsync(CancellationToken ct)
    {
        try
        {
            var relayVm = _vmManager
                .GetAllVms(Shared.Enums.VmRole.Relay, Shared.Enums.VmStatus.Running)
                .FirstOrDefault();
            if (relayVm is null)
            {
                _logger.LogDebug("No relay VM found on this node");
                return null;
            }

            // The address gets into the VM's record some 15 s after its start.
            // A small relay VM is up, and reports in, before that.
            return string.IsNullOrEmpty(relayVm.Spec.IpAddress)
                ? await _vmManager.GetVmIpAddressAsync(relayVm.VmId, ct)
                : relayVm.Spec.IpAddress;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to query for relay VM");
            return null;
        }
    }

    /// <summary>
    /// Create port forwarding rules inside the relay VM via its API.
    /// This sets up the second hop: relay VM port -> tunnel IP
    /// </summary>
    private async Task CreateRelayVmForwardingAsync(
        string relayVmIp,
        int publicPort,
        string tunnelIp,
        int tunnelPort,
        PortProtocol protocol,
        CancellationToken ct)
    {
        try
        {
            var httpClient = new HttpClient
            {
                Timeout = TimeSpan.FromSeconds(10)
            };

            var request = new
            {
                public_port = publicPort,
                tunnel_ip = tunnelIp,
                tunnel_port = tunnelPort,
                protocol = protocol switch
                {
                    PortProtocol.TCP => "tcp",
                    PortProtocol.UDP => "udp",
                    PortProtocol.Both => "both",
                    _ => "tcp"
                }
            };

            var json = System.Text.Json.JsonSerializer.Serialize(request);
            var content = new StringContent(json, System.Text.Encoding.UTF8, "application/json");

            // The relay VM fail-closes this POST without a valid Bearer token. Present the
            // token this node holds for its local relay obligation; fail loud if it is absent,
            // rather than letting the relay VM turn it into an opaque 401.
            if (!await TrySetRelayAuthAsync(httpClient, ct))
            {
                throw new InvalidOperationException(
                    "Relay API token unavailable in local obligation state — cannot create relay VM forwarding");
            }

            _logger.LogInformation(
                "Calling relay VM API to create second hop: {RelayVmIp}:{PublicPort} → {TunnelIp}:{TunnelPort}",
                relayVmIp, publicPort, tunnelIp, tunnelPort);

            var response = await httpClient.PostAsync(
                $"http://{relayVmIp}:8080/api/relay/add-port-forward",
                content,
                ct);

            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync(ct);
                _logger.LogError(
                    "Failed to create relay VM forwarding: {StatusCode} - {Error}",
                    response.StatusCode, errorBody);
                throw new Exception($"Relay VM API returned {response.StatusCode}: {errorBody}");
            }

            _logger.LogInformation(
                "✓ Relay VM forwarding created: {RelayVmIp}:{PublicPort} → {TunnelIp}:{TunnelPort}",
                relayVmIp, publicPort, tunnelIp, tunnelPort);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex,
                "Failed to create relay VM forwarding for {TunnelIp}:{TunnelPort}",
                tunnelIp, tunnelPort);
            throw;
        }
    }

    /// <summary>
    /// Remove port forwarding rules inside the relay VM via its API.
    /// This removes the second hop: relay VM port -> tunnel IP
    /// </summary>
    private async Task RemoveRelayVmForwardingAsync(
        string relayVmIp,
        int publicPort,
        PortProtocol protocol,
        CancellationToken ct)
    {
        try
        {
            var protocolStr = protocol switch
            {
                PortProtocol.TCP => "tcp",
                PortProtocol.UDP => "udp",
                PortProtocol.Both => "both",
                _ => throw new ArgumentException($"Invalid protocol: {protocol}")
            };

            var payload = new
            {
                public_port = publicPort,
                protocol = protocolStr
            };

            using var httpClient = new HttpClient();
            httpClient.Timeout = TimeSpan.FromSeconds(10);

            // Best-effort auth: relay VM fail-closes without it; missing token is logged below
            // via the non-success path rather than aborting cleanup.
            await TrySetRelayAuthAsync(httpClient, ct);

            var content = new StringContent(
                System.Text.Json.JsonSerializer.Serialize(payload),
                System.Text.Encoding.UTF8,
                "application/json");

            var response = await httpClient.PostAsync(
                $"http://{relayVmIp}:8080/api/relay/remove-port-forward",
                content,
                ct);

            if (!response.IsSuccessStatusCode)
            {
                var errorBody = await response.Content.ReadAsStringAsync(ct);
                _logger.LogWarning(
                    "Failed to remove relay VM forwarding for port {PublicPort}: {StatusCode} - {Error}",
                    publicPort, response.StatusCode, errorBody);
                // Don't throw - allow host cleanup to continue
            }
            else
            {
                _logger.LogInformation(
                    "✓ Relay VM forwarding removed: port {PublicPort}",
                    publicPort);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "Failed to remove relay VM forwarding for port {PublicPort}",
                publicPort);
            // Don't throw - allow host cleanup to continue
        }
    }

    /// <summary>
    /// Flush all port forwarding rules inside the relay VM via its API.
    /// Used during reconciliation to clear stale rules.
    /// </summary>
    private async Task FlushRelayVmRulesAsync(
        string relayVmIp,
        CancellationToken ct)
    {
        try
        {
            using var httpClient = new HttpClient();
            httpClient.Timeout = TimeSpan.FromSeconds(10);

            // Best-effort auth: relay VM fail-closes without it; missing token is logged below
            // via the non-success path rather than aborting reconciliation.
            await TrySetRelayAuthAsync(httpClient, ct);

            var response = await httpClient.PostAsync(
                $"http://{relayVmIp}:8080/api/relay/flush-port-forwards",
                null,
                ct);

            if (response.IsSuccessStatusCode)
            {
                _logger.LogInformation("✓ Flushed relay VM port forwarding rules");
            }
            else
            {
                var errorBody = await response.Content.ReadAsStringAsync(ct);
                _logger.LogWarning(
                    "Failed to flush relay VM rules: {StatusCode} - {Error}",
                    response.StatusCode, errorBody);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to flush relay VM rules - will continue with reconciliation");
            // Don't throw - allow reconciliation to continue
        }
    }
}