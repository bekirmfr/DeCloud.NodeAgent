using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using System.Text;
using System.Text.Json;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Background service that monitors per-service readiness of running VMs
/// using qemu-guest-agent commands through the virtio channel.
/// Polls every 10 seconds. Reports results via HeartbeatService.
/// </summary>
public class VmReadinessMonitor : BackgroundService
{
    private readonly IVmManager _vmManager;
    private readonly VmRepository _repository;
    private readonly ICommandExecutor _commandExecutor;
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ILogger<VmReadinessMonitor> _logger;
    private static readonly TimeSpan PollInterval = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan GuestExecWait = TimeSpan.FromSeconds(3);
    private static readonly TimeSpan RecheckInterval = TimeSpan.FromSeconds(60);

    /// <summary>
    /// Number of consecutive failed guest-agent probes required before
    /// transitioning a GuestAgentPing service to Failed. Mirrors the
    /// Kubernetes liveness-probe failureThreshold default (3).
    ///
    /// A single virsh qemu-agent-command failure is not, by itself, evidence
    /// of VM death — the virtio-serial channel is known to hiccup during
    /// transient conditions (node-agent restart, libvirt reconnect, tap
    /// re-attach by SystemVmWatchdog, brief guest scheduler stall). Requiring
    /// N consecutive misses keeps the contract of ServiceStatus.Failed
    /// (sustained, real failure) intact and prevents the SystemVmReconciler
    /// matrix from issuing premature delete+redeploy on a transient signal.
    /// </summary>
    private const int GuestAgentFailureThreshold = 3;

    public VmReadinessMonitor(
        IVmManager vmManager,
        VmRepository repository,
        ICommandExecutor commandExecutor,
        IHttpClientFactory httpClientFactory,
        ILogger<VmReadinessMonitor> logger)
    {
        _vmManager = vmManager;
        _repository = repository;
        _commandExecutor = commandExecutor;
        _httpClientFactory = httpClientFactory;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("VmReadinessMonitor started — polling every {Interval}s", PollInterval.TotalSeconds);

        // Wait for VMs to be loaded from database
        await Task.Delay(TimeSpan.FromSeconds(15), stoppingToken);

        while (!stoppingToken.IsCancellationRequested)
        {
            try
            {
                await CheckAllVmsAsync(stoppingToken);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogError(ex, "VmReadinessMonitor cycle failed");
            }

            await Task.Delay(PollInterval, stoppingToken);
        }
    }

    private async Task CheckAllVmsAsync(CancellationToken ct)
    {
        var allVms = _vmManager.GetAllVms();

        // Boot-time readiness + liveness re-verification for opted-in services.
        var runningVms = allVms
            .Where(vm => vm.Status == VmStatus.Running
                      && vm.Services.Count > 0
                      && (!vm.IsFullyReady || vm.Services.Any(s => s.LivenessCheck)))
            .ToList();

        foreach (var vm in runningVms)
        {
            try
            {
                await CheckVmServicesAsync(vm, ct);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogWarning(ex, "Failed to check readiness for VM {VmId}", vm.VmId);
            }
        }

        // Guest-agent liveness ping for fully-ready VMs (LastHeartbeat update).
        // VmHealthService uses LastHeartbeat to detect stale tenant VMs.
        var fullyReadyVms = allVms
            .Where(vm => vm.Status == VmStatus.Running && vm.IsFullyReady)
            .ToList();

        foreach (var vm in fullyReadyVms)
        {
            try
            {
                if (await IsGuestAgentReady(vm.VmId, ct))
                {
                    vm.LastHeartbeat = DateTime.UtcNow;
                    await _repository.UpdateLastHeartbeatAsync(vm.VmId, vm.LastHeartbeat);
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogWarning(ex, "Failed to ping guest agent for VM {VmId}", vm.VmId);
            }
        }
    }

    private async Task CheckVmServicesAsync(VmInstance vm, CancellationToken ct)
    {
        var domainName = vm.VmId;
        bool anyChanged = false;

        // Evaluate timeouts BEFORE the guest agent gate so that services don't stay
        // Pending forever when qemu-guest-agent never starts (e.g. missing package).
        var systemService = vm.Services.FirstOrDefault(s => s.Name == "System");
        foreach (var service in vm.Services)
        {
            if (service.Status is ServiceStatus.Ready
                or ServiceStatus.TimedOut
                or ServiceStatus.Failed)
                continue;

            var timeoutBase = service.Name == "System"
                ? (vm.StartedAt ?? vm.CreatedAt)
                : (systemService?.ReadyAt ?? vm.StartedAt ?? vm.CreatedAt);
            var elapsed = (DateTime.UtcNow - timeoutBase).TotalSeconds;
            if (elapsed > service.TimeoutSeconds)
            {
                service.Status = ServiceStatus.TimedOut;
                service.LastCheckAt = DateTime.UtcNow;
                anyChanged = true;
                _logger.LogWarning(
                    "Service {Service} on VM {VmId} timed out after {Timeout}s (guest agent may not be running)",
                    service.Name, vm.VmId, service.TimeoutSeconds);
            }
        }

        // ── GuestAgentPing: host-side, runs before the gate ──────────────
        foreach (var service in vm.Services.Where(s => s.CheckType == CheckType.GuestAgentPing))
        {
            // Apply same cadence rules as other services
            if (service.Status == ServiceStatus.Ready)
            {
                if (!service.LivenessCheck) continue;
                var since = service.LastCheckAt.HasValue
                    ? (DateTime.UtcNow - service.LastCheckAt.Value).TotalSeconds
                    : double.MaxValue;
                if (since < RecheckInterval.TotalSeconds) continue;
            }
            else if (service.Status is ServiceStatus.TimedOut or ServiceStatus.Failed)
            {
                var since = service.LastCheckAt.HasValue
                    ? (DateTime.UtcNow - service.LastCheckAt.Value).TotalSeconds
                    : double.MaxValue;
                if (since < RecheckInterval.TotalSeconds) continue;
            }

            var alive = await IsGuestAgentReady(domainName, ct);
            var prev = service.Status;

            if (alive)
            {
                service.ConsecutiveFailures = 0;
                if (prev != ServiceStatus.Ready)
                {
                    service.Status = ServiceStatus.Ready;
                    service.ReadyAt = DateTime.UtcNow;
                    service.StatusMessage = null;
                    _logger.LogInformation(prev is ServiceStatus.TimedOut or ServiceStatus.Failed
                        ? "Service {Service} on VM {VmId} RECOVERED from {Prev}"
                        : "Service {Service} on VM {VmId} is READY",
                        service.Name, vm.VmId, prev);
                }
            }
            else
            {
                // Transient miss vs. sustained failure: only downgrade to Failed
                // after GuestAgentFailureThreshold consecutive probes have missed.
                // Aligns to the Kubernetes liveness-probe failureThreshold contract.
                //
                // The natural system boundary being respected here is the meaning
                // of ServiceStatus.Failed itself — sustained, real failure — which
                // the SystemVmReconciler matrix consumes as Reality.Unhealthy. A
                // single virtio-channel reconnect miss (notably after node-agent
                // restart, while SystemVmWatchdog is still re-attaching tap
                // interfaces) is not that boundary, and previously caused the
                // matrix to issue Delete on perfectly healthy system VMs.
                service.ConsecutiveFailures++;

                if (service.ConsecutiveFailures >= GuestAgentFailureThreshold)
                {
                    service.Status = ServiceStatus.Failed;
                    service.StatusMessage =
                        $"Guest agent unreachable ({service.ConsecutiveFailures} consecutive probes)";
                    if (prev != ServiceStatus.Failed)
                        _logger.LogWarning(
                            "Service {Service} on VM {VmId} FAILED — guest agent unreachable after {Count} consecutive probes",
                            service.Name, vm.VmId, service.ConsecutiveFailures);
                }
                else
                {
                    // Leave Status unchanged so IsFullyReady is not perturbed;
                    // log the miss at Debug for diagnosability without escalation noise.
                    _logger.LogDebug(
                        "Service {Service} on VM {VmId} guest-agent probe miss {Count}/{Threshold} — not yet downgrading",
                        service.Name, vm.VmId, service.ConsecutiveFailures, GuestAgentFailureThreshold);
                }
            }

            service.LastCheckAt = DateTime.UtcNow;
            if (service.Status != prev) anyChanged = true;
        }

        // Check if guest agent is responding — needed for active probing
        // Use GuestAgentPing result if declared; otherwise probe directly.
        var agentPingService = vm.Services
            .FirstOrDefault(s => s.CheckType == CheckType.GuestAgentPing);
        var agentAlive = agentPingService != null
            ? agentPingService.Status == ServiceStatus.Ready
            : await IsGuestAgentReady(domainName, ct);

        if (!agentAlive)
        {
            // Guest-exec checks can't run without the agent. For SYSTEM VMs, fall
            // back to a host-side dashboard probe over virbr0 so a genuinely dead
            // service stack is detected instead of frozen at stale Ready — the gap
            // that stranded relay/dht/blockstore VMs when the agent channel died
            // while the in-guest services were also down.
            if (vm.Spec.Category == VmCategory.System)
            {
                var dashAlive = await IsSystemVmDashboardReachableAsync(vm, ct);
                foreach (var svc in vm.Services.Where(s =>
                             s.LivenessCheck && s.CheckType != CheckType.GuestAgentPing))
                {
                    if (dashAlive)
                    {
                        // Service stack confirmed alive over the network — hold the
                        // line. Precise per-service recovery resumes via guest-exec
                        // once the agent reconnects.
                        svc.ConsecutiveFailures = 0;
                    }
                    else if (svc.Status == ServiceStatus.Ready)
                    {
                        svc.ConsecutiveFailures++;
                        svc.LastCheckAt = DateTime.UtcNow;
                        if (svc.ConsecutiveFailures >= GuestAgentFailureThreshold)
                        {
                            svc.Status = ServiceStatus.Failed;
                            svc.StatusMessage =
                                "Dashboard unreachable over network (guest agent also down)";
                            anyChanged = true;
                            _logger.LogWarning(
                                "Service {Service} on system VM {VmId} FAILED — dashboard port " +
                                "unreachable over virbr0 and guest agent down ({Count} consecutive)",
                                svc.Name, vm.VmId, svc.ConsecutiveFailures);
                        }
                    }
                }
            }
            else
            {
                _logger.LogDebug("Guest agent not ready for VM {VmId}, skipping active checks", vm.VmId);
            }

            if (anyChanged)
                await _repository.SaveVmAsync(vm);
            return;
        }

        // It just answered. Without this, a VM that took long to boot would be ready with an old
        // sign of life, and VmHealthService could reset it before the ping at the end of the round.
        if (agentPingService == null) vm.LastHeartbeat = DateTime.UtcNow;

        bool systemReady = systemService?.Status == ServiceStatus.Ready;

        foreach (var service in vm.Services)
        {
            if (service.CheckType == CheckType.GuestAgentPing)
                continue;

            if (service.Status == ServiceStatus.Ready)
            {
                if (!service.LivenessCheck)
                    continue;
                var sinceLast = service.LastCheckAt.HasValue
                    ? (DateTime.UtcNow - service.LastCheckAt.Value).TotalSeconds
                    : double.MaxValue;
                if (sinceLast < RecheckInterval.TotalSeconds)
                    continue;
                // Fall through to execute the check.
            }

            // Self-healing: recheck TimedOut/Failed services at a slower interval
            if (service.Status is ServiceStatus.TimedOut or ServiceStatus.Failed)
            {
                var sinceLastCheck = service.LastCheckAt.HasValue
                    ? (DateTime.UtcNow - service.LastCheckAt.Value).TotalSeconds
                    : double.MaxValue;
                if (sinceLastCheck < RecheckInterval.TotalSeconds)
                    continue;
            }

            // Gate: non-System services wait for System to be Ready
            if (service.Name != "System" && !systemReady)
            {
                if (service.Status != ServiceStatus.Pending)
                {
                    service.Status = ServiceStatus.Pending;
                    anyChanged = true;
                }
                continue;
            }

            // Execute the check
            var (success, failed, diagnostic) = await ExecuteServiceCheckAsync(domainName, service, ct);
            var previousStatus = service.Status;

            if (success)
            {
                if (previousStatus is ServiceStatus.TimedOut or ServiceStatus.Failed)
                {
                    _logger.LogInformation(
                        "Service {Service} on VM {VmId} RECOVERED from {PreviousStatus} (port: {Port})",
                        service.Name, vm.VmId, previousStatus, service.Port);
                }
                else if (previousStatus != ServiceStatus.Ready)
                {
                    _logger.LogInformation("Service {Service} on VM {VmId} is READY (port: {Port})",
                        service.Name, vm.VmId, service.Port);
                }
                service.ConsecutiveFailures = 0;
                service.Status = ServiceStatus.Ready;
                service.ReadyAt = DateTime.UtcNow;
                service.LastCheckAt = DateTime.UtcNow;
                service.StatusMessage = null; // clear stale failure message

                // Persist last successful response for HttpGet checks.
                // When the VM dies, this snapshot shows the pre-crash state
                // (memory pressure, OOM count) in ServicesJson on the deleted record.
                if (service.CheckType == CheckType.HttpGet && diagnostic is not null)
                    service.LastSuccessBody = diagnostic;

                // If System just became ready, allow other services to start checking
                if (service.Name == "System") systemReady = true;
            }
            else if (failed)
            {
                service.Status = ServiceStatus.Failed;
                service.StatusMessage = diagnostic;
                service.LastCheckAt = DateTime.UtcNow;
                if (previousStatus != ServiceStatus.Failed)
                    _logger.LogWarning("Service {Service} on VM {VmId} FAILED", service.Name, vm.VmId);
            }
            else
            {
                if (previousStatus == ServiceStatus.Ready)
                {
                    // Liveness re-check failure: service was Ready but the probe
                    // missed. Apply the same consecutive-failures threshold the
                    // GuestAgentPing path uses (Kubernetes liveness-probe contract).
                    //
                    // Without this, a single transient miss on the first cycle
                    // after a host or agent restart — when the in-guest listener
                    // hasn't finished binding yet — flips Ready → Failed instantly.
                    // The SystemVmReconciler matrix then observes Reality.Unhealthy
                    // with pending=null (the in-memory IOutstandingCommands resets
                    // on agent start) and issues an unnecessary Delete + redeploy
                    // of perfectly healthy system VMs.
                    service.ConsecutiveFailures++;
                    service.LastCheckAt = DateTime.UtcNow;

                    if (service.ConsecutiveFailures >= GuestAgentFailureThreshold)
                    {
                        service.Status = ServiceStatus.Failed;
                        service.StatusMessage = diagnostic ?? "Liveness check failed";
                        _logger.LogWarning(
                            "Service {Service} on VM {VmId} FAILED liveness check (port {Port}) — " +
                            "{Count} consecutive probes missed",
                            service.Name, vm.VmId, service.Port, service.ConsecutiveFailures);
                    }
                    else
                    {
                        // Leave Status=Ready so IsFullyReady is not perturbed.
                        // Log at Debug for diagnosability without escalation noise.
                        _logger.LogDebug(
                            "Service {Service} on VM {VmId} liveness probe miss {Count}/{Threshold} " +
                            "(port {Port}) — not yet downgrading",
                            service.Name, vm.VmId,
                            service.ConsecutiveFailures, GuestAgentFailureThreshold,
                            service.Port);
                    }
                }
                else
                {
                    // Boot-time path: don't downgrade TimedOut/Failed to Checking
                    if (previousStatus is not (ServiceStatus.TimedOut or ServiceStatus.Failed))
                        service.Status = ServiceStatus.Checking;
                    service.LastCheckAt = DateTime.UtcNow;
                }
            }

            if (service.Status != previousStatus) anyChanged = true;
        }

        if (anyChanged)
        {
            await _repository.SaveVmAsync(vm);
        }
    }

    /// <summary>
    /// Host-side liveness probe for a system VM, independent of the guest agent.
    /// Hits the dashboard port (ISystemVmService.DashboardPort) over virbr0 — the
    /// same host-reachable endpoint SystemVmController's proxy and SystemVmWatchdog
    /// use, and uniform across relay/dht/blockstore (unlike the per-role API ports,
    /// where DHT's :5080 binds localhost-only). ANY HTTP response means the service
    /// stack is alive; only a refused or timed-out connection counts as failure.
    /// This signal does not freeze when the guest agent dies.
    /// </summary>
    private async Task<bool> IsSystemVmDashboardReachableAsync(VmInstance vm, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(vm.Spec.IpAddress)) return false;
        var url = $"http://{vm.Spec.IpAddress}:{ISystemVmService.DashboardPort}/";
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(3));
            var client = _httpClientFactory.CreateClient("VmProxy");
            using var resp = await client.GetAsync(
                url, HttpCompletionOption.ResponseHeadersRead, cts.Token);
            return true; // any HTTP response = service stack alive
        }
        catch (HttpRequestException)
        {
            return false; // connection refused / unreachable
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            return false; // probe timed out
        }
    }

    /// <summary>
    /// Check if qemu-guest-agent is responding via guest-ping.
    /// </summary>
    private async Task<bool> IsGuestAgentReady(string domain, CancellationToken ct)
    {
        try
        {
            var result = await _commandExecutor.ExecuteAsync(
                "virsh", VirshQemuAgentArgs(domain, "{\"execute\":\"guest-ping\"}"),
                TimeSpan.FromSeconds(5), ct);
            return result.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Build virsh arguments for qemu-agent-command with proper escaping.
    /// .NET Process.Start splits Arguments using Windows-style rules even on Linux:
    /// double quotes delimit argument groups, backslash-quote (\") is a literal quote.
    /// Single quotes have NO special meaning, so '{"execute":"guest-ping"}' fails
    /// because the inner double quotes are consumed as group delimiters.
    /// </summary>
    private static string VirshQemuAgentArgs(string domain, string jsonCommand)
    {
        var escaped = jsonCommand.Replace("\\", "\\\\").Replace("\"", "\\\"");
        return $"qemu-agent-command {domain} \"{escaped}\"";
    }

    /// <summary>
    /// Execute a service check via qemu-guest-agent guest-exec.
    /// Returns (success, hardFailed). hardFailed is true only for cloud-init error state.
    /// </summary>
    private async Task<(bool success, bool failed, string? diagnostic)> ExecuteServiceCheckAsync(
        string domain, VmServiceModel service, CancellationToken ct)
    {
        string path;
        string[] args;

        switch (service.CheckType)
        {
            case CheckType.CloudInitDone:
                // Not bash: Alpine comes without it.
                path = "/bin/sh";
                args = new[] { "-c", "test -f /var/lib/cloud/instance/boot-finished" };
                break;

            case CheckType.TcpPort:
                path = "/usr/bin/nc";
                args = new[] { "-zv", "-w2", "localhost", service.Port?.ToString() ?? "0" };
                break;

            case CheckType.HttpGet:
                path = "/usr/bin/curl";
                var url = $"http://localhost:{service.Port}{service.HttpPath ?? "/"}";
                // -s: silent (no progress bar). --fail-with-body: a non-2xx/3xx
                // response is a FAILED check (exit 22) — a reverse proxy answering
                // 502 for a dead upstream must not read as Ready (ai-chatbot nginx
                // → Open WebUI). Unlike plain -f, the response body is still
                // emitted, so guest-exec captures it for diagnostics on failure.
                // Requires curl >= 7.76 (Ubuntu 22.04 ships 7.81).
                args = new[] { "-s", "-m", "5", "--fail-with-body", url };
                break;

            case CheckType.ExecCommand:
                path = "/bin/bash";
                args = new[] { "-c", service.ExecCommand ?? "true" };
                break;

            default:
                return (false, false, null);
        }

        // Build guest-exec JSON
        var argsJson = string.Join(",", args.Select(a => $"\"{EscapeJson(a)}\""));
        var execCmd = $"{{\"execute\":\"guest-exec\",\"arguments\":{{\"path\":\"{EscapeJson(path)}\",\"arg\":[{argsJson}],\"capture-output\":true}}}}";

        try
        {
            // Step 1: Send guest-exec, get PID
            var execResult = await _commandExecutor.ExecuteAsync(
                "virsh", VirshQemuAgentArgs(domain, execCmd),
                TimeSpan.FromSeconds(10), ct);

            if (execResult.ExitCode != 0) return (false, false, null);

            var execJson = JsonDocument.Parse(execResult.StandardOutput.Trim());
            var pid = execJson.RootElement.GetProperty("return").GetProperty("pid").GetInt64();

            // Step 2: Wait, then get exit status
            await Task.Delay(GuestExecWait, ct);

            var statusCmd = $"{{\"execute\":\"guest-exec-status\",\"arguments\":{{\"pid\":{pid}}}}}";
            var statusResult = await _commandExecutor.ExecuteAsync(
                "virsh", VirshQemuAgentArgs(domain, statusCmd),
                TimeSpan.FromSeconds(10), ct);

            if (statusResult.ExitCode != 0) return (false, false, null);

            var statusJson = JsonDocument.Parse(statusResult.StandardOutput.Trim());
            var ret = statusJson.RootElement.GetProperty("return");

            if (!ret.GetProperty("exited").GetBoolean())
            {
                // Process still running — not ready yet
                return (false, false, null);
            }

            var exitCode = ret.GetProperty("exitcode").GetInt32();

            // Extract stdout/stderr from guest-exec-status for diagnostics.
            // Fields are base64-encoded and optional — only present when the
            // command produced output and capture-output was true.
            // Capture output on both success and failure.
            // Success: health endpoint response body (memory, peers, OOM count).
            // Failure: curl error message (connection refused, timeout).
            string? diagnostic = DecodeGuestExecOutput(ret);

            return (exitCode == 0, false, diagnostic);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Guest-exec failed for {Service} on {Domain}", service.Name, domain);
            return (false, false, ex.Message);
        }
    }

    private static string EscapeJson(string s) =>
        s.Replace("\\", "\\\\").Replace("\"", "\\\"");

    /// <summary>
    /// Decode stdout and stderr from a guest-exec-status return object.
    /// Both fields are base64-encoded and optional. Returns a combined
    /// string truncated to 512 chars to avoid bloating ServicesJson.
    /// </summary>
    private static string? DecodeGuestExecOutput(JsonElement ret)
    {
        const int MaxLen = 512;

        var parts = new List<string>(2);

        if (ret.TryGetProperty("out-data", out var outData))
        {
            try
            {
                var decoded = Encoding.UTF8.GetString(
                    Convert.FromBase64String(outData.GetString() ?? ""));
                var trimmed = decoded.Trim();
                if (trimmed.Length > 0)
                    parts.Add(trimmed);
            }
            catch { /* malformed base64 — skip */ }
        }

        if (ret.TryGetProperty("err-data", out var errData))
        {
            try
            {
                var decoded = Encoding.UTF8.GetString(
                    Convert.FromBase64String(errData.GetString() ?? ""));
                var trimmed = decoded.Trim();
                if (trimmed.Length > 0)
                    parts.Add("stderr: " + trimmed);
            }
            catch { /* malformed base64 — skip */ }
        }

        if (parts.Count == 0)
            return null;

        var combined = string.Join(" | ", parts);
        return combined.Length > MaxLen
            ? combined[..MaxLen]
            : combined;
    }
}
