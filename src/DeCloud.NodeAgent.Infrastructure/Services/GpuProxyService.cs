using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging;
using System.Diagnostics;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Manages the lifecycle of the GPU proxy daemon — a host-side process
/// that bridges CUDA calls from guest VMs over virtio-vsock.
///
/// Started automatically when the node has GPU(s) but no IOMMU (proxy mode).
/// Stopped when no GPU-proxied VMs remain.
/// </summary>
public class GpuProxyService
{
    private readonly ICommandExecutor _executor;
    private readonly IResourceDiscoveryService _resourceDiscovery;
    private readonly ILogger<GpuProxyService> _logger;

    private Process? _daemonProcess;
    private readonly SemaphoreSlim _lock = new(1, 1);
    private bool _isRunning;
    private int _consecutiveCrashes;

    /// <summary>
    /// Path to the gpu-proxy-daemon binary.
    /// Set via configuration or auto-detected.
    /// </summary>
    public string DaemonPath { get; set; } = "/usr/local/bin/gpu-proxy-daemon";

    /// <summary>
    /// Path to the CUDA shim .so (injected into VMs via cloud-init).
    /// </summary>
    public string ShimPath { get; set; } = "/usr/local/lib/decloud-gpu-shim/libdecloud_cuda_shim.so";

    /// <summary>
    /// Host-side directory exposed to VMs via virtiofs for shim delivery.
    /// The shim .so is symlinked/copied here so the guest can mount it.
    /// </summary>
    public string ShimShareDir { get; set; } = "/usr/local/lib/decloud-gpu-shim";

    /// <summary>
    /// Path to the gpu-proxy source tree for auto-rebuilding missing shims.
    /// </summary>
    public string GpuProxySrcDir { get; set; } = "/opt/decloud/DeCloud.NodeAgent/src/gpu-proxy";

    public string TokenFile = "/var/lib/decloud/gpu-proxy-tokens";

    /// <summary>
    /// Creates the file with the VMs' keys if it is missing, and makes it readable by the node agent's
    /// user only: a key gives its reader that VM's share of the card. Called before every write, and at
    /// start for files that older versions left readable by everyone.
    /// </summary>
    internal void ProtectTokenFile()
    {
        const UnixFileMode ownerOnly = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        using (new FileStream(TokenFile, new FileStreamOptions
               {
                   Mode = FileMode.OpenOrCreate, Access = FileAccess.Write,
                   Share = FileShare.ReadWrite, UnixCreateMode = ownerOnly
               })) { }
        File.SetUnixFileMode(TokenFile, ownerOnly);
    }

    public async Task AddTokenAsync(string line, CancellationToken ct)
    {
        ProtectTokenFile();
        await File.AppendAllTextAsync(TokenFile, line, ct);
    }

    /// <summary>Default vsock/TCP port the daemon listens on. Matches proto/gpu_proxy_proto.h GPU_PROXY_PORT.</summary>
    public const int DefaultPort = 9999;
    public int DaemonPort { get; set; } = DefaultPort;

    /// <summary>
    /// Maximum consecutive crashes before giving up on auto-restart.
    /// </summary>
    public int MaxCrashRestarts { get; set; } = 5;

    /// <summary>
    /// Default per-VM GPU memory quota in bytes. 0 = unlimited.
    /// Overridden per-VM via the SET_MEMORY_QUOTA protocol command.
    /// </summary>
    public long DefaultMemoryQuotaBytes { get; set; } = 0;

    /// <summary>
    /// Kernel execution timeout in seconds. 0 = disabled.
    /// Protects against runaway GPU kernels monopolizing the device.
    /// </summary>
    public int KernelTimeoutSeconds { get; set; } = 30;

    /// <summary>
    /// SEC-1 GPU isolation mode passed to the daemon via -i:
    ///   "auto"     — fork one worker process per VM when a GPU is present (default)
    ///   "threaded" — legacy shared CUDA context, NO cross-tenant isolation
    ///   "fork"     — force per-VM fork
    /// Resolved at launch as: env DECLOUD_GPU_ISOLATION → this property → "auto".
    /// Phase 3 (orchestrator) sets the env to "threaded" only on GPUs it has
    /// confirmed are single-tenant, reclaiming per-context VRAM.
    /// </summary>
    public string IsolationMode { get; set; } = "auto";

    /// <summary>
    /// Enable verbose (debug) logging on the daemon.
    /// When true, passes -v to the daemon and sets GPU_PROXY_VERBOSE=1,
    /// which enables LOG_DBG messages for all CUDA calls, kernel launches,
    /// memcpy operations, etc. Useful for diagnosing gibberish output or crashes.
    /// </summary>
    public bool VerboseLogging { get; set; } = false;

    public bool IsRunning => _isRunning;

    public GpuProxyService(
        ICommandExecutor executor,
        IResourceDiscoveryService resourceDiscovery,
        ILogger<GpuProxyService> logger)
    {
        _executor = executor;
        _resourceDiscovery = resourceDiscovery;
        _logger = logger;
    }

    /// <summary>
    /// Expected shim artifacts in the 9p share directory.
    /// If any are missing, triggers a rebuild from source.
    /// </summary>
    private static readonly string[] RequiredShimFiles =
    {
        "libdecloud_cuda_shim.so",
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libcublas_stub.so",
        "libcublasLt_stub.so",
        "libcuda_pytorch_stubs.so"   // PyTorch 2.3.x + Stable Diffusion Forge compat stubs
    };

    /// <summary>
    /// Ensure the host-side 9p share directory exists and contains all shim artifacts.
    /// Self-healing: if any artifacts are missing and gpu-proxy source is available,
    /// triggers 'make install-all-shims-compat' to rebuild and install automatically.
    /// </summary>
    private async Task EnsureShimShareDirectoryAsync()
    {
        try
        {
            if (!Directory.Exists(ShimShareDir))
            {
                Directory.CreateDirectory(ShimShareDir);
                _logger.LogInformation(
                    "Created GPU shim share directory: {Dir}", ShimShareDir);
            }

            // Check which artifacts are missing
            var missing = RequiredShimFiles
                .Where(f => !File.Exists(Path.Combine(ShimShareDir, f)))
                .ToList();

            if (missing.Count == 0)
            {
                _logger.LogDebug("All GPU shim artifacts present in {Dir}", ShimShareDir);
                return;
            }

            // Check if gpu-proxy source is available for rebuild
            var makefilePath = Path.Combine(GpuProxySrcDir, "Makefile");
            if (!File.Exists(makefilePath))
            {
                _logger.LogWarning(
                    "GPU shim artifacts missing: {Missing}. " +
                    "Source not found at {Src} — cannot auto-rebuild.",
                    string.Join(", ", missing), GpuProxySrcDir);
                return;
            }

            _logger.LogInformation(
                "GPU shim artifacts missing from 9p share: {Missing}. Triggering rebuild...",
                string.Join(", ", missing));

            // Detect Docker availability for compat builds
            var dockerCheck = await _executor.ExecuteAsync(
                "docker", "info", CancellationToken.None);
            var makeTarget = dockerCheck.Success
                ? "install-all-shims-compat"
                : "install-all-shims";

            // 'make install-all-shims-compat' builds ALL shims in Docker (glibc 2.31)
            // and installs directly to /usr/local/lib/decloud-gpu-shim/ (= ShimShareDir).
            var result = await _executor.ExecuteAsync(
                "make", $"-C {GpuProxySrcDir} {makeTarget}",
                CancellationToken.None);

            if (result.Success)
            {
                var stillMissing = RequiredShimFiles
                    .Where(f => !File.Exists(Path.Combine(ShimShareDir, f)))
                    .ToList();

                if (stillMissing.Count == 0)
                    _logger.LogInformation(
                        "GPU shims rebuilt and installed to {Dir}", ShimShareDir);
                else
                    _logger.LogWarning(
                        "GPU shim rebuild completed but still missing: {Missing}",
                        string.Join(", ", stillMissing));
            }
            else
            {
                _logger.LogWarning(
                    "GPU shim rebuild failed (exit={Exit}): {Err}",
                    result.ExitCode, result.StandardError?.Trim());
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "Failed to set up GPU shim share directory at {Dir}", ShimShareDir);
        }
    }

    /// <summary>
    /// Resolve the intended SEC-1 isolation mode: env DECLOUD_GPU_ISOLATION →
    /// IsolationMode property → "auto". Single source of truth shared by the
    /// launcher and the adoption verifier.
    /// </summary>
    private string ResolveIsolationMode()
    {
        var mode = Environment.GetEnvironmentVariable("DECLOUD_GPU_ISOLATION");
        if (string.IsNullOrWhiteSpace(mode))
            mode = IsolationMode;
        mode = mode?.Trim().ToLowerInvariant();
        if (mode is not ("auto" or "threaded" or "fork"))
        {
            _logger.LogWarning(
                "Unknown GPU isolation mode '{Mode}' — defaulting to auto (isolated)", mode);
            mode = "auto";
        }
        return mode!;
    }

    /// <summary>
    /// Decide whether a running gpu-proxy-daemon process may be ADOPTED, instead
    /// of trusting bare name-match. A daemon is adoptable only if it is the
    /// current installed binary AND running in the intended isolation mode.
    ///
    /// Reads /proc/&lt;pid&gt;/exe (real executable inode) and /proc/&lt;pid&gt;/cmdline
    /// (launch args). Returns true only on a verified match; logs the reason on
    /// mismatch so the caller can kill-and-relaunch.
    ///
    /// Fail-safe: any uncertainty (can't read /proc, exe deleted, no -i found)
    /// returns false → the caller relaunches a known-good daemon rather than
    /// adopting an unverifiable one.
    /// </summary>
    private bool IsAdoptableDaemon(int pid)
    {
        try
        {
            // (a) Currency: /proc/<pid>/exe must resolve to the current DaemonPath.
            //     A replaced binary shows up as a different target or "(deleted)".
            var exeLink = $"/proc/{pid}/exe";
            string? exeTarget = null;
            try
            {
                // .NET resolves the symlink target of /proc/<pid>/exe.
                var fi = new FileInfo(exeLink);
                exeTarget = fi.LinkTarget; // null on older runtimes
            }
            catch { /* fall through to readlink below */ }

            if (string.IsNullOrEmpty(exeTarget))
            {
                // Fallback: readlink via the shell (LinkTarget unavailable / null).
                var rl = _executor.ExecuteAsync("readlink", $"-f {exeLink}",
                    CancellationToken.None).GetAwaiter().GetResult();
                exeTarget = rl.Success ? rl.StandardOutput.Trim() : null;
            }

            if (string.IsNullOrEmpty(exeTarget))
            {
                _logger.LogWarning(
                    "GPU proxy daemon PID {Pid}: cannot resolve /proc/{Pid}/exe — not adopting", pid, pid);
                return false;
            }

            // Normalize: "(deleted)" suffix means the binary was replaced under it.
            if (exeTarget.EndsWith("(deleted)", StringComparison.Ordinal) ||
                !string.Equals(exeTarget, DaemonPath, StringComparison.Ordinal))
            {
                _logger.LogWarning(
                    "GPU proxy daemon PID {Pid} runs '{Exe}', not current '{Path}' — stale, not adopting",
                    pid, exeTarget, DaemonPath);
                return false;
            }

            // (b) Mode: /proc/<pid>/cmdline must carry the intended -i <mode>.
            //     cmdline is NUL-separated; read and split on '\0'.
            var cmdlinePath = $"/proc/{pid}/cmdline";
            if (!File.Exists(cmdlinePath))
            {
                _logger.LogWarning(
                    "GPU proxy daemon PID {Pid}: no cmdline — not adopting", pid);
                return false;
            }
            var raw = File.ReadAllText(cmdlinePath);
            var args = raw.Split('\0', StringSplitOptions.RemoveEmptyEntries);

            string? runningMode = null;
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "-i") { runningMode = args[i + 1].Trim().ToLowerInvariant(); break; }
            }

            var intendedMode = ResolveIsolationMode();
            if (runningMode is null)
            {
                _logger.LogWarning(
                    "GPU proxy daemon PID {Pid}: no -i flag in cmdline (pre-isolation build?) — not adopting", pid);
                return false;
            }
            if (!string.Equals(runningMode, intendedMode, StringComparison.Ordinal))
            {
                _logger.LogWarning(
                    "GPU proxy daemon PID {Pid} runs mode '{Running}', intended '{Intended}' — not adopting",
                    pid, runningMode, intendedMode);
                return false;
            }

            _logger.LogInformation(
                "GPU proxy daemon PID {Pid} verified (binary current, mode '{Mode}') — adopting",
                pid, runningMode);
            return true;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "GPU proxy daemon PID {Pid}: identity check failed — not adopting", pid);
            return false;
        }
    }

    /// <summary>
    /// Kill an unadoptable daemon by PID (SIGTERM, then SIGKILL via the executor).
    /// Used when a running daemon fails identity verification, so the caller can
    /// launch a known-good one. Best-effort.
    /// </summary>
    private async Task KillUnadoptableDaemonAsync(int pid, CancellationToken ct)
    {
        _logger.LogWarning("Killing unadoptable GPU proxy daemon PID {Pid}", pid);
        try
        {
            // kill the whole tree (a forked supervisor may have workers).
            await _executor.ExecuteAsync("pkill", $"-TERM -P {pid}", ct);
            await _executor.ExecuteAsync("kill", $"-TERM {pid}", ct);
            await Task.Delay(500, ct);
            await _executor.ExecuteAsync("pkill", $"-KILL -P {pid}", ct);
            await _executor.ExecuteAsync("kill", $"-KILL {pid}", ct);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to kill GPU proxy daemon PID {Pid}", pid);
        }
    }

    /// <summary>
    /// Parse the first PID from `pgrep` stdout (newline-separated).
    /// Returns -1 if none/unparseable.
    /// </summary>
    private static int FirstPid(string pgrepStdout)
    {
        var first = pgrepStdout.Trim().Split('\n', StringSplitOptions.RemoveEmptyEntries);
        return first.Length > 0 && int.TryParse(first[0].Trim(), out var pid) ? pid : -1;
    }

    /// <summary>
    /// Start the GPU proxy daemon if the node supports GPU proxy mode.
    /// Idempotent — does nothing if already running.
    /// </summary>
    public async Task<bool> EnsureStartedAsync(CancellationToken ct = default)
    {
        await _lock.WaitAsync(ct);
        try
        {
            if (_isRunning && _daemonProcess is { HasExited: false })
            {
                return true;
            }

            // Check if proxy mode is supported
            var inventory = await _resourceDiscovery.GetInventoryCachedAsync(ct);
            if (inventory?.SupportsGpuProxy != true)
            {
                _logger.LogDebug(
                    "GPU proxy mode not supported on this node (no GPU or IOMMU available)");
                return false;
            }

            // Ensure the 9p share directory is ready (auto-rebuilds missing shims)
            await EnsureShimShareDirectoryAsync();

            // Check daemon binary exists
            if (!File.Exists(DaemonPath))
            {
                _logger.LogWarning(
                    "GPU proxy daemon not found at {Path}. " +
                    "Build it with: cd src/gpu-proxy && make daemon",
                    DaemonPath);
                return false;
            }

            try
            {
                ProtectTokenFile();
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "{Path}, the file with the VMs' keys for the GPU, can't be protected", TokenFile);
                return false;
            }

            // A daemon may already be running (survived an agent restart, or was
            // launched by hand). Adopt it ONLY if it is the current binary in the
            // intended isolation mode — otherwise kill it and launch a correct one.
            // Name-match alone is not trust (SEC-1: stale/wrong-mode daemon must
            // not be silently adopted).
            var checkResult = await _executor.ExecuteAsync(
                "pgrep", "-f gpu-proxy-daemon", ct);
            if (checkResult.Success && !string.IsNullOrWhiteSpace(checkResult.StandardOutput))
            {
                var pid = FirstPid(checkResult.StandardOutput);
                if (pid > 0 && IsAdoptableDaemon(pid))
                {
                    _isRunning = true;
                    return true;
                }
                // Unverifiable / stale / wrong-mode → remove it, then launch ours.
                if (pid > 0)
                    await KillUnadoptableDaemonAsync(pid, ct);
                _isRunning = false;
                // fall through to launch a fresh, correct daemon
            }

            // Start the daemon
            _logger.LogInformation(
                "Starting GPU proxy daemon: {Path} -p {Port} (isolation resolved below)",
                DaemonPath, DaemonPort);

            // Always enable TCP listener — needed for WSL2 and as fallback
            var verboseFlag = VerboseLogging ? " -v" : "";

            // SEC-1: resolve isolation mode (shared with the adoption verifier so
            // they can never disagree about the intended mode).
            var isolationMode = ResolveIsolationMode();

            // SEC-1: the per-worker kernel watchdog only fires when a timeout is set.
            // Threaded mode keeps -t 0 (async pipelining, no co-tenant to protect);
            // auto/fork pass the timeout so a runaway kernel kills only its own worker.
            var timeoutSeconds = (isolationMode == "threaded") ? 0 : KernelTimeoutSeconds;

            var psi = new ProcessStartInfo
            {
                FileName = DaemonPath,
                Arguments = $"-p {DaemonPort} -t {timeoutSeconds} -T 192.168.122.1 -i {isolationMode}{verboseFlag}",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };

            // Also set env var so daemon picks up verbose mode even without -v flag
            if (VerboseLogging)
                psi.Environment["GPU_PROXY_VERBOSE"] = "1";

            // WSL2: The daemon binary has -rpath=/usr/local/cuda/lib baked in from the build,
            // which points to nvidia-cuda-toolkit stubs that can't see the real GPU.
            // The actual WSL2 CUDA driver lives at /usr/lib/wsl/lib/libcuda.so.1.
            // LD_LIBRARY_PATH is searched BEFORE rpath, so prepending it here ensures
            // the daemon loads the real driver and can see the GPU.
            const string wslCudaLibPath = "/usr/lib/wsl/lib";
            if (Directory.Exists(wslCudaLibPath))
            {
                var existingLdPath = Environment.GetEnvironmentVariable("LD_LIBRARY_PATH") ?? "";
                psi.Environment["LD_LIBRARY_PATH"] = string.IsNullOrEmpty(existingLdPath)
                    ? wslCudaLibPath
                    : $"{wslCudaLibPath}:{existingLdPath}";

                _logger.LogInformation(
                    "WSL2 CUDA driver detected at {Path} — prepending to LD_LIBRARY_PATH",
                    wslCudaLibPath);
            }

            _daemonProcess = Process.Start(psi);
            if (_daemonProcess == null)
            {
                _logger.LogError("Failed to start GPU proxy daemon");
                return false;
            }

            // Forward daemon output to our logger
            _daemonProcess.OutputDataReceived += (_, e) =>
            {
                if (e.Data != null) _logger.LogInformation("[gpu-proxy] {Line}", e.Data);
            };
            _daemonProcess.ErrorDataReceived += (_, e) =>
            {
                if (e.Data != null) _logger.LogWarning("[gpu-proxy] {Line}", e.Data);
            };
            _daemonProcess.BeginOutputReadLine();
            _daemonProcess.BeginErrorReadLine();

            // Give it a moment to start
            await Task.Delay(500, ct);

            if (_daemonProcess.HasExited)
            {
                _logger.LogError(
                    "GPU proxy daemon exited immediately with code {Code}",
                    _daemonProcess.ExitCode);
                _daemonProcess = null;
                return false;
            }

            _isRunning = true;
            _consecutiveCrashes = 0;
            _logger.LogInformation(
                "Starting GPU proxy daemon: {Path} {Args}",
                DaemonPath, psi.Arguments);

            return true;
        }
        finally
        {
            _lock.Release();
        }
    }

    /// <summary>
    /// Stop the GPU proxy daemon.
    /// </summary>
    public async Task StopAsync(CancellationToken ct = default)
    {
        await _lock.WaitAsync(ct);
        try
        {
            if (_daemonProcess == null || _daemonProcess.HasExited)
            {
                _isRunning = false;
                _daemonProcess = null;
                return;
            }

            _logger.LogInformation("Stopping GPU proxy daemon (PID: {Pid})", _daemonProcess.Id);

            // Send SIGTERM to the whole tree (supervisor + any worker the
            // supervisor hasn't reaped). entireProcessTree:false left the
            // supervisor able to outlive the agent and orphan to init on
            // `systemctl restart`; the daemon's own sig_handler then makes
            // exit deterministic, but kill the tree here too (defense in depth).
            try
            {
                _daemonProcess.Kill(entireProcessTree: true);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to send SIGTERM to GPU proxy daemon");
            }

            // Wait up to 5 seconds for graceful exit
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(5));

            try
            {
                await _daemonProcess.WaitForExitAsync(cts.Token);
                _logger.LogInformation("GPU proxy daemon stopped gracefully");
            }
            catch (OperationCanceledException)
            {
                // Force kill
                _logger.LogWarning("GPU proxy daemon did not exit gracefully, force killing");
                _daemonProcess.Kill(entireProcessTree: true);
            }

            _daemonProcess = null;
            _isRunning = false;
        }
        finally
        {
            _lock.Release();
        }
    }

    /// <summary>
    /// Check if the daemon is healthy (still running).
    /// Handles both locally-started daemons (tracked via _daemonProcess)
    /// and externally-started ones (detected via pgrep).
    /// </summary>
    public async Task<bool> HealthCheckAsync(CancellationToken ct = default)
    {
        if (!_isRunning) return false;

        // Case 1: We started the daemon ourselves — check the Process object
        if (_daemonProcess is { HasExited: false })
            return true;

        // Case 2: Daemon we started has exited
        if (_daemonProcess?.HasExited == true)
        {
            _logger.LogWarning(
                "GPU proxy daemon exited unexpectedly (code: {Code})",
                _daemonProcess.ExitCode);
            _daemonProcess = null;
            _isRunning = false;
            return false;
        }

        // Case 3: Daemon was started externally / survived a restart
        // (_daemonProcess is null, _isRunning is true). A running process named
        // gpu-proxy-daemon is NOT sufficient — verify it is the current binary in
        // the intended isolation mode before reporting healthy (SEC-1). An
        // unverifiable daemon is unhealthy, so EnsureHealthyAsync relaunches one.
        try
        {
            var result = await _executor.ExecuteAsync(
                "pgrep", "-f gpu-proxy-daemon", ct);
            if (result.Success && !string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var pid = FirstPid(result.StandardOutput);
                if (pid > 0 && IsAdoptableDaemon(pid))
                    return true;
                // present but stale/wrong-mode/unverifiable → not healthy
            }
        }
        catch
        {
            // pgrep failed — treat as unhealthy
        }

        _isRunning = false;
        return false;
    }

    /// <summary>
    /// Attempt to restart the daemon if it has crashed.
    /// Returns true if the daemon is now running (either it was already running,
    /// or it was successfully restarted).
    /// Uses exponential backoff: 2s, 4s, 8s, 16s between restart attempts.
    /// Gives up after MaxCrashRestarts consecutive failures.
    /// </summary>
    public async Task<bool> EnsureHealthyAsync(CancellationToken ct = default)
    {
        if (await HealthCheckAsync(ct))
            return true;

        if (_consecutiveCrashes >= MaxCrashRestarts)
        {
            _logger.LogError(
                "GPU proxy daemon has crashed {Count} times consecutively. " +
                "Not restarting — manual intervention required.",
                _consecutiveCrashes);
            return false;
        }

        _consecutiveCrashes++;
        var backoffMs = (int)Math.Pow(2, _consecutiveCrashes) * 1000;
        backoffMs = Math.Min(backoffMs, 16000);

        _logger.LogWarning(
            "GPU proxy daemon crashed (attempt {Attempt}/{Max}). " +
            "Restarting in {BackoffMs}ms...",
            _consecutiveCrashes, MaxCrashRestarts, backoffMs);

        await Task.Delay(backoffMs, ct);

        var started = await EnsureStartedAsync(ct);
        if (started)
        {
            _logger.LogInformation(
                "GPU proxy daemon restarted successfully after crash");
            _consecutiveCrashes = 0;
        }

        return started;
    }

    /// <summary>
    /// Terminates the GPU proxy session for a Proxied VM.
    ///
    /// Three steps — all best-effort, non-fatal:
    /// 1. Remove the VM's token from the registry so the daemon stops
    ///    accepting new connections from it after SIGHUP.
    /// 2. SIGHUP the daemon to reload the token file immediately.
    /// 3. Force-close any stale TCP connections to the daemon port via ss -K.
    ///    vsock connections close automatically on QEMU process exit.
    ///    TCP connections (WSL2) have no keepalive and can persist indefinitely
    ///    without this, holding memory_allocated in the daemon ConnectionCtx.
    ///
    /// removeToken: true for Delete only. A paused or stopped VM comes back with the
    /// token that was put into it at its first boot, and nothing would register it again.
    /// The VM's line is found by the VM's id: after a restart of the agent the spec may
    /// no longer know the token.
    /// </summary>
    public async Task CleanupGpuProxySessionAsync(
        VmSpec spec, bool removeToken, CancellationToken ct)
    {
        if (spec.GpuMode != GpuMode.Proxied) return;

        // ── Step 1: token registry ──────────────────────────────────────────
        if (removeToken)
        {
            try
            {
                
                if (File.Exists(TokenFile))
                {
                    var lines = await File.ReadAllLinesAsync(TokenFile, ct);
                    var filtered = lines.Where(l => !l.Contains(spec.Id)).ToArray();
                    await File.WriteAllLinesAsync(TokenFile, filtered, ct);

                    _logger.LogInformation(
                        "VM {VmId}: GPU proxy token removed from registry", spec.Id);
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex,
                    "VM {VmId}: Failed to remove GPU proxy token from registry", spec.Id);
            }

            // ── Step 2: reload daemon ───────────────────────────────────────
            try
            {
                await _executor.ExecuteAsync("pkill", "-HUP -f gpu-proxy-daemon", ct);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex,
                    "VM {VmId}: Failed to SIGHUP GPU proxy daemon", spec.Id);
            }
        }

        // ── Step 3: force-close stale TCP connections (WSL2 path) ──────────
        // vsock connections close automatically when QEMU exits.
        // TCP connections have no keepalive — ss -K forces immediate teardown.
        try
        {
            await _executor.ExecuteAsync(
                "bash", $"-c \"ss -K sport = :{DefaultPort} 2>/dev/null || true\"", ct);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex,
                "VM {VmId}: Failed to force-close GPU proxy TCP connections", spec.Id);
        }
    }
}
