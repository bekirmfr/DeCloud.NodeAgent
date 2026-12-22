using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging;
using System.Reflection;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Thread-safe implementation of node state tracking.
/// Register as Singleton - single instance shared across all services.
/// </summary>
public class NodeStateService : INodeStateService
{
    private readonly ILogger<NodeStateService> _logger;
    private readonly object _lock = new();

    // ================================================================
    // STATE FIELDS
    // ================================================================

    private NodeStatus _status = NodeStatus.Initializing;
    private AuthenticationState _authState = AuthenticationState.NotAuthenticated;
    private bool _isDiscoveryComplete = false;  // Explicit tracking
    private bool _isSchedulingReady = false;
    private string? _agentKey;
    private bool _isOrchestratorReachable;  // Explicit tracking
    private bool _isInternetReachable;  // (not exposed yet)
    private DateTime? _lastHeartbeat;
    private DateTime? _lastSync;
    private int _consecutiveFailures;

    // ================================================================
    // ORCHESTRATOR STATE DATA
    // ================================================================

    private NodePerformanceEvaluation? _performanceEvaluation;
    private AgentSchedulingConfig? _schedulingConfig;

    // ================================================================
    // ASYNC WAITERS
    // ================================================================

    private TaskCompletionSource _registrationComplete = new();
    private TaskCompletionSource _discoveryComplete = new();
    private TaskCompletionSource _internetComplete = new();
    private TaskCompletionSource _orchestratorComplete = new();
    private TaskCompletionSource _initializationComplete = new();

    // ================================================================
    // CONSTANTS
    // ================================================================

    private static readonly TimeSpan OrchestratorTimeout = TimeSpan.FromMinutes(2);

    // ================================================================
    // CONSTRUCTOR
    // ================================================================

    public NodeStateService(ILogger<NodeStateService> logger)
    {
        _logger = logger;
        StartedAt = DateTime.UtcNow;

        _logger.LogInformation("NodeStateService started at {StartedAt}", StartedAt);
    }

    // ================================================================
    // PROPERTIES - Operational Status
    // ================================================================

    public string AgentVersion { get; } =
        typeof(NodeStateService).Assembly
            .GetCustomAttribute<System.Reflection.AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion
        ?? typeof(NodeStateService).Assembly.GetName().Version?.ToString()
        ?? "unknown";

    public NodeStatus Status
    {
        get { lock (_lock) return _status; }
    }

    public bool IsHealthy
    {
        get
        {
            lock (_lock)
            {
                return IsInternetReachable &&
                       IsOrchestratorReachable &&
                       IsAuthenticated &&
                       IsOnline;
            }
        }
    }

    public bool IsOnline
    {
        get { lock (_lock) return _status == NodeStatus.Online; }
    }

    // ================================================================
    // PROPERTIES - Authentication State
    // ================================================================

    public AuthenticationState AuthState
    {
        get { lock (_lock) return _authState; }
    }

    public bool IsAuthenticated
    {
        get { lock (_lock) return _authState == AuthenticationState.Registered; }
    }

    // ================================================================
    // PROPERTIES - Discovery State (FIXED)
    // ================================================================

    /// <summary>
    /// Whether hardware discovery has completed.
    /// Set by ResourceDiscoveryService after initial scan.
    /// </summary>
    public bool IsDiscoveryComplete
    {
        get { lock (_lock) return _isDiscoveryComplete; }
    }

    public bool IsSchedulingReady
    {
        get { lock (_lock) return _isSchedulingReady; }
    }
    public void SetSchedulingReady(bool schedulingReady)
    {
        lock (_lock) { _isSchedulingReady = schedulingReady; }
    }

    public string? AgentKey
    {
        get { lock (_lock) return _agentKey; }
    }
    public void SetAgentKey(string? agentKey)
    {
        lock (_lock) { _agentKey = agentKey; }
    }

    // ================================================================
    // PROPERTIES - Connection State
    // ================================================================

    public bool IsOrchestratorReachable
    {
        get { lock (_lock) return _isOrchestratorReachable; }
    }

    public bool IsInternetReachable
    {
        get { lock (_lock) return _isInternetReachable; }
    }

    // ================================================================
    // PROPERTIES - Orchestrator State Data
    // ================================================================

    public NodePerformanceEvaluation? PerformanceEvaluation
    {
        get { lock (_lock) return _performanceEvaluation; }
    }

    public AgentSchedulingConfig? SchedulingConfig
    {
        get { lock (_lock) return _schedulingConfig; }
    }

    /// <summary>
    /// True when node has received both SchedulingConfig and PerformanceEvaluation
    /// Both are required for VM creation to work correctly
    /// </summary>
    public bool IsFullyInitialized
    {
        get
        {
            lock (_lock)
            {
                return _schedulingConfig?.Version > 0 && _performanceEvaluation != null;
            }
        }
    }

    // ================================================================
    // PROPERTIES - Timestamps
    // ================================================================

    public DateTime StartedAt { get; }

    public DateTime? LastHeartbeat
    {
        get { lock (_lock) return _lastHeartbeat; }
    }

    public DateTime? LastSync
    {
        get { lock (_lock) return _lastSync; }
    }

    // ================================================================
    // PROPERTIES - Failure Tracking
    // ================================================================

    public int ConsecutiveFailures
    {
        get { lock (_lock) return _consecutiveFailures; }
    }



    // ================================================================
    // METHODS - State Updates
    // ================================================================

    public void SetStatus(NodeStatus status)
    {
        lock (_lock)
        {
            if (_status != status)
            {
                var oldStatus = _status;
                _status = status;

                _logger.LogInformation(
                    "Node status changed: {OldStatus} → {NewStatus}",
                    oldStatus, status);
            }
        }
    }

    public void SetAuthState(AuthenticationState state)
    {
        lock (_lock)
        {
            if (_authState != state)
            {
                var oldState = _authState;
                _authState = state;

                // Reset TCS if moving back to unauthenticated state
                if (state == AuthenticationState.NotAuthenticated)
                {
                    _registrationComplete = new TaskCompletionSource();
                    _discoveryComplete = new TaskCompletionSource();
                }

                if (state == AuthenticationState.Registered)
                {
                    _registrationComplete.TrySetResult();
                }
            }
        }
    }

    /// <summary>
    /// Signal that hardware discovery has completed.
    /// Called by ResourceDiscoveryService after initial scan.
    /// </summary>
    public void SetDiscoveryComplete()
    {
        lock (_lock)
        {
            if (!_isDiscoveryComplete)
            {
                _isDiscoveryComplete = true;
                _discoveryComplete.TrySetResult();

                _logger.LogInformation("✓ Hardware discovery marked complete");
            }
        }
    }

    public void SetInternetReachable(bool reachable)
    {
        lock (_lock)
        {
            if (_isInternetReachable != reachable)
            {
                _isInternetReachable = reachable;
                if (reachable)
                {
                    _internetComplete.TrySetResult();
                }
                _logger.LogInformation(
                    "Internet reachability changed: {Status}",
                    reachable ? "Reachable" : "Unreachable");
            }
        }
    }

    public void SetOrchestratorReachable(bool reachable)
    {
        lock (_lock)
        {
            if (_isOrchestratorReachable != reachable)
            {
                _isOrchestratorReachable = reachable;
                if (reachable)
                {
                    _orchestratorComplete.TrySetResult();
                }
                _logger.LogInformation(
                    "Orchestrator reachability changed: {Status}",
                    reachable ? "Reachable" : "Unreachable");
            }
        }
    }

    public void RecordHeartbeat(bool success)
    {
        lock (_lock)
        {
            if (success)
            {
                _lastHeartbeat = DateTime.UtcNow;
                _consecutiveFailures = 0;

                // Auto-transition to Online if healthy
                if (_status == NodeStatus.Initializing ||
                    _status == NodeStatus.Degraded)
                {
                    SetStatusInternal(NodeStatus.Online);
                }

                SetInternetReachable(success);
                SetOrchestratorReachable(success);
            }
            else
            {
                _consecutiveFailures++;

                _logger.LogWarning(
                    "Heartbeat failed (consecutive failures: {Count})",
                    _consecutiveFailures);

                // Auto-transition to Degraded after multiple failures
                if (_consecutiveFailures >= 3 && _status == NodeStatus.Online)
                {
                    SetStatusInternal(NodeStatus.Degraded);
                }
            }
        }
    }

    public void RecordSync(bool success)
    {
        lock (_lock)
        {
            if (success)
            {
                _lastSync = DateTime.UtcNow;
                _consecutiveFailures = 0;
            }
            else
            {
                _consecutiveFailures++;

                _logger.LogWarning(
                    "Sync failed (consecutive failures: {Count})",
                    _consecutiveFailures);
            }
        }
    }

    /// <summary>
    /// Update performance evaluation from orchestrator
    /// </summary>
    public void UpdatePerformanceEvaluation(NodePerformanceEvaluation evaluation)
    {
        lock (_lock)
        {
            _performanceEvaluation = evaluation;
            
            _logger.LogInformation(
                "✓ Performance evaluation updated: {Score} score, {Points} total points",
                evaluation.BenchmarkScore, evaluation.TotalComputePoints);

            // Check if now fully initialized
            CheckInitializationComplete();
        }
    }

    /// <summary>
    /// Update scheduling configuration from orchestrator
    /// </summary>
    public void UpdateSchedulingConfig(AgentSchedulingConfig config)
    {
        lock (_lock)
        {
            if (config == null)
            {
                _logger.LogWarning("Attempted to update config with null, ignoring");
                return;
            }

            // Validate config
            if (config.BaselineBenchmark <= 0)
            {
                _logger.LogError(
                    "Invalid config: BaselineBenchmark={Baseline} must be positive",
                    config.BaselineBenchmark);
                return;
            }

            if (config.BaselineOvercommitRatio <= 0)
            {
                _logger.LogError(
                    "Invalid config: BaselineOvercommitRatio={Overcommit} must be positive",
                    config.BaselineOvercommitRatio);
                return;
            }

            // Only update if version is newer or first time
            if (_schedulingConfig == null || config.Version > _schedulingConfig.Version)
            {
                var oldVersion = _schedulingConfig?.Version ?? 0;
                var wasInitialized = IsFullyInitialized;
                
                _schedulingConfig = config;

                _logger.LogInformation(
                    "🔄 Scheduling config updated: v{OldVersion} → v{NewVersion}",
                    oldVersion, config.Version);

                // Check if now fully initialized
                CheckInitializationComplete();

                if (!wasInitialized && IsFullyInitialized)
                {
                    _logger.LogInformation(
                        "✅ Node fully initialized: Received both SchedulingConfig v{Version} " +
                        "and PerformanceEvaluation. Ready to accept VM commands.",
                        config.Version);
                }
            }
            else if (config.Version < _schedulingConfig.Version)
            {
                _logger.LogWarning(
                    "Received older config v{NewVersion} (current: v{CurrentVersion}), ignoring",
                    config.Version, _schedulingConfig.Version);
            }
        }
    }

    // ================================================================
    // ASYNC WAITERS
    // ================================================================

    public async Task WaitForAuthenticationAsync(CancellationToken ct = default)
    {
        if (IsAuthenticated)
            return;

        await _registrationComplete.Task.WaitAsync(ct);
    }

    public async Task WaitForDiscoveryAsync(CancellationToken ct = default)
    {
        if (IsDiscoveryComplete)
            return;

        await _discoveryComplete.Task.WaitAsync(ct);
    }

    public async Task WaitForInternetAsync(CancellationToken ct = default)
    {
        if (IsInternetReachable)
            return;

        await  _internetComplete.Task.WaitAsync(ct);
    }

    public async Task WaitForOrchestratorAsync(CancellationToken ct = default)
    {
        if (IsOrchestratorReachable)
            return;
        await _orchestratorComplete.Task.WaitAsync(ct);
    }

    public async Task WaitForInitializationAsync(CancellationToken ct = default)
    {
        if (IsFullyInitialized)
            return;

        await _initializationComplete.Task.WaitAsync(ct);
    }

    // ================================================================
    // SNAPSHOT
    // ================================================================

    public NodeStateSnapshot GetSnapshot()
    {
        lock (_lock)
        {
            return new NodeStateSnapshot
            {
                Status = _status,
                AuthState = _authState,
                IsHealthy = IsHealthy,
                IsAuthenticated = IsAuthenticated,
                IsDiscoveryComplete = _isDiscoveryComplete,
                IsOrchestratorReachable = IsOrchestratorReachable,
                StartedAt = StartedAt,
                LastHeartbeat = _lastHeartbeat,
                LastSync = _lastSync,
                ConsecutiveFailures = _consecutiveFailures,
                Uptime = DateTime.UtcNow - StartedAt,
                CapturedAt = DateTime.UtcNow
            };
        }
    }

    // ================================================================
    // PRIVATE HELPERS
    // ================================================================

    private void SetStatusInternal(NodeStatus status)
    {
        if (_status != status)
        {
            var oldStatus = _status;
            _status = status;

            _logger.LogInformation(
                "Node status changed: {OldStatus} → {NewStatus}",
                oldStatus, status);
        }
    }

    private void CheckInitializationComplete()
    {
        if (IsFullyInitialized && !_initializationComplete.Task.IsCompleted)
        {
            _initializationComplete.TrySetResult();
        }
    }
}