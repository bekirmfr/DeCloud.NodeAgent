using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Core.Interfaces.SystemVm;

/// <summary>
/// Central service for system VM operations. Owns VM lookup by role, version
/// tracking, template revision reporting, and dashboard proxy resolution.
///
/// Consolidates logic previously scattered across SystemVmController,
/// OrchestratorClient, SystemVmReconciler, and PortForwardingManager.
/// Each consumer was duplicating role mapping, VM lookup, or version caching.
/// </summary>
public interface ISystemVmService
{
    /// <summary>Dashboard proxy port inside all system VMs.</summary>
    const int DashboardPort = 8080;

    /// <summary>Canonical role names in dependency order.</summary>
    static readonly IReadOnlyList<string> Roles = ObligationRole.All;

    // ── VM lookup ────────────────────────────────────────────────────────

    /// <summary>
    /// Find the running system VM for a role. Returns null if no VM of that
    /// role is running or has no IP address assigned.
    /// </summary>
    VmInstance? GetRunningVm(string role);

    /// <summary>
    /// Whether <paramref name="callerIp"/> is the address of the role's running (or
    /// booting) VM on this node. Customers' VMs are on the same bridge, so what is
    /// meant for a system VM must not go to anyone else. False when it can't be told:
    /// no such VM, or its address is not known yet.
    /// </summary>
    Task<bool> IsSystemVmAsync(string role, string callerIp, CancellationToken ct = default);

    /// <summary>
    /// Build the dashboard base URL for a role's running VM.
    /// Returns null if the VM is not running.
    /// Example: "http://192.168.122.168:8080"
    /// </summary>
    string? GetDashboardBaseUrl(string role);

    // ── Binary version tracking ──────────────────────────────────────────

    /// <summary>
    /// Get the cached binary version for a role. Returns null if the VM
    /// hasn't been queried yet or doesn't expose /version.
    /// </summary>
    string? GetCachedBinaryVersion(string role);

    /// <summary>
    /// Query /version on all running system VMs. Uses cache — only queries
    /// VMs whose cached version is missing or whose VM ID has changed
    /// (indicating a redeploy). Returns { role → version } for responding VMs.
    /// </summary>
    Task<Dictionary<string, string?>> GetAllBinaryVersionsAsync(CancellationToken ct = default);

    /// <summary>
    /// Clear the cached binary version for a role. Call when a system VM
    /// is deleted so the next query fetches the fresh version from the
    /// replacement VM.
    /// </summary>
    void InvalidateVersionCache(string role);

    // ── Template revisions ───────────────────────────────────────────────

    /// <summary>
    /// Get stored template revisions for all roles from obligation-state SQLite.
    /// Returns { role → revision }. Used in heartbeat payload.
    /// </summary>
    Task<Dictionary<string, int>> GetTemplateRevisionsAsync(CancellationToken ct = default);

    /// <summary>VM label with the template revision that the VM was created from.</summary>
    const string RevisionLabel = "system-vm-revision";

    /// <summary>
    /// The template revision that this VM was created from, or null if unknown.
    /// </summary>
    int? GetTemplateRevision(string vmId);

    /// <summary>
    /// Whether a newer version than the one that the role's VM runs with has been received.
    /// </summary>
    Task<bool> IsUpdateWaitingAsync(string role, CancellationToken ct = default);

    /// <summary>All roles for which <see cref="IsUpdateWaitingAsync"/> is true. Used in heartbeat payload.</summary>
    Task<List<string>> GetUpdatesWaitingAsync(CancellationToken ct = default);

    /// <summary>
    /// Capture the VM's last log lines (at most 8 KB) before it is deleted: the
    /// systemd journal from inside the VM, or else the end of its console log on
    /// the host. The console log also works when the guest agent is dead and for
    /// VMs without systemd. Best-effort — returns null if neither is available.
    /// </summary>
    Task<string?> CaptureCrashLogAsync(string vmId, CancellationToken ct = default);
}
