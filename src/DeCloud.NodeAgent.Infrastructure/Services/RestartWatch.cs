using DeCloud.NodeAgent.Core.Interfaces;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Tells when a VM that was asked to reboot has done so. "virsh reboot" only passes the
/// request on: the guest may take a while, or ignore it, and libvirt says "running" all along.
/// </summary>
public static class RestartWatch
{
    /// <summary>What the answer to RestartVm carries once the VM has booted again.</summary>
    public const string Booted = "booted";

    /// <summary>The orchestrator gives up on a command after 5 minutes, so answer before that.</summary>
    public static readonly TimeSpan Limit = TimeSpan.FromMinutes(4);

    /// <param name="bootIdBefore">The VM's boot id from before the restart, or null when it couldn't be read.</param>
    /// <returns><see cref="Booted"/>, or null when there is nothing to compare with.</returns>
    /// <exception cref="InvalidOperationException">The VM hasn't booted again in time.</exception>
    public static async Task<string?> WaitAsync(
        IVmManager vms, string vmId, string? bootIdBefore, TimeSpan limit, TimeSpan interval, CancellationToken ct)
    {
        if (bootIdBefore == null) return null;

        for (var deadline = DateTime.UtcNow + limit; DateTime.UtcNow < deadline;)
        {
            await Task.Delay(interval, ct);
            if (await vms.GetBootIdAsync(vmId, ct) is { } bootId && bootId != bootIdBefore) return Booted;
        }
        throw new InvalidOperationException($"it didn't boot again within {limit.TotalMinutes:0.#} minutes");
    }
}
