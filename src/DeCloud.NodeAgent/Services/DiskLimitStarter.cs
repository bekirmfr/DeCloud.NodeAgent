using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Services;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Once after every start: a disk that was never measured is measured, and all VMs get their limit,
/// also those from before there was one. Later limits come with an evaluation, a new VM or a new size.
/// </summary>
public sealed class DiskLimitStarter(
    VmDiskLimits limits, IVmManager vms, INodeStateService nodeState, ILogger<DiskLimitStarter> logger) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken ct)
    {
        while (!nodeState.IsFullyInitialized || !vms.IsVmListComplete)
            await Task.Delay(TimeSpan.FromSeconds(5), ct);

        try
        {
            if (limits.Speed == null) await limits.MeasureAsync(ct);
            await limits.ApplyAsync(vms.GetAllVms(), ct);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            logger.LogError(ex, "The VMs got no disk limits");
        }
    }
}
