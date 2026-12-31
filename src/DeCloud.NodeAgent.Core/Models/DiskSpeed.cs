namespace DeCloud.NodeAgent.Core.Models;

/// <summary>What the disk with the VMs can do, measured by this node.</summary>
/// <param name="OperationsPerSecond">Small saves (4 KB) in random places, many at a time.</param>
/// <param name="WasBusy">Programs were already waiting for the disk before the test, so the result may be too low.</param>
public sealed record DiskSpeed(long BytesPerSecond, long OperationsPerSecond, bool WasBusy, DateTime MeasuredAt);

/// <summary>How fast one VM may use the disk, reading and writing together.</summary>
public sealed record DiskLimit(long BytesPerSecond, long OperationsPerSecond)
{
    /// <summary>Enough for a VM to start and be used, also on a slow disk.</summary>
    public static readonly DiskLimit Least = new(20 * 1024 * 1024, 500);

    /// <summary>
    /// The rule of a Burstable VM's CPU quota: 4 times the VM's part of the node, at most half the node.
    /// </summary>
    public static DiskLimit For(int points, double nodePoints, DiskSpeed speed)
    {
        var part = nodePoints > 0 ? Math.Min(4.0 * points / nodePoints, 0.5) : 0;
        return new DiskLimit(
            Math.Max((long)(speed.BytesPerSecond * part), Least.BytesPerSecond),
            Math.Max((long)(speed.OperationsPerSecond * part), Least.OperationsPerSecond));
    }
}
