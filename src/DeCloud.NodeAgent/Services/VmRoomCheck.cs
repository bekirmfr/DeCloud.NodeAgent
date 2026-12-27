using System.Globalization;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Does a new VM fit on this host right now? The orchestrator makes sure that the
/// promises to VMs add up; only the node sees what else runs on the machine.
/// </summary>
public static class VmRoomCheck
{
    /// <summary>
    /// Marks the refusal for the orchestrator: the VM was never created here, so
    /// there is nothing to start later.
    /// </summary>
    public const string ErrorCode = "NO_ROOM";

    /// <summary>Null if the VM fits, else the reason for the customer.</summary>
    /// <param name="freeMemory">Free memory on the host, 0 if it couldn't be read.</param>
    /// <param name="memoryMargin">What must stay free beside the VM.</param>
    public static string? Refuse(long freeMemory, long freeDisk, long vmMemory, long vmDisk, long memoryMargin)
    {
        if (freeMemory < vmMemory + memoryMargin)
            return $"Not enough free memory on this node: {Gb(freeMemory)} GB free, {Gb(vmMemory + memoryMargin)} GB needed";
        if (freeDisk < vmDisk)
            return $"Not enough free disk space on this node: {Gb(freeDisk)} GB free, {Gb(vmDisk)} GB needed";
        return null;
    }

    private static string Gb(long bytes) =>
        (bytes / (1024.0 * 1024 * 1024)).ToString("0.0", CultureInfo.InvariantCulture);
}
