using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services.Exports;

/// <summary>Refused or failed for a reason that the VM's owner is told.</summary>
public sealed class VmExportException(string message) : Exception(message);

public interface IVmImageMaker
{
    /// <summary>
    /// Writes the VM's disk as it is at one moment to <paramref name="path"/>, as a file that
    /// needs nothing else. Returns the address of the VM's network card, if known.
    /// </summary>
    Task<string?> MakeAsync(VmInstance vm, string path, CancellationToken ct);
}

/// <summary>
/// Makes the image with qemu-img, in a copy round of its own: the disk is held still the same
/// way, and the VM keeps running.
/// </summary>
public sealed class VmImageMaker(
    LibvirtVmManager vms, VmDiskFreezer freezer, IResourceDiscoveryService resources,
    IOptions<LibvirtVmManagerOptions> options) : IVmImageMaker
{
    public async Task<string?> MakeAsync(VmInstance vm, string path, CancellationToken ct)
    {
        var diskPath = DiskPath(vm.VmId);
        if (!File.Exists(diskPath))
            throw new VmExportException("This VM has no disk that can be exported.");

        var mac = await vms.GetMacAddressAsync(vm.VmId, ct);
        var stopped = vm.Status == VmStatus.Stopped;
        using var round = await vms.NextCopyRoundAsync(vm.VmId, stopped, ct)
            ?? throw new VmExportException("The VM must be running or stopped to be exported. If it was just started, try again in a minute.");
        try
        {
            if (stopped)
            {
                await ConvertAsync(diskPath, path, round.Token);
                return mac;
            }
            await freezer.MergeLeftoverAsync(vm.VmId, diskPath);
            if (!await freezer.WhileFrozenAsync(vm.VmId, diskPath, () => ConvertAsync(diskPath, path, round.Token), round.Token))
                throw new VmExportException("The VM's disk can't be read right now. Please try again in a few minutes.");
            return mac;
        }
        catch (Exception) when (round.Token.IsCancellationRequested && !ct.IsCancellationRequested)
        {
            throw new VmExportException("The VM was started or stopped while its image was made. Please try again.");
        }
    }

    private async Task ConvertAsync(string diskPath, string path, CancellationToken ct)
    {
        // The disk's format and not its content decides how it is read: a tenant can write
        // anything on it. In QEMU options a comma ends the value, unless doubled.
        var source = $"driver=qcow2,force-share=on,file.driver=file,file.filename={diskPath.Replace(",", ",,")}";

        using (var plan = JsonDocument.Parse(await RunAsync(
            "qemu-img", ["measure", "--output=json", "-O", "qcow2", "--image-opts", source], ct)))
        {
            var needed = plan.RootElement.GetProperty("required").GetInt64(); // compressed it only gets smaller
            CheckRoom(needed, resources.GetFreeDiskBytes(options.Value.VmStoragePath) - StillPromised());
        }

        // Only for the agent: it holds everything on the VM's disk.
        File.Delete(path);
        new FileStream(path, new FileStreamOptions
        {
            Mode = FileMode.CreateNew, Access = FileAccess.Write,
            UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite,
        }).Dispose();

        // After everything else on this host that wants the processor or the disk.
        await RunAsync("nice",
            ["-n", "19", "ionice", "-c", "2", "-n", "7",
             "qemu-img", "convert", "-c", "-O", "qcow2", "--image-opts", source, path], ct);
    }

    /// <summary>How much the disks of this node's VMs may still grow.</summary>
    private long StillPromised() => vms.GetAllVms().Sum(vm =>
        new FileInfo(DiskPath(vm.VmId)) is { Exists: true } disk ? Math.Max(0, vm.Spec.DiskBytes - disk.Length) : 0);

    internal static void CheckRoom(long needed, long free)
    {
        if (free < needed)
            throw new VmExportException(string.Create(CultureInfo.InvariantCulture,
                $"There is not enough free disk space on this VM's node: the image can take {needed / 1e9:0.0} GB."));
    }

    private string DiskPath(string vmId) => Path.Combine(options.Value.VmStoragePath, vmId, "disk.qcow2");

    /// <summary>
    /// Ended together with the round. ICommandExecutor would leave the program running, and it
    /// must not read a disk that the VM writes to again.
    /// </summary>
    private static async Task<string> RunAsync(string program, string[] arguments, CancellationToken ct)
    {
        using var process = Process.Start(new ProcessStartInfo(program, arguments)
        {
            RedirectStandardOutput = true, RedirectStandardError = true,
        })!;
        var output = process.StandardOutput.ReadToEndAsync(CancellationToken.None);
        var errors = process.StandardError.ReadToEndAsync(CancellationToken.None);
        try
        {
            await process.WaitForExitAsync(ct);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            await process.WaitForExitAsync(CancellationToken.None);
            throw;
        }
        return process.ExitCode == 0
            ? await output
            : throw new InvalidOperationException($"{program} ended with {process.ExitCode}: {(await errors).Trim()}");
    }
}
