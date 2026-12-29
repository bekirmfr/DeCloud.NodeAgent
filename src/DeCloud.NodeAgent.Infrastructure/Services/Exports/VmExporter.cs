using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading.Channels;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services.Exports;

/// <summary>
/// The images that owners of VMs asked for: made one after another, kept for
/// <see cref="Kept"/> in the VM's own folder, so that they go when the VM goes.
///   export.qcow2       the image
///   export.json        written last; without it there is no image
///   export.qcow2.part  one that is being made
/// </summary>
public sealed class VmExporter(
    IVmManager vms, IVmImageMaker maker, IOptions<LibvirtVmManagerOptions> options,
    ILogger<VmExporter> logger, TimeProvider? clock = null) : BackgroundService
{
    public static readonly TimeSpan Kept = TimeSpan.FromDays(3);

    private readonly Channel<string> _asked = Channel.CreateUnbounded<string>();
    private readonly ConcurrentDictionary<string, string?> _unfinished = new(); // null: being made; else why it failed

    /// <summary>Makes a new image, in place of an earlier one.</summary>
    public void Start(string vmId)
    {
        var vm = Find(vmId);
        if (vm.ComplianceHold)
            throw new VmExportException("This VM is administratively held.");
        if (vm.Spec.Role != VmRole.General || vm.Status is not (VmStatus.Running or VmStatus.Stopped))
            throw new VmExportException("The VM must be running or stopped to be exported. If it was just started, try again in a minute.");

        // One request is enough, however often the button is pressed.
        if (!_unfinished.TryAdd(vm.VmId, null) &&
            !(_unfinished.TryGetValue(vm.VmId, out var error) && error != null && _unfinished.TryUpdate(vm.VmId, null, error)))
            return;
        DeleteFiles(vm.VmId);
        _asked.Writer.TryWrite(vm.VmId);
    }

    public VmExport Get(string vmId)
    {
        var vm = Find(vmId);
        if (_unfinished.TryGetValue(vm.VmId, out var error))
            return new VmExport { State = error == null ? VmExportState.Preparing : VmExportState.Failed, Error = error };
        return Read(vm.VmId) is { } made && made.ExpiresAt > Now ? made : new VmExport();
    }

    /// <summary>The image, if there is one and it may be handed out.</summary>
    public (string Path, VmExport About)? Open(string vmId) =>
        !Find(vmId).ComplianceHold && Get(vmId) is { State: VmExportState.Ready } made ? (ImagePath(vmId), made) : null;

    public void Delete(string vmId)
    {
        var vm = Find(vmId);
        if (_unfinished.TryGetValue(vm.VmId, out var error) && error == null)
            throw new VmExportException("The image is still being made.");
        _unfinished.TryRemove(vm.VmId, out _);
        DeleteFiles(vm.VmId);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        while (!stoppingToken.IsCancellationRequested)
        {
            using var wake = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
            wake.CancelAfter(TimeSpan.FromHours(1));
            try
            {
                DeleteLeftovers();
                await MakeAsync(await _asked.Reader.ReadAsync(wake.Token), stoppingToken);
            }
            catch (OperationCanceledException) { } // time to look for expired ones, or to stop
            catch (Exception ex) when (!stoppingToken.IsCancellationRequested)
            {
                logger.LogError(ex, "Cleaning up images of VMs failed");
                await Task.Delay(TimeSpan.FromMinutes(1), stoppingToken).ContinueWith(_ => { }, CancellationToken.None);
            }
        }
    }

    internal async Task MakeAsync(string vmId, CancellationToken ct)
    {
        var part = ImagePath(vmId) + ".part";
        try
        {
            logger.LogInformation("VM {VmId}: making an image for its owner", vmId);
            var mac = await maker.MakeAsync(Find(vmId), part, ct);

            string sha256;
            await using (var image = File.OpenRead(part))
                sha256 = Convert.ToHexString(await SHA256.HashDataAsync(image, ct)).ToLowerInvariant();
            var made = new VmExport
            {
                State = VmExportState.Ready, SizeBytes = new FileInfo(part).Length, Sha256 = sha256,
                CreatedAt = Now, ExpiresAt = Now + Kept, MacAddress = mac,
            };
            File.Move(part, ImagePath(vmId), overwrite: true);
            await File.WriteAllTextAsync(AboutPath(vmId) + ".part", JsonSerializer.Serialize(made, JsonOptions.Wire), ct);
            File.Move(AboutPath(vmId) + ".part", AboutPath(vmId), overwrite: true);
            _unfinished.TryRemove(vmId, out _);
            logger.LogInformation("VM {VmId}: image ready, {Bytes} bytes", vmId, made.SizeBytes);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            _unfinished[vmId] = ex is VmExportException ? ex.Message : "The image could not be made. Please try again.";
            logger.LogWarning(ex, "VM {VmId}: no image made", vmId);
        }
    }

    /// <summary>Images that have expired, and what a failure or an agent that was stopped left. Not while one is made.</summary>
    internal void DeleteLeftovers()
    {
        foreach (var part in Files("export.qcow2.part")) File.Delete(part);
        foreach (var image in Files("export.qcow2"))
        {
            var vmId = Path.GetFileName(Path.GetDirectoryName(image))!;
            if (Read(vmId) is { } made && made.ExpiresAt > Now) continue;
            DeleteFiles(vmId);
            logger.LogInformation("VM {VmId}: its image is no longer kept", vmId);
        }
        // A failure is old news once the VM is gone.
        foreach (var (vmId, error) in _unfinished)
            if (error != null && vms.GetAllVms().All(vm => vm.VmId != vmId)) _unfinished.TryRemove(vmId, out _);
    }

    private VmInstance Find(string vmId) =>
        vms.GetAllVms().FirstOrDefault(vm => vm.VmId == vmId) ?? throw new KeyNotFoundException($"No VM {vmId} on this node");

    private VmExport? Read(string vmId)
    {
        try
        {
            return File.Exists(ImagePath(vmId))
                ? JsonSerializer.Deserialize<VmExport>(File.ReadAllText(AboutPath(vmId)), JsonOptions.Wire)
                : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException)
        {
            return null;
        }
    }

    /// <summary>A download that is going on keeps its file until it ends.</summary>
    private void DeleteFiles(string vmId)
    {
        if (!Directory.Exists(Path.GetDirectoryName(AboutPath(vmId)))) return;
        File.Delete(AboutPath(vmId));
        File.Delete(ImagePath(vmId));
    }

    private IEnumerable<string> Files(string name) => Directory.Exists(options.Value.VmStoragePath)
        ? Directory.GetDirectories(options.Value.VmStoragePath).Select(folder => Path.Combine(folder, name)).Where(File.Exists)
        : [];

    private DateTime Now => (clock ?? TimeProvider.System).GetUtcNow().UtcDateTime;
    private string ImagePath(string vmId) => Path.Combine(options.Value.VmStoragePath, vmId, "export.qcow2");
    private string AboutPath(string vmId) => Path.Combine(options.Value.VmStoragePath, vmId, "export.json");
}
