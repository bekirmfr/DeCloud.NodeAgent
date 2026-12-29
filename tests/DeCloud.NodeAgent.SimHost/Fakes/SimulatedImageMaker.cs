using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services.Exports;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>Simulated VMs have no disk. The rest of an export, from the button to the download, is real.</summary>
public sealed class SimulatedImageMaker : IVmImageMaker
{
    public const int Size = 3_000_000;

    public async Task<string?> MakeAsync(VmInstance vm, string path, CancellationToken ct)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await Task.Delay(TimeSpan.FromSeconds(1), ct); // long enough to be seen
        var image = new byte[Size];
        Random.Shared.NextBytes(image);
        await File.WriteAllBytesAsync(path, image, ct);
        return "52:54:00:12:34:56";
    }
}
