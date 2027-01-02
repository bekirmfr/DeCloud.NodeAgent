using System.Diagnostics;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Downloads for some seconds, so that a node without VMs learns how fast its line is, too. The file is
/// a VM image that comes from the nearest of many servers all over the world, and is thrown away.
/// </summary>
public sealed class DownloadProbe(HttpClient http, LineSpeed line, ILogger<DownloadProbe> logger)
{
    private static readonly Uri File = new("https://dl-cdn.alpinelinux.org/alpine/v3.19/releases/cloud/nocloud_alpine-3.19.1-x86_64-bios-cloudinit-r0.qcow2");
    private const int Connections = 4;
    private const long Enough = 250_000_000;

    internal TimeSpan Time { get; init; } = TimeSpan.FromSeconds(10);

    public async Task RunAsync(CancellationToken ct)
    {
        using var end = CancellationTokenSource.CreateLinkedTokenSource(ct);
        end.CancelAfter(Time);
        var clock = Stopwatch.StartNew();
        long arrived = 0;
        await Task.WhenAll(Enumerable.Range(0, Connections).Select(_ => DownloadAsync()));
        ct.ThrowIfCancellationRequested();

        var speed = (long)(arrived * 8 / clock.Elapsed.TotalSeconds);
        logger.LogInformation("Downloaded {MB} MB from a public server at {Mbps:F1} Mbps", arrived / 1_000_000, speed / 1e6);
        if (speed > 0) line.Downloaded(speed);

        async Task DownloadAsync()
        {
            try
            {
                using var answer = await http.GetAsync(File, HttpCompletionOption.ResponseHeadersRead, end.Token);
                answer.EnsureSuccessStatusCode();
                await using var body = await answer.Content.ReadAsStreamAsync(end.Token);
                var piece = new byte[64 * 1024];
                for (int read; (read = await body.ReadAsync(piece, end.Token)) > 0;)
                    if (Interlocked.Add(ref arrived, read) >= Enough) await end.CancelAsync();
            }
            catch (Exception ex) when (ex is HttpRequestException or IOException or OperationCanceledException)
            {
                // The time is over, or that server doesn't answer. Then the VMs' traffic has to show it.
            }
        }
    }
}
