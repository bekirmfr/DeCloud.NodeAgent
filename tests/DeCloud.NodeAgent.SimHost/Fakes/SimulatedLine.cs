using System.Net;
using DeCloud.NodeAgent.Services;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Makes the orchestrator's network speed test see a line of <see cref="SimOptions.BandwidthMbps"/>:
/// each part of a round takes as long as it would there. Containers on one machine have
/// thousands of Mbps between them, which would make every simulated node a relay.
/// </summary>
public sealed class SimulatedLine(IOptions<SimOptions> sim) : DelegatingHandler
{
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        if (request.RequestUri!.AbsolutePath.Contains("/upload/"))
            request.Content = new SlowContent(request.Content!, this);

        var response = await base.SendAsync(request, ct);
        if (request.RequestUri.AbsolutePath.Contains("/download/"))
            await PassAsync(response.Content.Headers.ContentLength ?? 0, ct);
        return response;
    }

    private Task PassAsync(long bytes, CancellationToken ct = default) =>
        Task.Delay(TimeSpan.FromSeconds(bytes * Connections * 8 / (sim.Value.BandwidthMbps * 1e6)), ct);

    // The parts of a round share the line.
    private const int Connections = 4;

    private sealed class SlowContent(HttpContent data, SimulatedLine line) : HttpContent
    {
        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context)
        {
            await stream.FlushAsync(); // the request itself arrives at once
            await line.PassAsync(data.Headers.ContentLength ?? 0);
            await data.CopyToAsync(stream);
        }

        protected override bool TryComputeLength(out long length) =>
            (length = data.Headers.ContentLength ?? 0) > 0;
    }
}
