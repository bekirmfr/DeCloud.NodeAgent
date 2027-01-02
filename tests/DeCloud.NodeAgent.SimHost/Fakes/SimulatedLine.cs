using System.Net;
using DeCloud.NodeAgent.Services;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Makes the orchestrator's network speed test see a line of <see cref="SimOptions.BandwidthMbps"/>,
/// which all connections share. Containers on one machine have thousands of Mbps between them, which
/// would make every simulated node a relay.
/// </summary>
public sealed class SimulatedLine(IOptions<SimOptions> sim) : DelegatingHandler
{
    private readonly object _lock = new();
    private DateTime _freeAt;

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var path = request.RequestUri!.AbsolutePath;
        if (path.Contains("/upload/")) request.Content = new SlowContent(request.Content!, this);

        var response = await base.SendAsync(request, ct);
        if (path.Contains("/download/"))
            response.Content = new StreamContent(new SlowStream(await response.Content.ReadAsStreamAsync(ct), this));
        return response;
    }

    /// <summary>Waits as long as the line needs for this, after all that came before it.</summary>
    private Task PassAsync(int bytes, CancellationToken ct)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            _freeAt = (_freeAt > now ? _freeAt : now) + TimeSpan.FromSeconds(bytes * 8 / (sim.Value.BandwidthMbps * 1e6));
            return Task.Delay(_freeAt - now, ct);
        }
    }

    private sealed class SlowContent(HttpContent data, SimulatedLine line) : HttpContent
    {
        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) =>
            SerializeToStreamAsync(stream, context, CancellationToken.None);

        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context, CancellationToken ct) =>
            data.CopyToAsync(new SlowStream(stream, line), context, ct);

        protected override bool TryComputeLength(out long length)
        {
            length = 0;
            return false;
        }
    }

    private sealed class SlowStream(Stream inner, SimulatedLine line) : Stream
    {
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default)
        {
            var read = await inner.ReadAsync(buffer, ct);
            await line.PassAsync(read, ct);
            return read;
        }

        public override async ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken ct = default)
        {
            await line.PassAsync(buffer.Length, ct);
            await inner.WriteAsync(buffer, ct);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) inner.Dispose();
            base.Dispose(disposing);
        }

        public override void Flush() => inner.Flush();
        public override Task FlushAsync(CancellationToken ct) => inner.FlushAsync(ct);
        public override bool CanRead => inner.CanRead;
        public override bool CanWrite => inner.CanWrite;
        public override bool CanSeek => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }
}
