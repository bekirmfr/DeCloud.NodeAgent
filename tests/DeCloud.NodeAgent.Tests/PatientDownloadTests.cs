using DeCloud.NodeAgent.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>A download on a bad line continues where it broke.</summary>
public sealed class PatientDownloadTests : IDisposable
{
    private readonly string _path = Path.GetTempFileName();
    private readonly byte[] _file = RandomNumberGenerator.GetBytes(300_000);

    public void Dispose() => File.Delete(_path);

    private Task<string> DownloadAsync(Server server, TimeSpan? patience = null) => PatientDownload.ToFileAsync(
        new HttpClient(server), "http://images/os.img", _path, NullLogger.Instance, default,
        patience: patience, pause: TimeSpan.FromMilliseconds(1));

    [Fact]
    public async Task A_broken_download_continues_where_it_was()
    {
        var server = new Server(_file) { BreaksAfter = 100_000 };

        var hash = await DownloadAsync(server);

        Assert.Equal(_file, File.ReadAllBytes(_path));
        Assert.Equal(Convert.ToHexString(SHA256.HashData(_file)).ToLowerInvariant(), hash);
        Assert.Equal(new long[] { 0, 100_000, 200_000 }, server.AskedFrom);
    }

    [Fact]
    public async Task A_file_that_changed_meanwhile_comes_from_the_start()
    {
        var newer = RandomNumberGenerator.GetBytes(150_000);
        var server = new Server(_file) { BreaksAfter = 200_000, Next = newer };

        await DownloadAsync(server);

        Assert.Equal(newer, File.ReadAllBytes(_path));
    }

    [Theory]
    [InlineData(false)] // it can continue, but never sends anything more
    [InlineData(true)]  // it always starts over and breaks at the same place
    public async Task Without_anything_new_it_gives_up(bool noRanges)
    {
        var server = new Server(_file) { BreaksAfter = 100_000, NoRanges = noRanges, OnlyOnce = !noRanges };
        await Assert.ThrowsAsync<IOException>(() => DownloadAsync(server, TimeSpan.FromMilliseconds(200)));
    }

    [Fact]
    public async Task A_file_that_is_not_there_is_not_asked_for_again()
    {
        var server = new Server(_file) { Answer = HttpStatusCode.NotFound };
        await Assert.ThrowsAsync<HttpRequestException>(() => DownloadAsync(server));
        Assert.Single(server.AskedFrom);
    }

    private sealed class Server(byte[] file) : HttpMessageHandler
    {
        private byte[] _file = file;
        public int BreaksAfter { get; init; }
        public byte[]? Next { get; init; }
        public bool NoRanges { get; init; }
        public bool OnlyOnce { get; init; }
        public HttpStatusCode Answer { get; init; } = HttpStatusCode.OK;
        public List<long> AskedFrom { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            var from = request.Headers.Range?.Ranges.Single().From ?? 0;
            AskedFrom.Add(from);
            if (Answer != HttpStatusCode.OK) return Task.FromResult(new HttpResponseMessage(Answer));
            if (OnlyOnce && AskedFrom.Count > 1) throw new HttpRequestException("no route to host");

            var tag = new EntityTagHeaderValue($"\"{Convert.ToHexString(SHA256.HashData(_file))}\"");
            var same = !NoRanges && from > 0 && request.Headers.IfRange?.EntityTag?.Equals(tag) == true;
            var part = _file[(same ? (int)from : 0)..];
            var response = new HttpResponseMessage(same ? HttpStatusCode.PartialContent : HttpStatusCode.OK)
            {
                Content = new StreamContent(new BreakingStream(part, BreaksAfter))
            };
            response.Headers.ETag = tag;
            response.Content.Headers.ContentLength = part.Length;
            if (same) response.Content.Headers.ContentRange = new(from, _file.Length - 1, _file.Length);
            if (Next != null) _file = Next;
            return Task.FromResult(response);
        }
    }

    private sealed class BreakingStream(byte[] data, int breaksAfter) : MemoryStream(data)
    {
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default)
        {
            var left = breaksAfter - Position;
            if (left <= 0 && Position < Length) throw new IOException("connection reset");
            return base.ReadAsync(buffer[..(int)Math.Min(buffer.Length, Math.Max(left, 0))], ct);
        }
    }
}
