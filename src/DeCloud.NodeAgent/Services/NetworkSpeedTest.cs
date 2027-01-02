using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Models;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// The node's side of the network speed test. The orchestrator says what to transfer next, holds
/// the clock and keeps the result. Each direction has a fixed time, so that one connection that gets
/// stuck doesn't hold up the result.
/// </summary>
public sealed class NetworkSpeedTest(HttpClient http, ILogger<NetworkSpeedTest> logger)
{
    private const int EndLength = 32;
    private const string Path = "/api/nodes/me/network-test";
    /// <summary>One test takes at most 3 minutes; the rest is for waiting until the line there is free.</summary>
    private static readonly TimeSpan Patience = TimeSpan.FromMinutes(10);

    private sealed record Step(string TestId, string Direction, int Connections, int Seconds, int Bytes, NetworkSpeed? Result);

    /// <returns>The speed, or why there is none.</returns>
    public async Task<(NetworkSpeed? Speed, string? Problem)> RunAsync(
        Uri orchestrator, AuthenticationHeaderValue? login, CancellationToken ct)
    {
        using var timer = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timer.CancelAfter(Patience);
        try
        {
            var step = await AskAsync(orchestrator, login, Path, null, timer.Token);
            while (step.Result == null)
            {
                if (step is not { Connections: > 0, Seconds: > 0, Bytes: > 0 })
                {
                    await GiveUpAsync(orchestrator, login, step.TestId, timer.Token);
                    return (null, "the orchestrator is too old for this node");
                }
                var line = new Line(step.Connections, step.Seconds, step.Bytes);
                using var hangUp = CancellationTokenSource.CreateLinkedTokenSource(timer.Token);
                var moving = Enumerable.Range(0, step.Connections).Select(i =>
                {
                    var uri = new Uri(orchestrator, $"{Path}/{step.TestId}/{step.Direction}/{i}");
                    return step.Direction == "download" ? DownloadAsync(uri, login, line, i, hangUp.Token) : UploadAsync(uri, login, line, hangUp.Token);
                }).ToArray();
                // When all have ended by themselves there is nothing to wait for either.
                await Task.WhenAny(line.Done, Task.WhenAll(moving)).WaitAsync(timer.Token);

                var next = $"{Path}/{step.TestId}/next";
                step = await AskAsync(orchestrator, login, next, new Report(line), timer.Token);
                hangUp.Cancel();
                foreach (var one in moving)
                    try { await one; }
                    catch (Exception ex) when (ex is HttpRequestException or IOException or OperationCanceledException) { }
            }
            logger.LogInformation("Network speed: {Down:F1} Mbps down, {Up:F1} Mbps up",
                step.Result.DownloadBitsPerSecond / 1e6, step.Result.UploadBitsPerSecond / 1e6);
            return (step.Result, null);
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException || ex is OperationCanceledException && !ct.IsCancellationRequested)
        {
            logger.LogWarning(ex, "The network speed test did not finish");
            return (null, ex switch
            {
                HttpRequestException { StatusCode: HttpStatusCode.TooManyRequests } => "tested several times just now, try again in 10 minutes",
                HttpRequestException { StatusCode: HttpStatusCode.NotFound } => "the orchestrator stopped the test, or is too old to have one",
                OperationCanceledException => "it took too long",
                _ => ex.Message,
            });
        }
    }

    /// <summary>
    /// Ends a test that an older orchestrator has begun. Without this it would wait for it, and let
    /// no other node test meanwhile, for 3 minutes. It answers a round without data with an error.
    /// </summary>
    private async Task GiveUpAsync(Uri orchestrator, AuthenticationHeaderValue? login, string testId, CancellationToken ct)
    {
        try
        {
            using var _ = await SendAsync(HttpMethod.Post, new Uri(orchestrator, $"{Path}/{testId}/next"), login,
                JsonContent.Create(new { codes = Array.Empty<string>() }), ct);
        }
        catch (HttpRequestException) { }
    }

    private async Task<Step> AskAsync(Uri orchestrator, AuthenticationHeaderValue? login, string path, HttpContent? body, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Post, new Uri(orchestrator, path), login, body, ct);
        return (await answer.Content.ReadFromJsonAsync<Step>(ct))!;
    }

    private async Task DownloadAsync(Uri from, AuthenticationHeaderValue? login, Line line, int connection, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Get, from, login, null, ct);
        await using var body = await answer.Content.ReadAsStreamAsync(ct);
        line.Start();
        var piece = new byte[64 * 1024];
        for (int read; (read = await body.ReadAsync(piece, ct)) > 0;)
            line.Arrived(connection, piece.AsSpan(0, read));
    }

    private async Task UploadAsync(Uri to, AuthenticationHeaderValue? login, Line line, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Post, to, login, new Filler(line), ct);
    }

    private async Task<HttpResponseMessage> SendAsync(
        HttpMethod method, Uri to, AuthenticationHeaderValue? login, HttpContent? content, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(method, to) { Content = content };
        request.Headers.Authorization = login;
        var answer = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
        if (answer.IsSuccessStatusCode) return answer;
        answer.Dispose();
        throw new HttpRequestException($"the orchestrator answered {(int)answer.StatusCode}", null, answer.StatusCode);
    }

    /// <summary>The time of one direction, and what its connections got.</summary>
    private sealed class Line(int connections, int seconds, long enough)
    {
        private readonly object _lock = new();
        private readonly TaskCompletionSource _done = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly long[] _bytes = new long[connections];
        private readonly byte[][] _ends = [.. Enumerable.Range(0, connections).Select(_ => Array.Empty<byte>())];
        private long _moved;
        private bool _started;

        /// <summary>The time is up, or enough has arrived.</summary>
        public Task Done => _done.Task;

        /// <summary>The time runs from the first connection that stands, not from when it was asked for.</summary>
        public void Start()
        {
            lock (_lock)
            {
                if (_started) return;
                _started = true;
            }
            _ = Task.Delay(TimeSpan.FromSeconds(seconds)).ContinueWith(_ => _done.TrySetResult(), TaskScheduler.Default);
        }

        public void Arrived(int connection, ReadOnlySpan<byte> piece)
        {
            lock (_lock)
            {
                _bytes[connection] += piece.Length;
                _ends[connection] = piece.Length >= EndLength
                    ? piece[^EndLength..].ToArray()
                    : [.. _ends[connection].TakeLast(EndLength - piece.Length), .. piece];
                _moved += piece.Length;
                if (_moved >= enough) _done.TrySetResult();
            }
        }

        public object Parts()
        {
            lock (_lock)
                return new { parts = _bytes.Select((bytes, i) => new { bytes, end = Convert.ToHexString(_ends[i]) }).ToArray() };
        }
    }

    /// <summary>
    /// What has arrived when this is written, not when it was asked for: on a full line it can take a
    /// while to get a connection for it, and until then the data goes on arriving.
    /// </summary>
    private sealed class Report : HttpContent
    {
        private readonly Line _line;

        public Report(Line line)
        {
            _line = line;
            Headers.ContentType = new("application/json");
        }

        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context)
        {
            await stream.FlushAsync();
            await JsonSerializer.SerializeAsync(stream, _line.Parts());
        }

        protected override bool TryComputeLength(out long length)
        {
            length = 0;
            return false;
        }
    }

    /// <summary>Random bytes, so that nothing on the way can make them smaller.</summary>
    private sealed class Filler(Line line) : HttpContent
    {
        private static readonly byte[] Piece = RandomNumberGenerator.GetBytes(64 * 1024);

        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) =>
            SerializeToStreamAsync(stream, context, CancellationToken.None);

        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context, CancellationToken ct)
        {
            line.Start();
            // Only the orchestrator knows when enough has arrived. Then it hangs up.
            while (!line.Done.IsCompleted) await stream.WriteAsync(Piece, ct);
        }

        protected override bool TryComputeLength(out long length)
        {
            length = 0;
            return false;
        }
    }
}
