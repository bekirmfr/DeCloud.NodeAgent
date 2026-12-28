using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using DeCloud.NodeAgent.Core.Models;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// The node's side of the network speed test. The orchestrator says what to transfer next, holds
/// the clock and keeps the result, so nothing that is measured here goes into it.
/// </summary>
public sealed class NetworkSpeedTest(HttpClient http, ILogger<NetworkSpeedTest> logger)
{
    private const int CodeLength = 32;
    private const string Path = "/api/nodes/me/network-test";
    /// <summary>One test takes at most 3 minutes; the rest is for waiting until the line there is free.</summary>
    private static readonly TimeSpan Patience = TimeSpan.FromMinutes(10);

    private sealed record Step(string TestId, string Direction, int Connections, int BytesPerConnection, NetworkSpeed? Result);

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
                var part = $"{Path}/{step.TestId}/{step.Direction}/";
                var codes = await Task.WhenAll(Enumerable.Range(0, step.Connections).Select(i => step.Direction == "download"
                    ? DownloadAsync(new Uri(orchestrator, part + i), login, timer.Token)
                    : UploadAsync(new Uri(orchestrator, part + i), login, step.BytesPerConnection, timer.Token)));
                step = await AskAsync(orchestrator, login, $"{Path}/{step.TestId}/next",
                    new { codes = codes.OfType<string>() }, timer.Token);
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

    private async Task<Step> AskAsync(Uri orchestrator, AuthenticationHeaderValue? login, string path, object? body, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Post, new Uri(orchestrator, path), login,
            body == null ? null : JsonContent.Create(body), ct);
        return (await answer.Content.ReadFromJsonAsync<Step>(ct))!;
    }

    /// <summary>Takes everything in and returns the code that it ends with.</summary>
    private async Task<string?> DownloadAsync(Uri from, AuthenticationHeaderValue? login, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Get, from, login, null, ct);
        await using var body = await answer.Content.ReadAsStreamAsync(ct);
        // The last bytes of each piece move to the front, so that the end is always whole.
        var piece = new byte[CodeLength + 64 * 1024];
        int kept = 0, read;
        while ((read = await body.ReadAsync(piece.AsMemory(kept, piece.Length - kept), ct)) > 0)
        {
            var filled = kept + read;
            kept = Math.Min(filled, CodeLength);
            piece.AsSpan(filled - kept, kept).CopyTo(piece);
        }
        return Convert.ToHexString(piece, 0, kept);
    }

    private async Task<string?> UploadAsync(Uri to, AuthenticationHeaderValue? login, int bytes, CancellationToken ct)
    {
        using var answer = await SendAsync(HttpMethod.Post, to, login, new Filler(bytes), ct);
        return null;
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

    /// <summary>Random bytes, so that nothing on the way can make them smaller.</summary>
    private sealed class Filler(int bytes) : HttpContent
    {
        private static readonly byte[] Piece = RandomNumberGenerator.GetBytes(64 * 1024);

        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) =>
            SerializeToStreamAsync(stream, context, CancellationToken.None);

        protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context, CancellationToken ct)
        {
            for (var left = bytes; left > 0; left -= Piece.Length)
                await stream.WriteAsync(Piece.AsMemory(0, Math.Min(left, Piece.Length)), ct);
        }

        protected override bool TryComputeLength(out long length)
        {
            length = bytes;
            return true;
        }
    }
}
