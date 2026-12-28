using Microsoft.Extensions.Logging;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Downloads a file, however slow the line is. The whole has no time limit. When the
/// connection breaks or stalls, the download continues where it was, and it fails once
/// nothing new has arrived for <see cref="Patience"/>.
/// </summary>
public static class PatientDownload
{
    public static readonly TimeSpan Patience = TimeSpan.FromMinutes(5);

    /// <summary>A connection that brings nothing for this long is dead: open a new one.</summary>
    private static readonly TimeSpan Stall = TimeSpan.FromMinutes(1);

    private static readonly TimeSpan Pause = TimeSpan.FromSeconds(5);

    /// <param name="progress">Called with the bytes so far and the size of the file, 0 if unknown.</param>
    /// <returns>The SHA256 of the file, in lower case.</returns>
    public static async Task<string> ToFileAsync(
        HttpClient http, string url, string path, ILogger logger, CancellationToken ct,
        Action<long, long>? progress = null, TimeSpan? patience = null, TimeSpan? pause = null)
    {
        patience ??= Patience;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using var file = new FileStream(
            path, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 81920, useAsync: true);
        var buffer = new byte[81920];
        long done = 0, furthest = 0, size = 0;
        RangeConditionHeaderValue? sameFile = null;
        var lastProgress = DateTime.UtcNow;

        while (true)
        {
            var writing = false; // a full disk is not a bad connection
            try
            {
                using var attempt = CancellationTokenSource.CreateLinkedTokenSource(ct);
                attempt.CancelAfter(Stall);

                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                if (done > 0 && sameFile != null)
                {
                    request.Headers.Range = new RangeHeaderValue(done, null);
                    request.Headers.IfRange = sameFile; // a file that changed comes from the start
                }
                using var response = await http.SendAsync(
                    request, HttpCompletionOption.ResponseHeadersRead, attempt.Token);
                response.EnsureSuccessStatusCode();

                if (response.StatusCode != HttpStatusCode.PartialContent || response.Content.Headers.ContentRange?.From != done)
                {
                    if (response.StatusCode == HttpStatusCode.PartialContent)
                        throw new InvalidDataException($"{url} sent another part of the file than asked for");
                    done = 0;
                    file.SetLength(0);
                    hash.GetHashAndReset();
                    size = response.Content.Headers.ContentLength ?? 0;
                    sameFile = response.Headers.ETag is { IsWeak: false } tag ? new(tag)
                        : response.Content.Headers.LastModified is { } modified ? new(modified)
                        : null;
                }

                await using var body = await response.Content.ReadAsStreamAsync(attempt.Token);
                int read;
                while ((read = await body.ReadAsync(buffer, attempt.Token)) > 0)
                {
                    attempt.CancelAfter(Stall);
                    writing = true;
                    await file.WriteAsync(buffer.AsMemory(0, read), ct);
                    writing = false;
                    hash.AppendData(buffer, 0, read);
                    done += read;
                    // Not when a server that can't continue sends the same bytes once more.
                    if (done > furthest) (furthest, lastProgress) = (done, DateTime.UtcNow);
                    progress?.Invoke(done, size);
                }
                if (size > 0 && done < size) throw new IOException("the connection was closed early");

                writing = true;
                await file.FlushAsync(ct);
                return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
            }
            catch (Exception ex) when (!writing && !ct.IsCancellationRequested && IsConnection(ex))
            {
                if (DateTime.UtcNow - lastProgress >= patience)
                    throw new IOException(
                        $"Download of {url} failed at {done} of {size} bytes, nothing new for " +
                        $"{patience.Value.TotalMinutes:0} minutes: {ex.Message}", ex);
                logger.LogWarning("Download of {Url} was interrupted at {Done} of {Size} bytes, it continues: {Reason}",
                    url, done, size, ex.Message);
            }
            await Task.Delay(pause ?? Pause, ct);
        }
    }

    private static bool IsConnection(Exception ex) => ex switch
    {
        HttpRequestException { StatusCode: { } status } => // the server answered: ask again only if it is busy
            (int)status >= 500 || status is HttpStatusCode.RequestTimeout or HttpStatusCode.TooManyRequests,
        HttpRequestException or IOException or OperationCanceledException => true,
        _ => false,
    };
}
