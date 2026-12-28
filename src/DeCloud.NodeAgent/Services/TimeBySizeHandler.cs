namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Gives each request the time that its size needs on a slow line. The disk report of a VM
/// with 50 GB is about 4 MB, a heartbeat a few KB: one limit can't fit both. The answer may
/// take as long as it keeps arriving: the order to rebuild that VM is as large.
/// </summary>
public sealed class TimeBySizeHandler(TimeSpan answerTime) : DelegatingHandler
{
    /// <summary>The slowest upload that must still work.</summary>
    public const int BytesPerSecond = 5_000;

    public static TimeSpan LimitFor(TimeSpan answerTime, long bytes) =>
        answerTime + TimeSpan.FromSeconds((double)bytes / BytesPerSecond);

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        if (request.Content != null) await request.Content.LoadIntoBufferAsync(); // JSON has no length before
        var limit = LimitFor(answerTime, request.Content?.Headers.ContentLength ?? 0);

        using var timer = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timer.CancelAfter(limit);
        try
        {
            var response = await base.SendAsync(request, timer.Token);
            response.Content = await ReadAsync(response.Content, timer);
            return response;
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TaskCanceledException(
                $"No answer from the orchestrator within {limit.TotalSeconds:0} seconds", new TimeoutException());
        }
    }

    private async Task<HttpContent> ReadAsync(HttpContent arriving, CancellationTokenSource timer)
    {
        using var whole = new MemoryStream();
        await using var body = await arriving.ReadAsStreamAsync(timer.Token);
        var piece = new byte[16 * 1024];
        int read;
        do
        {
            timer.CancelAfter(answerTime);
            read = await body.ReadAsync(piece, timer.Token);
            whole.Write(piece, 0, read);
        } while (read > 0);

        var content = new ByteArrayContent(whole.ToArray());
        foreach (var (name, values) in arriving.Headers)
            content.Headers.TryAddWithoutValidation(name, values);
        return content;
    }
}
