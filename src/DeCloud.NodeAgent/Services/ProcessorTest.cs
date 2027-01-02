using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using DeCloud.Shared;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// The node's side of the processor test. The orchestrator gives out the work, holds the clock and
/// checks the answers (<see cref="ProcessorWork"/>), so nothing that is measured here goes into it.
/// </summary>
public sealed class ProcessorTest(HttpClient http, ILogger<ProcessorTest> logger)
{
    private const string Path = "/api/nodes/me/processor-test";
    /// <summary>The orchestrator ends a test after 5 minutes.</summary>
    private static readonly TimeSpan Patience = TimeSpan.FromMinutes(6);

    /// <returns>What the processor delivered, or why there is no result.</returns>
    public async Task<(ProcessorSpeed? Speed, string? Problem)> RunAsync(
        Uri orchestrator, AuthenticationHeaderValue? login, int cores, CancellationToken ct)
    {
        using var timer = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timer.CancelAfter(Patience);
        try
        {
            var step = await AskAsync(new Uri(orchestrator, Path), login, new ProcessorTestRequest(cores), timer.Token);
            while (step.Result == null)
            {
                var states = await WorkAsync(step, timer.Token);
                // This small message stops the clock, so the answers don't count as work on a slow line.
                using (var done = await SendAsync(new Uri(orchestrator, $"{Path}/{step.TestId}/done"), login,
                    new ProcessorTestDone(ProcessorWork.Fingerprint(states)), timer.Token))
                    // An older orchestrator doesn't know it, and stops the clock at the answers.
                    if (done.StatusCode != HttpStatusCode.NotFound) Check(done);
                step = await AskAsync(new Uri(orchestrator, $"{Path}/{step.TestId}/next"), login,
                    new ProcessorTestAnswer([.. states]), timer.Token);
            }
            logger.LogInformation("Processor: {Claimed} cores claimed, the work of {Delivered} delivered",
                step.Result.ClaimedCores, step.Result.CoresDelivered);
            return (step.Result, null);
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException || ex is OperationCanceledException && !ct.IsCancellationRequested)
        {
            logger.LogWarning(ex, "The processor test did not finish");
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
    /// As many threads as the processor can run at once, which is often two per core: VMs can use
    /// them all too. Each takes the next start when it is done with one.
    /// </summary>
    private static async Task<byte[][]> WorkAsync(ProcessorTestStep step, CancellationToken ct)
    {
        var states = new byte[step.Starts.Count][];
        var next = -1;
        await Task.WhenAll(Enumerable.Range(0, Math.Min(Environment.ProcessorCount, states.Length)).Select(_ => Task.Factory.StartNew(() =>
        {
            for (int i; (i = Interlocked.Increment(ref next)) < states.Length;)
                states[i] = ProcessorWork.Run(step.Starts[i], step.Pieces, step.StepsPerPiece, ct, step.FirstStep);
        }, ct, TaskCreationOptions.LongRunning, TaskScheduler.Default)));
        return states;
    }

    private async Task<ProcessorTestStep> AskAsync(Uri to, AuthenticationHeaderValue? login, object body, CancellationToken ct)
    {
        using var answer = await SendAsync(to, login, body, ct);
        Check(answer);
        return (await answer.Content.ReadFromJsonAsync<ProcessorTestStep>(ct))!;
    }

    private async Task<HttpResponseMessage> SendAsync(Uri to, AuthenticationHeaderValue? login, object body, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, to) { Content = JsonContent.Create(body, body.GetType()) };
        request.Headers.Authorization = login;
        return await http.SendAsync(request, ct);
    }

    private static void Check(HttpResponseMessage answer)
    {
        if (!answer.IsSuccessStatusCode)
            throw new HttpRequestException($"the orchestrator answered {(int)answer.StatusCode}", null, answer.StatusCode);
    }
}
