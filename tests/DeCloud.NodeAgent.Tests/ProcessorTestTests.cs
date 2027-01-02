using System.Net.Http.Headers;
using System.Security.Cryptography;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>The node's side of the test. The orchestrator's scenario tests check that a wrong answer gets no result.</summary>
public sealed class ProcessorTestTests
{
    /// <summary>An older orchestrator doesn't know the fingerprint yet.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task It_claims_its_cores_and_does_the_work_of_every_start(bool knowsFingerprint)
    {
        // More than it has cores.
        List<byte[]> starts = [.. Enumerable.Range(0, 5).Select(_ => RandomNumberGenerator.GetBytes(32))];
        int? claimed = null;
        List<byte[]> answered = [];
        byte[]? fingerprint = null;
        await using var orchestrator = await ServeAsync(app =>
        {
            app.MapPost("/api/nodes/me/processor-test", (ProcessorTestRequest r) =>
            {
                claimed = r.Cores;
                return new ProcessorTestStep("t", starts, Pieces: 3, StepsPerPiece: 1000, FirstStep: 123_456_789_012);
            });
            if (knowsFingerprint) app.MapPost("/api/nodes/me/processor-test/t/done", (ProcessorTestDone d) =>
            {
                Assert.Empty(answered); // it has to come first
                fingerprint = d.Fingerprint;
            });
            app.MapPost("/api/nodes/me/processor-test/t/next", (ProcessorTestAnswer a) =>
            {
                answered = a.States;
                return new ProcessorTestStep("t", [], 0, 0, new ProcessorSpeed { ClaimedCores = 2, FastestCore = 10, AllCores = 15 });
            });
        });

        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(problem);
        Assert.Equal(1.5, speed!.CoresDelivered);
        Assert.Equal(2, claimed);
        Assert.Equal(starts.Select(s => ProcessorWork.Run(s, 3, 1000, firstStep: 123_456_789_012)), answered);
        Assert.Equal(knowsFingerprint ? ProcessorWork.Fingerprint(answered) : null, fingerprint);
    }

    [Theory]
    [InlineData(404, "too old")]
    [InlineData(429, "10 minutes")]
    [InlineData(500, "500")]
    public async Task Without_a_result_it_says_why(int status, string reason)
    {
        await using var orchestrator = await ServeAsync(app =>
            app.MapPost("/api/nodes/me/processor-test", () => Results.StatusCode(status)));

        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(speed);
        Assert.Contains(reason, problem);
    }

    private static async Task<(ProcessorSpeed? Speed, string? Problem)> RunAsync(WebApplication orchestrator)
    {
        using var http = new HttpClient();
        return await new ProcessorTest(http, NullLogger<ProcessorTest>.Instance).RunAsync(
            new Uri(orchestrator.Urls.Single()), new AuthenticationHeaderValue("Bearer", "key"), cores: 2, CancellationToken.None);
    }

    private static async Task<WebApplication> ServeAsync(Action<WebApplication> routes)
    {
        // Not the agent's own appsettings.json, which names its real port.
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { ContentRootPath = Path.GetTempPath() });
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        var app = builder.Build();
        routes(app);
        await app.StartAsync();
        return app;
    }
}
