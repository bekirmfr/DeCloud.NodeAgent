using System.Net.Http.Headers;
using System.Security.Cryptography;
using DeCloud.NodeAgent.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>The node's side of the test. The orchestrator's scenario tests check that a wrong answer gets no result.</summary>
public sealed class NetworkSpeedTestTests
{
    /// <summary>One connection gets a little and then nothing more: what the others get still counts.</summary>
    [Fact]
    public async Task It_says_what_arrived_in_time_when_a_connection_is_stuck()
    {
        var data = RandomNumberGenerator.GetBytes(65_536 + 40); // the end lies across two pieces
        Done? said = null;
        string? login = null;
        long uploaded = 0;
        await using var orchestrator = await ServeAsync(app =>
        {
            app.MapPost("/api/nodes/me/network-test", (HttpRequest r) =>
            {
                login = r.Headers.Authorization;
                return Step("download");
            });
            app.MapGet("/api/nodes/me/network-test/t/download/0", () => Results.Bytes(data));
            app.MapGet("/api/nodes/me/network-test/t/download/1", async (HttpContext c) =>
            {
                await c.Response.Body.WriteAsync(data.AsMemory(0, 5));
                await c.Response.Body.FlushAsync();
                await Task.Delay(Timeout.Infinite, c.RequestAborted);
            });
            app.MapPost("/api/nodes/me/network-test/t/upload/{i}", async (HttpRequest r) =>
            {
                var piece = new byte[65_536];
                for (int read; (read = await r.Body.ReadAsync(piece)) > 0;) Interlocked.Add(ref uploaded, read);
            });
            app.MapPost("/api/nodes/me/network-test/t/next", (Done done) =>
            {
                if (said != null)
                    return Step("done", new { downloadBitsPerSecond = 4_200_000, uploadBitsPerSecond = 1_000_000, measuredAt = DateTime.UtcNow });
                said = done;
                return Step("upload");
            });
        });

        var clock = System.Diagnostics.Stopwatch.StartNew();
        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(problem);
        Assert.Equal(4_200_000, speed!.DownloadBitsPerSecond);
        Assert.Equal([new Part(data.Length, Convert.ToHexString(data[^32..])), new Part(5, Convert.ToHexString(data[..5]))], said!.Parts);
        Assert.True(uploaded > 65_536);
        Assert.Equal("Bearer key", login);
        Assert.InRange(clock.Elapsed.TotalSeconds, 0.9, 15); // the stuck connection would never end

        static object Step(string direction, object? result = null) =>
            new { testId = "t", direction, connections = 2, seconds = 1, bytes = 250_000_000, result };
    }

    [Fact]
    public async Task It_stops_as_soon_as_enough_has_arrived()
    {
        Done? said = null;
        await using var orchestrator = await ServeAsync(app =>
        {
            app.MapPost("/api/nodes/me/network-test", () => new { testId = "t", direction = "download", connections = 1, seconds = 60, bytes = 1000 });
            app.MapGet("/api/nodes/me/network-test/t/download/0", async (HttpContext c) =>
            {
                while (!c.RequestAborted.IsCancellationRequested) await c.Response.Body.WriteAsync(new byte[500], c.RequestAborted);
            });
            app.MapPost("/api/nodes/me/network-test/t/next", (Done done) =>
            {
                said = done;
                return Results.BadRequest();
            });
        });

        var (_, problem) = await RunAsync(orchestrator).WaitAsync(TimeSpan.FromSeconds(30));

        Assert.Contains("400", problem);
        Assert.True(said!.Parts.Single().Bytes >= 1000);
    }

    [Fact]
    public async Task An_older_orchestrator_is_named_as_the_reason_and_does_not_wait_for_the_test()
    {
        List<string>? ended = null;
        await using var orchestrator = await ServeAsync(app =>
        {
            app.MapPost("/api/nodes/me/network-test",
                () => new { testId = "t", direction = "download", connections = 4, bytesPerConnection = 65_536 });
            app.MapPost("/api/nodes/me/network-test/t/next", (OldDone done) =>
            {
                ended = done.Codes;
                return Results.BadRequest();
            });
        });

        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(speed);
        Assert.Contains("too old", problem);
        Assert.Empty(ended!);
    }

    [Theory]
    [InlineData(404, "too old")]
    [InlineData(429, "10 minutes")]
    [InlineData(500, "500")]
    public async Task Without_a_result_it_says_why(int status, string reason)
    {
        await using var orchestrator = await ServeAsync(app =>
            app.MapPost("/api/nodes/me/network-test", () => Results.StatusCode(status)));

        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(speed);
        Assert.Contains(reason, problem);
    }

    private sealed record OldDone(List<string> Codes);
    private sealed record Done(List<Part> Parts);
    private sealed record Part(long Bytes, string End);

    private static async Task<(Core.Models.NetworkSpeed? Speed, string? Problem)> RunAsync(WebApplication orchestrator)
    {
        using var http = new HttpClient();
        return await new NetworkSpeedTest(http, NullLogger<NetworkSpeedTest>.Instance).RunAsync(
            new Uri(orchestrator.Urls.Single()), new AuthenticationHeaderValue("Bearer", "key"), CancellationToken.None);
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
