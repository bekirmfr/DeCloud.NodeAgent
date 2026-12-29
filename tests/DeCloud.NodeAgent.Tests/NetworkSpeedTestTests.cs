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
    [Theory]
    [InlineData(200_000)]
    [InlineData(65_536 + 40)] // the code lies across two pieces
    public async Task It_returns_the_code_at_the_end_and_sends_as_much_as_asked(int bytes)
    {
        var code = RandomNumberGenerator.GetBytes(32);
        string? returned = null, login = null;
        long uploaded = 0;
        await using var orchestrator = await ServeAsync(app =>
        {
            app.MapPost("/api/nodes/me/network-test", (HttpRequest r) =>
            {
                login = r.Headers.Authorization;
                return new { testId = "t", direction = "download", connections = 1, bytesPerConnection = bytes };
            });
            app.MapGet("/api/nodes/me/network-test/t/download/0", () => Results.Bytes([.. new byte[bytes - 32], .. code]));
            app.MapPost("/api/nodes/me/network-test/t/upload/0", async (HttpRequest r) =>
            {
                using var arrived = new MemoryStream();
                await r.Body.CopyToAsync(arrived);
                uploaded = arrived.Length;
            });
            app.MapPost("/api/nodes/me/network-test/t/next", (Done done) =>
            {
                if (returned != null)
                    return (object)new { testId = "t", direction = "done", connections = 1, bytesPerConnection = bytes,
                        result = new { downloadBitsPerSecond = 4_200_000, uploadBitsPerSecond = 1_000_000, measuredAt = DateTime.UtcNow } };
                returned = done.Codes.Single();
                return new { testId = "t", direction = "upload", connections = 1, bytesPerConnection = bytes };
            });
        });

        var (speed, problem) = await RunAsync(orchestrator);

        Assert.Null(problem);
        Assert.Equal(4_200_000, speed!.DownloadBitsPerSecond);
        Assert.Equal(Convert.ToHexString(code), returned);
        Assert.Equal(bytes, uploaded);
        Assert.Equal("Bearer key", login);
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

    private sealed record Done(List<string> Codes);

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
