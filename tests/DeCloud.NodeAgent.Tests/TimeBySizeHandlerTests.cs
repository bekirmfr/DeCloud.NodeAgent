using DeCloud.NodeAgent.Services;
using System.Net.Http.Json;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>A large report gets the time it needs on a slow line, a small question doesn't.</summary>
public sealed class TimeBySizeHandlerTests
{
    // Ten times the short pause below, so that a busy test machine can't use it up.
    private static readonly TimeSpan AnswerTime = TimeSpan.FromSeconds(1);

    [Theory]
    [InlineData(0, false)]
    [InlineData(20_000, true)] // 4 s more at 5 KB/s
    public async Task The_limit_grows_with_the_size(int bytes, bool arrives)
    {
        using var http = new HttpClient(new TimeBySizeHandler(AnswerTime) { InnerHandler = new SlowServer() })
        {
            Timeout = Timeout.InfiniteTimeSpan
        };
        var asked = http.PostAsJsonAsync("http://orchestrator/report", new { list = new string('x', bytes) });

        if (arrives) Assert.Equal("ok", await (await asked).Content.ReadAsStringAsync());
        else await Assert.ThrowsAsync<TaskCanceledException>(() => asked);
    }

    [Fact]
    public void The_report_of_a_large_disk_has_minutes() =>
        Assert.InRange(TimeBySizeHandler.LimitFor(TimeSpan.FromSeconds(30), 3_900_000).TotalMinutes, 13, 14);

    [Theory]
    [InlineData(100, true)]   // 2 s in all
    [InlineData(3000, false)] // nothing for 3 s
    public async Task An_answer_may_take_as_long_as_it_keeps_arriving(int pause, bool arrives)
    {
        var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        var serving = Task.Run(async () =>
        {
            using var client = await listener.AcceptTcpClientAsync();
            var stream = client.GetStream();
            _ = await stream.ReadAsync(new byte[4096]);
            await stream.WriteAsync("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n\""u8.ToArray());
            for (var i = 0; i < 20; i++)
            {
                await Task.Delay(pause);
                await stream.WriteAsync("x"u8.ToArray());
            }
            await stream.WriteAsync("\""u8.ToArray());
        });
        using var http = new HttpClient(new TimeBySizeHandler(AnswerTime) { InnerHandler = new SocketsHttpHandler() })
        {
            Timeout = Timeout.InfiniteTimeSpan
        };
        var asked = http.GetFromJsonAsync<string>($"http://localhost:{((System.Net.IPEndPoint)listener.LocalEndpoint).Port}/");

        if (arrives) Assert.Equal(new string('x', 20), await asked);
        else await Assert.ThrowsAsync<TaskCanceledException>(() => asked);
        listener.Stop();
    }

    private sealed class SlowServer : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            await Task.Delay(2000, ct);
            return new HttpResponseMessage { Content = new StringContent("ok") };
        }
    }
}
