using System.Net;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Contracts;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class LineSpeedTests
{
    private readonly string _folder = Directory.CreateTempSubdirectory("line").FullName;

    private LineSpeed Speed() =>
        new(Options.Create(new LibvirtVmManagerOptions { VmStoragePath = _folder }), NullLogger<LineSpeed>.Instance);

    [Fact]
    public void It_starts_with_the_test_and_keeps_what_was_learned_over_a_restart()
    {
        var speed = Speed();
        Assert.Equal(new LearnedSpeed(null, null), speed.Now);
        speed.Tested(new NodeNetwork(2_000_000, 10_000_000, []));
        Assert.Equal((1_900_000, 9_500_000), speed.Limits);

        speed.Downloaded(20_000_000);
        speed.Tested(new NodeNetwork(2_000_000, 10_000_000, [])); // the same result in the next heartbeat
        Assert.Equal((19_000_000, 9_500_000), speed.Limits);

        Assert.Equal(new LearnedSpeed(19_000_000, 9_500_000), Speed().Now);
    }

    [Fact]
    public void The_usual_ping_is_kept_over_a_restart()
    {
        var speed = Speed();
        speed.Downloaded(20_000_000);
        speed.Next(1000, 1000, 12);
        speed.Save();
        Assert.Contains("\"UsualPing\":12", File.ReadAllText(Path.Combine(_folder, "line-speed.json")));
    }

    [Fact]
    public void A_file_that_cant_be_read_is_no_reason_to_stop()
    {
        File.WriteAllText(Path.Combine(_folder, "line-speed.json"), "{ nonsense");
        Assert.Equal(new LearnedSpeed(null, null), Speed().Now);
    }

    [Fact]
    public async Task A_download_shows_how_fast_an_empty_node_is_and_a_refused_one_changes_nothing()
    {
        var speed = Speed();
        await Probe(speed, HttpStatusCode.NotFound).RunAsync(default);
        Assert.Null(speed.Now.DownloadBitsPerSecond);

        await Probe(speed, HttpStatusCode.OK).RunAsync(default);
        Assert.True(speed.Now.DownloadBitsPerSecond > 0);
        Assert.Null(speed.Now.UploadBitsPerSecond);
    }

    private static DownloadProbe Probe(LineSpeed speed, HttpStatusCode status) =>
        new(new HttpClient(new Server(status)), speed, NullLogger<DownloadProbe>.Instance) { Time = TimeSpan.FromSeconds(5) };

    private sealed class Server(HttpStatusCode status) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(status) { Content = new ByteArrayContent(new byte[1_000_000]) });
    }
}
