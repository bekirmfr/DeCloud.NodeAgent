using System.Net;
using System.Net.Http.Headers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public sealed class InternetCheckTests
{
    /// <summary>The node's login key is for the orchestrator only.</summary>
    [Fact]
    public async Task Outside_services_never_get_the_login_key()
    {
        var toOrchestrator = new Recorder("{}");
        var toOthers = new Recorder("203.0.113.7\n");
        using var http = new HttpClient(toOrchestrator);
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "the-key");
        var client = new OrchestratorClient(
            http, Options.Create(new OrchestratorClientOptions { BaseUrl = "https://orchestrator.test" }),
            null!, new NodeStateService(NullLogger<NodeStateService>.Instance), null!, null!, null!, null!, null!, null!, null!, null!, null!,
            new InternetCheck(new HttpClient(toOthers), NullLogger<InternetCheck>.Instance), NullLogger<OrchestratorClient>.Instance);

        await client.FetchStateAsync();

        Assert.NotEmpty(toOrchestrator.Requests);
        Assert.All(toOrchestrator.Requests, r => Assert.Equal("orchestrator.test", r.RequestUri!.Host));
        var asked = Assert.Single(toOthers.Requests);
        Assert.Null(asked.Headers.Authorization);
    }

    [Fact]
    public async Task The_next_service_is_asked_when_one_gives_no_address()
    {
        var others = new Recorder("<html>", "203.0.113.7");
        Assert.True(await new InternetCheck(new HttpClient(others), NullLogger<InternetCheck>.Instance).IsReachableAsync(default));
        Assert.Equal(2, others.Requests.Count);
    }

    private sealed class Recorder(params string[] answers) : HttpMessageHandler
    {
        public List<HttpRequestMessage> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            Requests.Add(request);
            var answer = answers[Math.Min(Requests.Count, answers.Length) - 1];
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(answer) });
        }
    }
}
