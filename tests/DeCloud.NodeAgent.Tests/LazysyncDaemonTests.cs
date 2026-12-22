using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class LazysyncDaemonTests
{
    private readonly List<int> _reported = new();

    /// <summary>
    /// A rebuilt VM starts counting at 1 on its new node. The orchestrator still holds
    /// the old node's number and ignores lower ones, so the node must continue from it.
    /// </summary>
    [Fact]
    public async Task RebuiltVm_ContinuesFromTheVersionTheOrchestratorHolds()
    {
        var state = await ReportAsync(new LazysyncState { Version = 1 }, orchestratorHolds: 34);

        Assert.Equal(new[] { 1, 35 }, _reported);
        Assert.Equal(35, state.Version);
    }

    [Fact]
    public async Task NextVersion_IsReportedOnce()
    {
        var state = await ReportAsync(new LazysyncState { Version = 35 }, orchestratorHolds: 34);

        Assert.Equal(new[] { 35 }, _reported);
        Assert.Equal(35, state.Version);
    }

    [Fact]
    public async Task FailedReport_KeepsTheVersion()
    {
        var state = await ReportAsync(new LazysyncState { Version = 1 }, orchestratorHolds: null);

        Assert.Equal(new[] { 1 }, _reported);
        Assert.Equal(1, state.Version);
    }

    /// <param name="orchestratorHolds">Null: the call fails.</param>
    private async Task<LazysyncState> ReportAsync(LazysyncState state, int? orchestratorHolds)
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator
            .Setup(o => o.RegisterManifestAsync(
                It.IsAny<string>(), It.IsAny<string>(), It.IsAny<int>(), It.IsAny<List<string>>(),
                It.IsAny<int>(), It.IsAny<int>(), It.IsAny<long>(), It.IsAny<bool>(), It.IsAny<int>(),
                It.IsAny<Dictionary<long, string>?>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string _, int version, List<string> _, int _, int _, long _, bool _, int _,
                Dictionary<long, string>? _, CancellationToken _) =>
            {
                _reported.Add(version);
                if (orchestratorHolds is { } held) orchestratorHolds = Math.Max(held, version);
                return orchestratorHolds;
            });
        var daemon = new LazysyncDaemon(
            null!, Mock.Of<ICommandExecutor>(), orchestrator.Object,
            Options.Create(new LibvirtVmManagerOptions()), Mock.Of<IQmpClient>(), new HttpClient(),
            NullLogger<LazysyncDaemon>.Instance);

        await daemon.RegisterVersionAsync("vm", state, "root", new() { "cid" }, isSeeding: false, replicationFactor: 1, default);
        return state;
    }
}
