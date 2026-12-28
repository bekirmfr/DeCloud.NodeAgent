using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Core.Models.State;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services.State;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// System VMs are critical, so only the operator changes their version. A newer
/// version that arrives waits, and a repair brings back the one that worked.
/// </summary>
public class SystemVmVersionTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("system-vm-version-").FullName;
    private readonly ObligationStateRepository _store;
    private readonly VmRepository _records;
    private readonly ObligationStateService _state;
    private readonly SystemVmService _systemVms;
    private readonly SystemVmReconciler _reconciler;
    private readonly OutstandingCommands _outstanding = new(NullLogger<OutstandingCommands>.Instance);
    private readonly List<VmInstance> _vms = [];

    public SystemVmVersionTests()
    {
        _store = new ObligationStateRepository(
            Path.Combine(_dir, "state.db"), NullLogger<ObligationStateRepository>.Instance);
        _records = new VmRepository(Path.Combine(_dir, "vms.db"), NullLogger<VmRepository>.Instance);
        _state = new ObligationStateService(_store, NullLogger<ObligationStateService>.Instance);

        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.IsVmListComplete).Returns(true);
        vms.Setup(v => v.GetAllVms(null, null)).Returns(() => _vms.ToList());

        var pipeline = new Mock<IVmDeploymentPipeline>();
        pipeline.Setup(p => p.DeployAsync(It.IsAny<VmSpec>(), It.IsAny<IReadOnlyList<TemplateArtifact>>(),
                It.IsAny<string?>(), It.IsAny<CancellationToken>()))
            .Callback((VmSpec spec, IReadOnlyList<TemplateArtifact> _, string? _, CancellationToken _) =>
            {
                spec.IpAddress = "192.168.122.5";
                _vms.Add(new VmInstance { VmId = spec.Id, Name = spec.Name, Spec = spec, Status = VmStatus.Running });
            })
            .ReturnsAsync(new VmOperationResult { Success = true });

        _systemVms = new SystemVmService(
            vms.Object, _state, Mock.Of<ICommandExecutor>(), Mock.Of<IVmGuestDiagnostics>(),
            NullLogger<SystemVmService>.Instance);
        var reality = new RealityProjection(vms.Object, NullLogger<RealityProjection>.Instance);
        _reconciler = new SystemVmReconciler(
            _state, _systemVms,
            new IntentComputation(reality, NullLogger<IntentComputation>.Instance), reality,
            _outstanding,
            pipeline.Object, vms.Object, _records, NullLogger<SystemVmReconciler>.Instance);
    }

    public void Dispose()
    {
        _store.Dispose();
        _records.Dispose();
        SqliteConnection.ClearAllPools();
        Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public async Task A_repair_brings_back_the_version_in_use_although_a_newer_one_waits()
    {
        await _state.SaveObligationsAsync([new ObligationDescriptor { Role = "dht", Deps = [] }]);
        await Receive(1);
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(1, Running());
        await PassesItsChecks();
        Assert.False(await _systemVms.IsUpdateWaitingAsync("dht"));

        await Receive(2);
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(1, Running());
        Assert.True(await _systemVms.IsUpdateWaitingAsync("dht"));

        _vms.Clear();
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(1, Running());
        Assert.True(await _systemVms.IsUpdateWaitingAsync("dht"));
    }

    [Fact]
    public async Task A_first_version_that_never_worked_does_not_hold_back_its_fix()
    {
        await _state.SaveObligationsAsync([new ObligationDescriptor { Role = "dht", Deps = [] }]);
        await Receive(1);
        await _reconciler.RunCycleAsync(default);

        await Receive(2);
        _vms.Clear();
        _outstanding.Clear("dht"); // the time to boot is over
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(2, Running());
    }

    private Task Receive(int revision) => _state.SaveSystemTemplateAsync(
        "dht", $$"""{"cloudInitContent": "", "revision": {{revision}} }""", revision);

    private int? Running() => _systemVms.GetTemplateRevision(Assert.Single(_vms).VmId);

    private async Task PassesItsChecks()
    {
        Assert.Single(_vms).Services = [new VmServiceModel { Name = "System", Status = ServiceStatus.Ready }];
        await _reconciler.RunCycleAsync(default);
    }
}
