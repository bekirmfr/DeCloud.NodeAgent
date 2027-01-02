using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Core.Models.State;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services.State;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// System VMs are critical, so only the operator changes their version. A newer version
/// that arrives waits, and a repair brings back the one that worked. An update keeps the
/// old VM until the new one works.
/// </summary>
public class SystemVmVersionTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("system-vm-version-").FullName;
    private readonly ObligationStateRepository _store;
    private readonly VmRepository _records;
    private readonly ObligationStateService _state;
    private readonly SystemVmService _systemVms;
    private readonly OutstandingCommands _outstanding = new(NullLogger<OutstandingCommands>.Instance);
    private readonly SystemVmUpdater _updater;
    private readonly StartupRepair _startupRepair = new();
    private readonly SystemVmReconciler _reconciler;

    // The node's VMs, and what happened to them and to the store's disk, in order.
    private readonly List<VmInstance> _vms = [];
    private readonly List<string> _events = [];
    private readonly HashSet<int> _broken = []; // versions whose program never starts
    private readonly HashSet<int> _failing = []; // versions that start but don't pass their checks

    public SystemVmVersionTests()
    {
        _store = new ObligationStateRepository(
            Path.Combine(_dir, "state.db"), NullLogger<ObligationStateRepository>.Instance);
        _records = new VmRepository(Path.Combine(_dir, "vms.db"), NullLogger<VmRepository>.Instance);
        _state = new ObligationStateService(_store, NullLogger<ObligationStateService>.Instance);

        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.IsVmListComplete).Returns(true);
        vms.Setup(v => v.GetAllVms(null, null)).Returns(() => _vms.Where(v => !v.IsSetAside).ToList());
        vms.Setup(v => v.GetSetAsideVms()).Returns(() => _vms.Where(v => v.IsSetAside).ToList());
        vms.Setup(v => v.GetVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, CancellationToken _) => _vms.SingleOrDefault(v => v.VmId == id));
        vms.Setup(v => v.SetAsideAsync(It.IsAny<string>(), It.IsAny<bool>(), It.IsAny<CancellationToken>()))
            .Callback((string id, bool aside, CancellationToken _) =>
            {
                var labels = _vms.Single(v => v.VmId == id).Spec.Labels!;
                if (aside) labels[VmInstance.SetAsideLabel] = "true";
                else labels.Remove(VmInstance.SetAsideLabel);
            })
            .Returns(Task.CompletedTask);
        vms.Setup(v => v.StopVmAsync(It.IsAny<string>(), It.IsAny<bool>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, bool _, CancellationToken _) => Change(id, "stop", VmStatus.Stopped));
        vms.Setup(v => v.StartVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, CancellationToken _) => Change(id, "start", VmStatus.Running));
        vms.Setup(v => v.DeleteVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, CancellationToken _) =>
            {
                var result = Change(id, "delete", VmStatus.Deleted);
                _vms.RemoveAll(v => v.VmId == id);
                return result;
            });

        var commands = new Mock<ICommandExecutor>();
        commands.Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) =>
            {
                if (command == "qemu-img") _events.Add(string.Join(' ', arguments.Split(' ').Take(2)));
                return new CommandResult { StandardOutput = "shut off\n" };
            });
        var qmp = new Mock<IQmpClient>();
        qmp.Setup(q => q.GetDriveNodeAsync(It.IsAny<string>(), 1, It.IsAny<CancellationToken>())).ReturnsAsync("vdb");
        qmp.Setup(q => q.SendAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<object?>(), It.IsAny<CancellationToken>()))
            .Callback((string _, string execute, object? _, CancellationToken _) => _events.Add(execute))
            .ReturnsAsync(default(System.Text.Json.JsonElement));

        var pipeline = new Mock<IVmDeploymentPipeline>();
        pipeline.Setup(p => p.DeployAsync(It.IsAny<VmSpec>(), It.IsAny<IReadOnlyList<TemplateArtifact>>(),
                It.IsAny<string?>(), It.IsAny<CancellationToken>()))
            .Callback((VmSpec spec, IReadOnlyList<TemplateArtifact> _, string? _, CancellationToken _) =>
            {
                spec.IpAddress = "192.168.122.5";
                _vms.Add(new VmInstance { VmId = spec.Id, Name = spec.Name, Spec = spec, Status = VmStatus.Running });
                _events.Add($"create v{Version(_vms[^1])}");
            })
            .ReturnsAsync(new VmOperationResult { Success = true });

        _systemVms = new SystemVmService(
            vms.Object, _state, commands.Object, Mock.Of<IVmGuestDiagnostics>(), NullLogger<SystemVmService>.Instance);
        _updater = new SystemVmUpdater(
            _state, _systemVms, vms.Object, Mock.Of<IArtifactCacheService>(), Mock.Of<IImageManager>(),
            qmp.Object, commands.Object, Options.Create(new LibvirtVmManagerOptions { VmStoragePath = _dir }),
            NullLogger<SystemVmUpdater>.Instance, new FastTime(VmsDoTheirWork));
        var reality = new RealityProjection(vms.Object, NullLogger<RealityProjection>.Instance);
        _reconciler = new SystemVmReconciler(
            _state, _systemVms,
            new IntentComputation(reality, NullLogger<IntentComputation>.Instance), reality,
            _outstanding, pipeline.Object, vms.Object, _records, _updater, _startupRepair,
            NullLogger<SystemVmReconciler>.Instance);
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
        await RunVersion1("dht");
        Assert.False(await _systemVms.IsUpdateWaitingAsync("dht"));
        Assert.Empty(await _systemVms.GetUpdatesWaitingAsync());

        await Receive("dht", 2);
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(1, Running());
        Assert.True(await _systemVms.IsUpdateWaitingAsync("dht"));

        Assert.Equal(["dht"], await _systemVms.GetUpdatesWaitingAsync());

        _vms.Clear();
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(1, Running());
        Assert.True(await _systemVms.IsUpdateWaitingAsync("dht"));
    }

    [Fact]
    public async Task A_first_version_that_never_worked_does_not_hold_back_its_fix()
    {
        await _state.SaveObligationsAsync([new ObligationDescriptor { Role = "dht", Deps = [] }]);
        await Receive("dht", 1);
        await _reconciler.RunCycleAsync(default);

        await Receive("dht", 2);
        _vms.Clear();
        _outstanding.Clear("dht"); // the time to boot is over
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(2, Running());
    }

    [Theory]
    [InlineData("dht")]
    [InlineData("relay")]
    public async Task The_new_VM_waits_next_to_the_old_one_before_it_takes_over(string role)
    {
        await RunVersion1(role);
        await Update(role);

        Assert.False(_updater.Current.Failed);
        Assert.Equal(["create v2", "stop v1", "delete v1"], _events);
        Assert.Equal(2, Running());

        // It is the one in use now.
        _vms.Clear();
        await _reconciler.RunCycleAsync(default);
        Assert.Equal(2, Running());
    }

    [Fact]
    public async Task The_store_moves_its_data_disk_with_a_snapshot_to_go_back_to()
    {
        await RunVersion1("blockstore");
        await Update("blockstore");

        Assert.False(_updater.Current.Failed);
        Assert.Equal(["stop v1", "snapshot -d", "snapshot -c", "create v2",
            "blockdev-snapshot-delete-internal-sync", "delete v1"], _events);
        Assert.Equal(2, Running());
    }

    [Fact]
    public async Task A_new_VM_that_does_not_start_its_program_never_touches_the_old_one()
    {
        await RunVersion1("relay");
        _broken.Add(2);
        await Update("relay");

        Assert.True(_updater.Current.Failed);
        Assert.Equal(["create v2", "delete v2"], _events);
        Assert.Equal(1, Running());
    }

    [Fact]
    public async Task A_relay_that_fails_its_checks_gives_way_to_the_old_one()
    {
        await RunVersion1("relay");
        _failing.Add(2);
        await Update("relay");

        Assert.True(_updater.Current.Failed);
        Assert.Equal(["create v2", "stop v1", "delete v2", "start v1"], _events);
        Assert.Equal(1, Running());
    }

    [Fact]
    public async Task A_store_that_fails_its_checks_gives_the_old_data_back()
    {
        await RunVersion1("blockstore");
        _failing.Add(2);
        await Update("blockstore");

        Assert.True(_updater.Current.Failed);
        Assert.Equal(["stop v1", "snapshot -d", "snapshot -c", "create v2", "delete v2",
            "snapshot -a", "snapshot -d", "start v1"], _events);
        Assert.Equal(1, Running());
    }

    [Fact]
    public async Task The_first_failure_ends_the_update()
    {
        await RunVersion1("dht");
        await RunVersion1("relay");
        await Receive("relay", 2);
        _failing.Add(2);
        await Update("dht");

        Assert.All(_vms, vm => Assert.Equal(1, Version(vm)));
        Assert.Single(_events, e => e == "create v2");
    }

    [Fact]
    public async Task After_a_restart_in_the_middle_of_an_update_only_the_roles_VM_stays()
    {
        await RunVersion1("relay");
        var old = Assert.Single(_vms);
        _vms.Add(new VmInstance
        {
            VmId = "left-over",
            Spec = new VmSpec
            {
                Id = "left-over", Role = VmRole.Relay,
                Labels = new() { ["system-vm-revision"] = "2", [VmInstance.SetAsideLabel] = "true" },
            },
            Status = VmStatus.Running,
        });
        var restarted = new SystemVmUpdater(
            _state, _systemVms, VmsOf(_vms), null!, null!, Mock.Of<IQmpClient>(), null!,
            Options.Create(new LibvirtVmManagerOptions()), NullLogger<SystemVmUpdater>.Instance);

        await restarted.RunAsync((_, _) => throw new InvalidOperationException("no update was asked for"), default);
        Assert.Same(old, Assert.Single(_vms));
    }

    private static IVmManager VmsOf(List<VmInstance> vms)
    {
        var manager = new Mock<IVmManager>();
        manager.Setup(v => v.GetSetAsideVms()).Returns(() => vms.Where(v => v.IsSetAside).ToList());
        manager.Setup(v => v.DeleteVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .Callback((string id, CancellationToken _) => vms.RemoveAll(v => v.VmId == id))
            .ReturnsAsync(new VmOperationResult { Success = true });
        return manager.Object;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task After_a_start_a_stopped_vm_is_replaced_only_if_the_repair_could_not_start_it(bool repaired)
    {
        await RunVersion1("dht");
        var vm = _vms.Single();
        vm.Status = VmStatus.Stopped;

        await _reconciler.StartAsync(default);
        await Task.Delay(300);
        Assert.Empty(_events);

        if (repaired) vm.Status = VmStatus.Running;
        _startupRepair.Finish();
        await Task.Delay(300);
        await _reconciler.StopAsync(default);

        Assert.Equal(repaired ? [] : ["delete v1"], _events);
    }

    private async Task RunVersion1(string role)
    {
        var duties = (await _state.GetObligationsAsync()).Append(new ObligationDescriptor { Role = role, Deps = [] });
        await _state.SaveObligationsAsync([.. duties]);
        await _state.SaveStateAsync(role, """{"storageQuotaBytes": 10737418240}""", 1);
        await Receive(role, 1);
        await _reconciler.RunCycleAsync(default);
        VmsDoTheirWork();
        await _reconciler.RunCycleAsync(default);
        _events.Clear();
    }

    private async Task Update(string role)
    {
        await Receive(role, 2);
        Assert.True(_updater.Request());
        Assert.False(_updater.Request());
        await _reconciler.RunCycleAsync(default);
        Assert.False(_updater.Current.Running);
    }

    private Task Receive(string role, int revision) => _state.SaveSystemTemplateAsync(
        role, $$"""{"cloudInitContent": "", "revision": {{revision}} }""", revision);

    private static int Version(VmInstance vm) => int.Parse(vm.Spec.Labels!["system-vm-revision"]);

    private int Running()
    {
        var vm = Assert.Single(_vms);
        Assert.False(vm.IsSetAside);
        Assert.Equal(VmStatus.Running, vm.Status);
        return Version(vm);
    }

    private VmOperationResult Change(string id, string what, VmStatus status)
    {
        var vm = _vms.Single(v => v.VmId == id);
        _events.Add($"{what} v{Version(vm)}");
        vm.Status = status;
        return VmOperationResult.Ok(id, status);
    }

    /// <summary>What happens in the VMs while the node waits for them.</summary>
    private void VmsDoTheirWork()
    {
        foreach (var vm in _vms.Where(v => v.Status == VmStatus.Running && !_broken.Contains(Version(v))))
        {
            if (vm.IsSetAside) vm.AskedForIdentity = true;
            else if (!_failing.Contains(Version(vm)))
                vm.Services = [new VmServiceModel { Name = "System", Status = ServiceStatus.Ready }];
        }
    }

    /// <summary>Waiting takes no time, but the clock moves on.</summary>
    private sealed class FastTime(Action onWait) : TimeProvider
    {
        private long _now;
        public override long GetTimestamp() => _now;
        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            _now += dueTime.Ticks;
            onWait();
            return System.CreateTimer(callback, state, TimeSpan.Zero, period);
        }
    }
}
