using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Which running VMs the node resets because they are silent.</summary>
public sealed class VmHealthTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("health-").FullName;

    public void Dispose() => Directory.Delete(_folder, true);

    [Theory]
    [InlineData(600, 20, false)]  // was off, or hung and went back to a snapshot, and boots now
    [InlineData(600, 600, true)]  // hangs
    [InlineData(10, 600, false)]  // answers
    public async Task A_vm_is_reset_when_it_is_silent_for_long_since_its_start(int silent, int started, bool reset)
    {
        var vm = new VmInstance
        {
            VmId = "vm", Status = VmStatus.Running, Spec = new VmSpec { Id = "vm" },
            LastHeartbeat = DateTime.UtcNow.AddSeconds(-silent), StartedAt = DateTime.UtcNow.AddSeconds(-started),
            Services = [new VmServiceModel { Name = "System", Status = ServiceStatus.Ready }],
        };
        Assert.True(vm.IsFullyReady);
        var vms = new Mock<IVmManager>();
        vms.Setup(m => m.GetAllVms(null, null)).Returns([vm]);
        vms.Setup(m => m.RestartVmAsync("vm", true, It.IsAny<CancellationToken>())).ReturnsAsync(VmOperationResult.Ok("vm", VmStatus.Running));
        var nat = new Mock<INatRuleManager>();
        nat.Setup(n => n.GetExistingRulesAsync(It.IsAny<CancellationToken>())).ReturnsAsync([]);
        using var store = new VmRepository(Path.Combine(_folder, "vms.db"), NullLogger<VmRepository>.Instance);
        using var health = new VmHealthService(vms.Object, store, nat.Object, Mock.Of<IOrchestratorClient>(), NullLogger<VmHealthService>.Instance);

        await health.StartAsync(default);
        for (var i = 0; i < 50 && (i < 5 || (reset && vms.Invocations.All(c => c.Method.Name != "RestartVmAsync"))); i++) await Task.Delay(100);
        await health.StopAsync(default);

        vms.Verify(m => m.RestartVmAsync("vm", true, It.IsAny<CancellationToken>()), reset ? Times.Once() : Times.Never());
    }
}
