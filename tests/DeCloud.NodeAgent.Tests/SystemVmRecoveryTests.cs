using DeCloud.NodeAgent.Core.Models.Reality;
using DeCloud.NodeAgent.Core.Models.State;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// A running system VM that fails its checks may only be waiting for a slow disk
/// or restarting, so it gets time to recover before it is deleted.
/// </summary>
public class SystemVmRecoveryTests
{
    private static readonly DateTime T0 = new(2026, 12, 23, 19, 52, 0, DateTimeKind.Utc);
    private static readonly Intent Wanted = new() { WantDeployed = true, DepsMet = true };

    private readonly SystemVmReconciler _reconciler = new(
        null!, null!, null!, null!, null!, null!, null!, null!, null!, null!,
        NullLogger<SystemVmReconciler>.Instance);

    private static RealitySnapshot Vm(Reality state, VmStatus status = VmStatus.Running, string id = "a") =>
        new() { State = state, VmId = id, VmState = status };

    private MatrixAction At(double minutes, RealitySnapshot vm, Intent? intent = null) =>
        SystemVmReconciler.Decide(
            intent ?? Wanted, vm, null,
            _reconciler.TrackFailing("dht", vm, T0.AddMinutes(minutes))).Action;

    [Fact]
    public void A_failing_VM_is_kept_for_10_minutes_and_then_deleted()
    {
        Assert.Equal(MatrixAction.Wait, At(0, Vm(Reality.Unhealthy)));
        Assert.Equal(MatrixAction.Wait, At(10, Vm(Reality.Unhealthy)));
        Assert.Equal(MatrixAction.IssueDelete, At(10.5, Vm(Reality.Unhealthy)));
    }

    [Fact]
    public void Recovering_starts_the_time_again()
    {
        At(0, Vm(Reality.Unhealthy));
        Assert.Equal(MatrixAction.Wait, At(8, Vm(Reality.Healthy)));
        Assert.Equal(MatrixAction.Wait, At(15, Vm(Reality.Unhealthy)));
        Assert.Equal(MatrixAction.IssueDelete, At(25.5, Vm(Reality.Unhealthy)));
    }

    [Fact]
    public void A_replacement_does_not_inherit_the_time_of_its_predecessor()
    {
        At(0, Vm(Reality.Unhealthy));
        Assert.Equal(MatrixAction.Wait, At(15, Vm(Reality.Unhealthy, id: "b")));
    }

    [Theory]
    [InlineData(VmStatus.Stopped)]
    [InlineData(VmStatus.Error)]
    public void A_VM_that_is_not_running_is_deleted_at_once(VmStatus status) =>
        Assert.Equal(MatrixAction.IssueDelete, At(0, Vm(Reality.Unhealthy, status)));

    [Fact]
    public void A_VM_that_is_no_longer_wanted_is_deleted_at_once() =>
        Assert.Equal(MatrixAction.IssueDelete,
            At(0, Vm(Reality.Unhealthy), new Intent { WantDeployed = false, DepsMet = true }));
}
