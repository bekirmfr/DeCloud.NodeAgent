using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>A restart counts as done only once the VM has really booted again.</summary>
public sealed class RestartWatchTests
{
    private readonly Mock<IVmManager> _vms = new();

    private Task<string?> WaitAsync(string? before, int milliseconds = 5000) => RestartWatch.WaitAsync(
        _vms.Object, "vm", before, TimeSpan.FromMilliseconds(milliseconds), TimeSpan.FromMilliseconds(5), default);

    [Fact]
    public async Task It_is_done_when_the_boot_id_changes()
    {
        // Still shutting down, then no answer, then up again.
        _vms.SetupSequence(v => v.GetBootIdAsync("vm", It.IsAny<CancellationToken>()))
            .ReturnsAsync("first").ReturnsAsync((string?)null).ReturnsAsync((string?)null).ReturnsAsync("second");
        Assert.Equal(RestartWatch.Booted, await WaitAsync("first"));
        _vms.Verify(v => v.GetBootIdAsync("vm", It.IsAny<CancellationToken>()), Times.Exactly(4));
    }

    [Theory]
    [InlineData("first")] // the VM ignored the request
    [InlineData(null)]    // it went down and never came back
    public async Task A_vm_that_does_not_boot_again_was_not_restarted(string? answer)
    {
        _vms.Setup(v => v.GetBootIdAsync("vm", It.IsAny<CancellationToken>())).ReturnsAsync(answer);
        await Assert.ThrowsAsync<InvalidOperationException>(() => WaitAsync("first", 50));
    }

    [Fact]
    public async Task Without_an_id_to_compare_with_it_claims_nothing()
    {
        Assert.Null(await WaitAsync(before: null));
        _vms.VerifyNoOtherCalls();
    }

    [Fact]
    public void The_node_answers_before_the_orchestrator_gives_up() =>
        Assert.True(RestartWatch.Limit < TimeSpan.FromMinutes(5));
}
