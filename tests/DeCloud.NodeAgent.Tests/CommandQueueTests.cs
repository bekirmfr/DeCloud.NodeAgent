using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Services;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class CommandQueueTests
{
    private static readonly TimeSpan Long = TimeSpan.FromMinutes(5);
    private static readonly TimeSpan Soon = TimeSpan.FromSeconds(10);

    [Fact]
    public async Task ACommandEndsTheWaitAtOnce()
    {
        var queue = new CommandQueue();
        var wait = queue.WaitAsync(Long, CancellationToken.None);
        Assert.False(wait.IsCompleted);

        queue.Enqueue(new PendingCommand { CommandId = "a" });

        await wait.WaitAsync(Soon);
        Assert.True(queue.TryDequeue(out var command));
        Assert.Equal("a", command.CommandId);
        Assert.False(queue.TryDequeue(out _));
    }

    [Fact]
    public async Task ACommandThatCameBeforeTheWaitIsNotMissed()
    {
        var queue = new CommandQueue();
        queue.Enqueue(new PendingCommand { CommandId = "a" });

        await queue.WaitAsync(Long, CancellationToken.None).WaitAsync(Soon);
        Assert.Equal(1, queue.Count);
    }

    [Fact]
    public async Task WithoutACommandTheWaitEndsAfterTheTimeout() =>
        await new CommandQueue().WaitAsync(TimeSpan.FromMilliseconds(50), CancellationToken.None).WaitAsync(Soon);

    [Fact]
    public async Task StoppingTheAgentStopsTheWait()
    {
        using var stop = new CancellationTokenSource();
        var wait = new CommandQueue().WaitAsync(Long, stop.Token);
        stop.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => wait.WaitAsync(Soon));
    }
}
