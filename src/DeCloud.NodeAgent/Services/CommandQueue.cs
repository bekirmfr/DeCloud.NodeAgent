using System.Threading.Channels;
using DeCloud.NodeAgent.Core.Interfaces;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Commands from the orchestrator waiting to be carried out, whether pushed or
/// received with a heartbeat. A new command ends <see cref="WaitAsync"/> at once.
/// </summary>
public class CommandQueue
{
    private readonly Channel<PendingCommand> _commands = Channel.CreateUnbounded<PendingCommand>();

    public int Count => _commands.Reader.Count;

    public void Enqueue(PendingCommand command) => _commands.Writer.TryWrite(command);

    public bool TryDequeue(out PendingCommand command) => _commands.Reader.TryRead(out command!);

    /// <summary>
    /// Returns as soon as a command is waiting, or after <paramref name="timeout"/>.
    /// </summary>
    public async Task WaitAsync(TimeSpan timeout, CancellationToken ct)
    {
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(ct);
        limit.CancelAfter(timeout);
        try
        {
            await _commands.Reader.WaitToReadAsync(limit.Token);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            // Nothing came within the timeout.
        }
    }
}
