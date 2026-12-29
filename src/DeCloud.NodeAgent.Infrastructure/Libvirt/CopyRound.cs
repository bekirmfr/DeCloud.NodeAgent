namespace DeCloud.NodeAgent.Infrastructure.Libvirt;

/// <summary>
/// A round in which one VM's disk is read, for its copies or for an export. While it runs, the
/// VM writes to an overlay instead of its disk; one that is shut down before the overlay is
/// merged loses those writes.
/// </summary>
public sealed class CopyRound(CancellationToken agentStopping) : IDisposable
{
    private readonly CancellationTokenSource _stop = CancellationTokenSource.CreateLinkedTokenSource(agentStopping);
    private readonly TaskCompletionSource _over = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>Completes when the overlay is merged.</summary>
    public Task Over => _over.Task;

    /// <summary>Cancelled when the round has to end early.</summary>
    public CancellationToken Token => _stop.Token;

    /// <summary>Asks the round to end early and returns once the overlay is merged.</summary>
    public async Task EndAsync(CancellationToken ct)
    {
        try { await _stop.CancelAsync(); }
        catch (ObjectDisposedException) { } // it has just ended by itself
        await _over.Task.WaitAsync(ct);
    }

    public void Dispose()
    {
        _stop.Dispose();
        _over.TrySetResult();
    }
}
