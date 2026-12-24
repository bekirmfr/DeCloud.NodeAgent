namespace DeCloud.NodeAgent.Infrastructure.Libvirt;

/// <summary>
/// A copy round of one VM. While it runs, the VM writes to an overlay instead of its disk;
/// a VM that is shut down before the overlay is merged loses those writes.
/// </summary>
public sealed class CopyRound(string vmId, CancellationToken agentStopping) : IDisposable
{
    private readonly CancellationTokenSource _stop = CancellationTokenSource.CreateLinkedTokenSource(agentStopping);
    private readonly TaskCompletionSource _over = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public string VmId => vmId;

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
