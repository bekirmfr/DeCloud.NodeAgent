namespace DeCloud.NodeAgent.Infrastructure.Services.SystemVm;

/// <summary>
/// The first thing a node does for its system VMs after a start: <see cref="SystemVmWatchdogService"/>
/// repairs the VM network and starts the VMs that are off. Until then a stopped VM
/// says nothing about the VM itself, so <see cref="SystemVmReconciler"/> waits for it.
/// </summary>
public sealed class StartupRepair
{
    private readonly TaskCompletionSource _done = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public Task Done => _done.Task;

    public void Finish() => _done.TrySetResult();
}
