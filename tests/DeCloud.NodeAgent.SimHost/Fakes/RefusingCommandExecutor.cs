using DeCloud.NodeAgent.Core.Interfaces;

namespace DeCloud.NodeAgent.SimHost.Fakes;

/// <summary>
/// Safety net: a simulated node must never run commands on the machine hosting it.
/// Every shell command is refused (exit code 127) and logged as a warning naming
/// the caller's command, so a host-touching code path that the simulation did not
/// replace shows up in the logs instead of changing the container or the host.
/// </summary>
public sealed class RefusingCommandExecutor : ICommandExecutor
{
    private readonly ILogger<RefusingCommandExecutor> _logger;

    public RefusingCommandExecutor(ILogger<RefusingCommandExecutor> logger) => _logger = logger;

    public Task<CommandResult> ExecuteAsync(string command, string arguments, CancellationToken ct = default)
        => ExecuteAsync(command, arguments, TimeSpan.Zero, ct);

    public Task<CommandResult> ExecuteAsync(string command, string arguments, TimeSpan timeout, CancellationToken ct = default)
    {
        _logger.LogWarning("Sim: refused host command: {Command} {Arguments}", command, arguments);
        return Task.FromResult(new CommandResult
        {
            ExitCode = 127,
            StandardError = $"simulated node: host command '{command}' is not available",
        });
    }
}
