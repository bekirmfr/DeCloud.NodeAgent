using System.Text.Json;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.Shared.Contracts;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// How much all VMs together may get and send: what this node learned (<see cref="LearnedLimit"/>).
/// It starts with what it knew before a restart, or with the orchestrator's speed test. That one is
/// measured to one server, maybe far away, and only for the line of that moment.
/// </summary>
public sealed class LineSpeed
{
    /// <summary>The line can only be shared here if the queue is here and not at the provider, so all together get a little less than it has.</summary>
    private const double Usable = 0.95;

    private readonly object _lock = new();
    private readonly string _file;
    private readonly ILogger<LineSpeed> _logger;
    private readonly LineLearner _learner;
    private (long?, long?) _tested;
    private Saved? _saved;

    private sealed record Saved(long? DownloadBitsPerSecond, long? UploadBitsPerSecond, double? UsualPing);

    public LineSpeed(IOptions<LibvirtVmManagerOptions> options, ILogger<LineSpeed> logger)
    {
        _file = Path.Combine(options.Value.VmStoragePath, "line-speed.json");
        _logger = logger;
        _saved = Load();
        _learner = new LineLearner(_saved?.DownloadBitsPerSecond ?? LearnedLimit.Unknown, _saved?.UploadBitsPerSecond ?? LearnedLimit.Unknown, _saved?.UsualPing);
    }

    internal (long Down, long Up) Limits
    {
        get { lock (_lock) return (_learner.Down.Limit, _learner.Up.Limit); }
    }

    /// <summary>For the node's owner; null in a direction that nobody knows yet.</summary>
    public LearnedSpeed Now
    {
        get
        {
            long down, up;
            lock (_lock) (down, up) = (_learner.Down.Proven, _learner.Up.Proven);
            return new(down == LearnedLimit.Unknown ? null : down, up == LearnedLimit.Unknown ? null : up);
        }
    }

    /// <summary>The orchestrator's result. Each counts once: what was learned after it is newer.</summary>
    internal void Tested(NodeNetwork network)
    {
        lock (_lock)
        {
            var result = (network.DownloadBitsPerSecond, network.UploadBitsPerSecond);
            if (result == _tested) return;
            _tested = result;
            if (network.DownloadBitsPerSecond is > 0 and var down) _learner.Down.AtLeast((long)(down * Usable));
            if (network.UploadBitsPerSecond is > 0 and var up) _learner.Up.AtLeast((long)(up * Usable));
        }
    }

    /// <summary>So fast something came in just now.</summary>
    public void Downloaded(long bitsPerSecond)
    {
        lock (_lock) _learner.Down.AtLeast((long)(bitsPerSecond * Usable));
        Save();
    }

    /// <summary>Once a second while there are VMs.</summary>
    internal void Next(double down, double up, double? ping)
    {
        lock (_lock) _learner.Next(down, up, ping);
    }

    /// <summary>Not for every small step.</summary>
    internal void Save()
    {
        double? ping;
        lock (_lock) ping = _learner.UsualPing;
        var now = new Saved(Now.DownloadBitsPerSecond, Now.UploadBitsPerSecond, ping);
        if (Near(now.DownloadBitsPerSecond, _saved?.DownloadBitsPerSecond) && Near(now.UploadBitsPerSecond, _saved?.UploadBitsPerSecond)
            && (ping == _saved?.UsualPing || Math.Abs(ping - _saved?.UsualPing ?? 1000) < 5)) return;
        try
        {
            File.WriteAllText(_file, JsonSerializer.Serialize(now));
            _saved = now;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            _logger.LogWarning("The learned speed of the line could not be saved: {Problem}", ex.Message);
        }

        static bool Near(long? a, long? b) => a == b || a is { } x && b is { } y && Math.Abs(x - y) < y / 10;
    }

    private Saved? Load()
    {
        try
        {
            return File.Exists(_file) ? JsonSerializer.Deserialize<Saved>(File.ReadAllText(_file)) : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            _logger.LogWarning("The learned speed of the line could not be read: {Problem}", ex.Message);
            return null;
        }
    }
}
