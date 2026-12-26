using System.Globalization;
using System.Text.RegularExpressions;
using DeCloud.NodeAgent.Core.Interfaces;
using Microsoft.Extensions.Logging;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Measures the speed of one CPU core with sysbench. The score decides the node's
/// compute points and tiers, so it is measured or there is none: no estimate and
/// no second method on another scale.
/// </summary>
public interface ICpuBenchmarkService
{
    /// <exception cref="BenchmarkFailedException">sysbench is missing, failed, or gave no result.</exception>
    Task<BenchmarkResult> RunBenchmarkAsync(CancellationToken ct = default);
}

public class BenchmarkFailedException : Exception
{
    public BenchmarkFailedException(string message) : base(message) { }
}

public class CpuBenchmarkService : ICpuBenchmarkService
{
    /// <summary>
    /// The middle of three short runs: one run disturbed by other work on the
    /// machine then doesn't decide the score.
    /// </summary>
    private const int Runs = 3;
    private const int SecondsPerRun = 5;

    private readonly ICommandExecutor _executor;
    private readonly ILogger<CpuBenchmarkService> _logger;

    public CpuBenchmarkService(
        ICommandExecutor executor,
        ILogger<CpuBenchmarkService> logger)
    {
        _executor = executor;
        _logger = logger;
    }

    public async Task<BenchmarkResult> RunBenchmarkAsync(CancellationToken ct = default)
    {
        _logger.LogInformation("Starting CPU benchmark ({Runs} runs of {Seconds} s)...", Runs, SecondsPerRun);

        var results = new List<double>();
        for (var i = 0; i < Runs; i++)
            results.Add(await RunSysbenchAsync(ct));

        var eventsPerSecond = results.Order().ElementAt(Runs / 2);

        // Normalize to our scoring scale
        // Baseline: ~200 events/sec = 1000 score
        // Formula: score = events_per_sec × 5
        // Examples:
        //   - 200 events/sec → 1000 (Burstable baseline)
        //   - 300 events/sec → 1500 (Balanced tier)
        //   - 500 events/sec → 2500 (Standard tier)
        //   - 800 events/sec → 4000 (Guaranteed tier)
        var result = new BenchmarkResult
        {
            Score = (int)(eventsPerSecond * 5),
            Method = "sysbench",
            Details = "events/sec: " + string.Join(", ",
                results.Select(r => r.ToString("F2", CultureInfo.InvariantCulture)))
        };
        _logger.LogInformation("✓ CPU benchmark completed: score {Score} ({Details})", result.Score, result.Details);
        return result;
    }

    /// <summary>One single-threaded run; returns events per second.</summary>
    private async Task<double> RunSysbenchAsync(CancellationToken ct)
    {
        var result = await _executor.ExecuteAsync(
            "sysbench",
            $"cpu --cpu-max-prime=20000 --threads=1 --time={SecondsPerRun} run",
            ct);

        if (!result.Success)
            throw new BenchmarkFailedException($"sysbench failed or is not installed: {result.StandardError}");

        // sysbench always writes a point, whatever the host's language.
        var match = Regex.Match(result.StandardOutput, @"events per second:\s+([\d.]+)");
        if (!match.Success ||
            !double.TryParse(match.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out var eventsPerSecond) ||
            eventsPerSecond <= 0)
            throw new BenchmarkFailedException("sysbench gave no result");

        return eventsPerSecond;
    }
}

/// <summary>
/// Benchmark result with normalized score
/// </summary>
public class BenchmarkResult
{
    /// <summary>
    /// Normalized benchmark score
    /// 1000 = Burstable baseline
    /// 1500 = Balanced tier minimum
    /// 2500 = Standard tier minimum
    /// 4000 = Guaranteed tier minimum
    /// </summary>
    public int Score { get; set; }

    public string Method { get; set; } = string.Empty;

    /// <summary>Human-readable details: every run's result.</summary>
    public string Details { get; set; } = string.Empty;
}
