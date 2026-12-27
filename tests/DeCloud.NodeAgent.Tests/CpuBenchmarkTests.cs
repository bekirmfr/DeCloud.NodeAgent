using System.Globalization;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class CpuBenchmarkTests
{
    [Fact]
    public async Task OneDisturbedRunDoesNotDecideTheScore() =>
        Assert.Equal(1300, (await Benchmark("260.00", "120.10", "261.00").RunBenchmarkAsync()).Score);

    [Fact]
    public async Task TheScoreIsTheSameInEveryLanguage()
    {
        var before = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("tr-TR");
            Assert.Equal(1297, (await Benchmark("259.55", "259.55", "259.55").RunBenchmarkAsync()).Score);
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }
    }

    [Theory]
    [InlineData(null)]   // sysbench missing or failed
    [InlineData("")]     // no result line
    public async Task WithoutAMeasurementThereIsNoScore(string? result) =>
        await Assert.ThrowsAsync<BenchmarkFailedException>(
            () => Benchmark("260.00", result, "260.00").RunBenchmarkAsync());

    /// <summary>sysbench answering each run in turn; null = the command fails.</summary>
    private static CpuBenchmarkService Benchmark(params string?[] eventsPerSecond)
    {
        var answers = new Queue<string?>(eventsPerSecond);
        var executor = new Mock<ICommandExecutor>();
        executor.Setup(e => e.ExecuteAsync("sysbench", It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(() => answers.Dequeue() is { } answer
                ? new CommandResult
                {
                    ExitCode = 0,
                    StandardOutput = answer == "" ? "sysbench 1.0.20" : $"CPU speed:\n    events per second:   {answer}\n",
                }
                : new CommandResult { ExitCode = 127, StandardError = "sysbench: not found" });
        return new CpuBenchmarkService(executor.Object, NullLogger<CpuBenchmarkService>.Instance);
    }
}
