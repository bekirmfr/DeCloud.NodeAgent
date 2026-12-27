using System.Globalization;
using DeCloud.Shared.Contracts;

namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// Reads Linux pressure stall information: how much of the last minute programs on
/// this host spent waiting for CPU, memory or disk. The kernel keeps the averages;
/// nothing is measured here.
/// </summary>
public static class HostPressureReader
{
    /// <summary>Null when the kernel doesn't offer it (built without PSI, or not Linux).</summary>
    public static HostPressure? Read(string directory = "/proc/pressure")
    {
        try
        {
            var cpu = File.ReadAllText(Path.Combine(directory, "cpu"));
            var memory = File.ReadAllText(Path.Combine(directory, "memory"));
            var io = File.ReadAllText(Path.Combine(directory, "io"));
            return new HostPressure
            {
                CpuSome = Average(cpu, "some"),
                MemorySome = Average(memory, "some"),
                MemoryFull = Average(memory, "full"),
                IoSome = Average(io, "some"),
                IoFull = Average(io, "full"),
            };
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FormatException)
        {
            return null;
        }
    }

    /// <summary>avg60 of a line like "some avg10=0.00 avg60=1.25 avg300=0.40 total=123".</summary>
    private static double Average(string text, string kind)
    {
        var line = text.Split('\n').FirstOrDefault(l => l.StartsWith(kind + " ", StringComparison.Ordinal))
            ?? throw new FormatException($"no '{kind}' line");
        var field = line.Split(' ').FirstOrDefault(f => f.StartsWith("avg60=", StringComparison.Ordinal))
            ?? throw new FormatException("no avg60");
        return double.Parse(field["avg60=".Length..], CultureInfo.InvariantCulture);
    }
}
