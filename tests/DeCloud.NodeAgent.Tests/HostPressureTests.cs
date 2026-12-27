using DeCloud.NodeAgent.Infrastructure.Services;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class HostPressureTests
{
    [Fact]
    public void ReadsTheLastMinuteAndLeavesItOutWhereTheKernelHasNone()
    {
        var dir = Directory.CreateTempSubdirectory("pressure-").FullName;
        try
        {
            Assert.Null(HostPressureReader.Read(dir));

            // Older kernels have no "full" line for the CPU.
            File.WriteAllText(Path.Combine(dir, "cpu"), "some avg10=1.00 avg60=2.50 avg300=3.00 total=1\n");
            File.WriteAllText(Path.Combine(dir, "memory"),
                "some avg10=1.00 avg60=4.25 avg300=3.00 total=1\nfull avg10=1.00 avg60=3.75 avg300=3.00 total=1\n");
            File.WriteAllText(Path.Combine(dir, "io"),
                "some avg10=1.00 avg60=80.10 avg300=3.00 total=1\nfull avg10=1.00 avg60=75.00 avg300=3.00 total=1\n");

            var pressure = HostPressureReader.Read(dir)!;
            Assert.Equal((2.5, 4.25, 3.75, 80.1, 75.0),
                (pressure.CpuSome, pressure.MemorySome, pressure.MemoryFull, pressure.IoSome, pressure.IoFull));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
