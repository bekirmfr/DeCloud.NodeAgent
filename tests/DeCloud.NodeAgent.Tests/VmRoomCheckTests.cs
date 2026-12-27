using DeCloud.NodeAgent.Services;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class VmRoomCheckTests
{
    private const long Gb = 1L << 30;
    private const long Margin = 256L << 20;

    [Fact]
    public void AVmThatJustFitsIsAccepted() =>
        Assert.Null(VmRoomCheck.Refuse(2 * Gb + Margin, 20 * Gb, 2 * Gb, 20 * Gb, Margin));

    [Fact]
    public void TooLittleMemoryIsRefusedWithTheNumbers() =>
        Assert.Equal("Not enough free memory on this node: 1.2 GB free, 2.3 GB needed",
            VmRoomCheck.Refuse((long)(1.2 * Gb), 100 * Gb, 2 * Gb, 20 * Gb, Margin));

    [Fact]
    public void TheMarginCounts() =>
        Assert.NotNull(VmRoomCheck.Refuse(2 * Gb + Margin - 1, 20 * Gb, 2 * Gb, 20 * Gb, Margin));

    [Fact]
    public void TooLittleDiskIsRefusedWithTheNumbers() =>
        Assert.Equal("Not enough free disk space on this node: 19.0 GB free, 20.0 GB needed",
            VmRoomCheck.Refuse(8 * Gb, 19 * Gb, 2 * Gb, 20 * Gb, Margin));

    [Fact]
    public void MemoryThatCouldNotBeReadIsNotTakenAsFree() =>
        Assert.NotNull(VmRoomCheck.Refuse(0, 100 * Gb, 2 * Gb, 20 * Gb, Margin));
}
