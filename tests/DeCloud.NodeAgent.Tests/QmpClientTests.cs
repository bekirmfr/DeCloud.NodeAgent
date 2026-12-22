using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class QmpClientTests
{
    /// <summary>
    /// The disk's node name is chosen by libvirt and can differ between hosts.
    /// The overlay must be merged into the node the snapshot was taken from.
    /// </summary>
    [Fact]
    public async Task DeleteSnapshotNode_MergesIntoTheNodeTheSnapshotCameFrom()
    {
        var sent = new List<string>();
        var executor = new Mock<ICommandExecutor>();
        executor
            .Setup(e => e.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .Callback<string, string, TimeSpan, CancellationToken>((_, args, _, _) => sent.Add(args))
            .ReturnsAsync((string _, string args, TimeSpan _, CancellationToken _) => new CommandResult
            {
                StandardOutput = args.Contains("query-block-jobs") ? "{\"return\":[]}" : "{\"return\":{}}"
            });
        var client = new QmpClient(executor.Object, NullLogger<QmpClient>.Instance);

        await client.DeleteSnapshotNodeAsync(
            "aac16611-0000-0000-0000-000000000000", "libvirt-7-format", "ls-ov-aac16611",
            Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()));

        var commit = Assert.Single(sent, a => a.Contains("block-commit"));
        Assert.Contains("\\\"base-node\\\":\\\"libvirt-7-format\\\"", commit);
    }
}
