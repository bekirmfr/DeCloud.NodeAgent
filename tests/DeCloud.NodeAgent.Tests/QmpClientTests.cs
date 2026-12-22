using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class QmpClientTests
{
    /// <summary>
    /// query-block answers taken from QEMU 8.2.2 with the block devices libvirt sets up.
    /// A deployed disk sits on a base image (depth 1); a disk rebuilt from its blocks
    /// stands alone (depth 0). Both must be found, or the VM is never copied.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public async Task GetPrimaryDriveNode_FindsDeployedAndRebuiltDisks(int backingDepth)
    {
        var answer = $$$"""
            {"return":[
              {"device":"sd0","type":"unknown"},
              {"device":"","qdev":"sata0-0-0","inserted":{"node-name":"libvirt-1-format","ro":true,"drv":"raw","backing_file_depth":0}},
              {"device":"","qdev":"/machine/peripheral/virtio-disk0/virtio-backend","inserted":{"node-name":"libvirt-2-format","ro":false,"drv":"qcow2","backing_file_depth":{{{backingDepth}}}}}
            ]}
            """;
        var executor = new Mock<ICommandExecutor>();
        executor
            .Setup(e => e.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { StandardOutput = answer });
        var client = new QmpClient(executor.Object, NullLogger<QmpClient>.Instance);

        Assert.Equal("libvirt-2-format", await client.GetPrimaryDriveNodeAsync("aac16611-0000-0000-0000-000000000000"));
    }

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
