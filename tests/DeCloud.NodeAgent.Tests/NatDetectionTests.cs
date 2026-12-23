using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// NAT detection compares the node's public IP with its own addresses. The public
/// IP is the operator's setting when there is one, otherwise ipify's answer.
/// </summary>
public class NatDetectionTests
{
    private const string OwnAddresses = "198.51.100.21 172.17.0.1";

    private static (ResourceDiscoveryService discovery, Mock<ICommandExecutor> executor) Build(
        string? configuredPublicIp, string ipifyAnswer = "203.0.113.9")
    {
        var executor = new Mock<ICommandExecutor>();
        executor.Setup(e => e.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 1 });
        executor.Setup(e => e.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 1 });
        executor.Setup(e => e.ExecuteAsync("hostname", "-I", It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 0, StandardOutput = OwnAddresses });
        executor.Setup(e => e.ExecuteAsync("curl", It.Is<string>(a => a.Contains("api.ipify.org")), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 0, StandardOutput = ipifyAnswer });

        var metadata = new Mock<INodeMetadataService>();
        metadata.SetupGet(m => m.ConfiguredPublicIp).Returns(configuredPublicIp);

        var discovery = new ResourceDiscoveryService(
            executor.Object,
            Mock.Of<INodeStateService>(),
            metadata.Object,
            vmRepository: null!,   // not used by network discovery
            NullLogger<ResourceDiscoveryService>.Instance,
            Mock.Of<ICpuBenchmarkService>());
        return (discovery, executor);
    }

    private static void IpifyAsked(Mock<ICommandExecutor> executor, Times times) =>
        executor.Verify(e => e.ExecuteAsync("curl", It.Is<string>(a => a.Contains("api.ipify.org")), It.IsAny<CancellationToken>()), times);

    [Fact]
    public async Task A_configured_public_ip_that_is_the_nodes_own_means_no_nat()
    {
        var (discovery, executor) = Build(configuredPublicIp: "198.51.100.21");

        var info = await discovery.GetNetworkInfoAsync();

        Assert.Equal("198.51.100.21", info.PublicIp);
        Assert.Equal(NatType.None, info.NatType);
        IpifyAsked(executor, Times.Never());
    }

    [Fact]
    public async Task A_configured_public_ip_that_is_not_the_nodes_own_means_behind_nat()
    {
        // A node behind a carrier NAT: the operator sets the NAT box's address.
        var (discovery, executor) = Build(configuredPublicIp: "198.51.100.30", ipifyAnswer: "198.51.100.21");

        var info = await discovery.GetNetworkInfoAsync();

        Assert.Equal("198.51.100.30", info.PublicIp);
        Assert.Equal(NatType.Unknown, info.NatType);
        IpifyAsked(executor, Times.Never());
    }

    [Fact]
    public async Task Without_a_setting_ipify_decides_as_before()
    {
        var (discovery, executor) = Build(configuredPublicIp: null, ipifyAnswer: "198.51.100.21");

        var info = await discovery.GetNetworkInfoAsync();

        Assert.Equal("198.51.100.21", info.PublicIp);
        Assert.Equal(NatType.None, info.NatType);
        IpifyAsked(executor, Times.Once());
    }
}
