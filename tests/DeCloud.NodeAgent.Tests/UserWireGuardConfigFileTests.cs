using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Network.UserNetwork;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// A user network's WireGuard config holds its private key. wg setconf reads it
/// from a short-lived file in the WireGuard directory (the only place Ubuntu's
/// AppArmor profile for wg allows), readable by root only, deleted afterwards.
/// </summary>
public class UserWireGuardConfigFileTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "wg-test-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public async Task Setconf_reads_an_owner_only_file_in_the_wireguard_directory_that_is_then_deleted()
    {
        if (OperatingSystem.IsWindows()) return; // Unix file modes

        string? path = null, content = null;
        UnixFileMode mode = default;
        var executor = new Mock<ICommandExecutor>();
        executor.Setup(e => e.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { ExitCode = 0, StandardOutput = "key=" });
        executor.Setup(e => e.ExecuteAsync("wg", It.Is<string>(a => a.StartsWith("setconf ")), It.IsAny<CancellationToken>()))
            .Callback<string, string, CancellationToken>((_, args, _) =>
            {
                path = args.Split(' ')[2];
                content = File.ReadAllText(path);
                mode = File.GetUnixFileMode(path);
            })
            .ReturnsAsync(new CommandResult { ExitCode = 0 });

        var manager = new UserWireGuardManager(executor.Object, NullLogger<UserWireGuardManager>.Instance, _dir);
        var network = await manager.EnsureUserNetworkAsync("0x6ed1B551991069903101eB55062aFc947B3aa6f1");

        Assert.NotNull(path);
        Assert.Equal(_dir, Path.GetDirectoryName(path));
        Assert.Contains($"PrivateKey = {network.PrivateKey}", content);
        Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, mode);
        Assert.False(File.Exists(path), "the config file with the private key was left behind");
    }
}
