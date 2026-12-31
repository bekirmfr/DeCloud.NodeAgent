using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using System.Text.Json;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>A VM gets its key for the shared card once, at its first boot. So the node keeps it as long as the VM exists.</summary>
public sealed class GpuKeyTests : IDisposable
{
    private const string Keys = "aa vm-1 0 0\nbb vm-2 0 0\n";
    private readonly DirectoryInfo _folder = Directory.CreateTempSubdirectory();
    private readonly GpuProxyService _gpu;

    public GpuKeyTests()
    {
        _gpu = new GpuProxyService(Mock.Of<ICommandExecutor>(), Mock.Of<IResourceDiscoveryService>(), NullLogger<GpuProxyService>.Instance)
        {
            TokenFile = Path.Combine(_folder.FullName, "tokens")
        };
        File.WriteAllText(_gpu.TokenFile, Keys);
    }

    public void Dispose() => _folder.Delete(true);

    [Fact]
    public async Task A_stopped_vm_keeps_its_key()
    {
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetVmAsync("vm-1", It.IsAny<CancellationToken>()))
            .ReturnsAsync(new VmInstance { VmId = "vm-1", Spec = SharedCard("vm-1", "aa") });
        vms.Setup(v => v.StopVmAsync("vm-1", It.IsAny<bool>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(VmOperationResult.Ok("vm-1", VmStatus.Stopping));
        var node = new Mock<INodeStateService>();
        node.Setup(n => n.IsFullyInitialized).Returns(true);
        var processor = new CommandProcessorService(
            Mock.Of<IOrchestratorClient>(), new CommandQueue(), vms.Object, _gpu, null!, null!,
            null!, null!, node.Object, null!, null!, null!, null!, null!,
            Options.Create(new CommandProcessorOptions()), Options.Create(new LibvirtVmManagerOptions()),
            NullLogger<CommandProcessorService>.Instance);

        await processor.ProcessCommandAsync(new PendingCommand
        {
            CommandId = "1", Type = NodeCommandType.StopVm, Payload = JsonSerializer.Serialize(new { vmId = "vm-1" }),
        }, [], default);

        vms.Verify(v => v.StopVmAsync("vm-1", false, It.IsAny<CancellationToken>()), Times.Once);
        Assert.Equal(Keys, File.ReadAllText(_gpu.TokenFile));
    }

    [Theory]
    [InlineData("aa")]
    [InlineData(null)] // the agent was restarted, and doesn't know the key any more
    public async Task A_deleted_vm_loses_its_key_and_no_other_does(string? known)
    {
        await _gpu.CleanupGpuProxySessionAsync(SharedCard("vm-1", known), removeToken: true, default);
        Assert.Equal("bb vm-2 0 0\n", File.ReadAllText(_gpu.TokenFile));
    }

    private static VmSpec SharedCard(string id, string? key) => new() { Id = id, GpuMode = GpuMode.Proxied, GpuProxyToken = key };
}
