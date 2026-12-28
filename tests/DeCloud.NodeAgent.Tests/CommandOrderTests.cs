using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using System.Collections.Concurrent;
using System.Text.Json;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Creating a VM can take hours on a slow line. What waits for it, and what doesn't?</summary>
public sealed class CommandOrderTests
{
    private const long Gb = 1L << 30;
    private readonly TaskCompletionSource<VmOperationResult> _creation = new();
    private readonly ConcurrentQueue<string> _done = new();
    private readonly ConcurrentDictionary<string, (bool Success, string? Error)> _answers = new();
    private readonly HashSet<string> _seen = [];
    private readonly CommandProcessorService _processor;

    public CommandOrderTests()
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator
            .Setup(o => o.AcknowledgeCommandAsync(It.IsAny<string>(), It.IsAny<bool>(), It.IsAny<string?>(), It.IsAny<string?>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, bool success, string? error, string? _, CancellationToken _) =>
            {
                _answers[id] = (success, error);
                return true;
            });
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(null, null)).Returns([]);
        vms.Setup(v => v.StartVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, CancellationToken _) => Done("start", id));
        vms.Setup(v => v.DeleteVmAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string id, CancellationToken _) => Done("delete", id));
        var pipeline = new Mock<IVmDeploymentPipeline>();
        pipeline
            .Setup(p => p.DeployAsync(It.IsAny<VmSpec>(), It.IsAny<IReadOnlyList<TemplateArtifact>>(), It.IsAny<string?>(), It.IsAny<CancellationToken>()))
            .Returns(async (VmSpec spec, IReadOnlyList<TemplateArtifact> _, string? _, CancellationToken ct) =>
            {
                await _creation.Task.WaitAsync(ct);
                return Done("create", spec.Id);
            });
        var resources = new Mock<IResourceDiscoveryService>();
        resources.Setup(r => r.GetMemoryInfoAsync(It.IsAny<CancellationToken>()))
            .ReturnsAsync(new MemoryInfo { AvailableBytes = 6 * Gb });
        resources.Setup(r => r.GetFreeDiskBytes(It.IsAny<string>())).Returns(100 * Gb);
        var node = new Mock<INodeStateService>();
        node.Setup(n => n.IsFullyInitialized).Returns(true);

        _processor = new CommandProcessorService(
            orchestrator.Object, new CommandQueue(), vms.Object, null!, pipeline.Object, resources.Object,
            null!, null!, node.Object, null!, null!, null!, null!, null!,
            Options.Create(new CommandProcessorOptions()), Options.Create(new LibvirtVmManagerOptions()),
            NullLogger<CommandProcessorService>.Instance);
    }

    [Fact]
    public async Task OnlyCommandsForTheSameVm_WaitForItsCreation()
    {
        await SendAsync("1", NodeCommandType.CreateVm, "new");
        await SendAsync("2", NodeCommandType.StartVm, "new");
        await SendAsync("3", NodeCommandType.StartVm, "other");

        Assert.Equal(new[] { "start other" }, _done);

        _creation.SetResult(VmOperationResult.Ok("new", VmStatus.Running));
        await UntilAsync(() => _answers.ContainsKey("2"));
        Assert.Equal(new[] { "start other", "create new", "start new" }, _done);
        Assert.True(_answers["1"].Success);
    }

    [Fact]
    public async Task ADeletion_EndsTheCreation()
    {
        await SendAsync("1", NodeCommandType.CreateVm, "new");
        await SendAsync("2", NodeCommandType.DeleteVm, "new");
        await UntilAsync(() => _answers.ContainsKey("1") && !_done.IsEmpty);
        Assert.False(_answers["1"].Success);
        Assert.Equal(new[] { "delete new" }, _done);
    }

    [Fact]
    public async Task ASecondVm_IsRefused_IfTheFirstWillNeedTheRoom()
    {
        await SendAsync("1", NodeCommandType.CreateVm, "first");
        await SendAsync("2", NodeCommandType.CreateVm, "second");
        await UntilAsync(() => _answers.ContainsKey("2"));
        Assert.StartsWith(VmRoomCheck.ErrorCode, _answers["2"].Error);
        Assert.False(_answers.ContainsKey("1"));
    }

    private Task SendAsync(string id, NodeCommandType type, string vmId) => _processor.ProcessCommandAsync(
        new PendingCommand
        {
            CommandId = id,
            Type = type,
            RequiresAck = true,
            Payload = type == NodeCommandType.CreateVm
                ? JsonSerializer.Serialize(new CreateVmPayload
                {
                    VmId = vmId, Name = vmId, Category = VmCategory.Tenant, Role = VmRole.General,
                    VirtualCpuCores = 1, MemoryBytes = 4 * Gb, DiskBytes = 10 * Gb, BaseImageUrl = "https://images/os.img",
                }, JsonOptions.Wire)
                : JsonSerializer.Serialize(new { vmId }),
        }, _seen, default).WaitAsync(TimeSpan.FromSeconds(10));

    private VmOperationResult Done(string what, string vmId)
    {
        _done.Enqueue($"{what} {vmId}");
        return VmOperationResult.Ok(vmId, VmStatus.Running);
    }

    private static async Task UntilAsync(Func<bool> there)
    {
        for (var i = 0; i < 500 && !there(); i++) await Task.Delay(20);
        Assert.True(there());
    }
}
