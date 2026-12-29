using System.Diagnostics;
using System.Text;
using System.Text.Json;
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
    /// 29 December 2026: "+" in the encoded script arrived as "u002B", and the VM ran a broken script.
    /// The command line goes through a real program here, and the script through a real shell.
    /// </summary>
    [Fact]
    public async Task RunInGuest_BringsTheScriptIntoTheVmUnchanged()
    {
        const string script = "printf '%s' '>>> ~~~ \"\\n\" ûïþ'";
        Assert.Contains('+', Convert.ToBase64String(Encoding.UTF8.GetBytes("exec 2>&1\n" + script)));
        var said = "";
        var executor = new Mock<ICommandExecutor>();
        executor
            .Setup(e => e.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string args, TimeSpan _, CancellationToken _) =>
            {
                if (args.Contains("guest-exec-status"))
                    return new CommandResult { StandardOutput = $$$"""{"return":{"exited":true,"exitcode":0,"out-data":"{{{said}}}"}}""" };
                using var arrived = JsonDocument.Parse(Run(new ProcessStartInfo("printf", "%.0s%.0s%s " + args)));
                var shell = new ProcessStartInfo("/bin/sh");
                foreach (var arg in arrived.RootElement.GetProperty("arguments").GetProperty("arg").EnumerateArray())
                    shell.ArgumentList.Add(arg.GetString()!);
                said = Convert.ToBase64String(Encoding.UTF8.GetBytes(Run(shell)));
                return new CommandResult { StandardOutput = """{"return":{"pid":7}}""" };
            });

        var (exitCode, output) = await new QmpClient(executor.Object, NullLogger<QmpClient>.Instance)
            .RunInGuestAsync("aac16611-0000-0000-0000-000000000000", script, TimeSpan.FromSeconds(5));

        Assert.Equal((0, ">>> ~~~ \"\\n\" ûïþ"), (exitCode, output));

        static string Run(ProcessStartInfo program)
        {
            program.RedirectStandardOutput = true;
            using var process = Process.Start(program)!;
            return process.StandardOutput.ReadToEnd();
        }
    }

    /// <summary>
    /// The disk's node name is chosen by libvirt and can differ between hosts, and the disk
    /// can sit on a base image. The overlay must be merged into the disk, nothing below it.
    /// </summary>
    [Fact]
    public async Task MergeOverlay_MergesIntoTheDiskAndDeletesTheFile()
    {
        using var vm = new FakeVm();

        Assert.Equal(vm.OverlayPath, await vm.Client.MergeOverlayAsync(FakeVm.Id, vm.DiskPath));

        Assert.Contains("\\\"base-node\\\":\\\"libvirt-7-format\\\"", Assert.Single(vm.Sent, a => a.Contains("block-commit")));
        Assert.Equal("libvirt-7-format", vm.LiveNode);
        Assert.False(File.Exists(vm.OverlayPath));
        Assert.Null(await vm.Client.MergeOverlayAsync(FakeVm.Id, vm.DiskPath)); // nothing left to do
    }

    /// <summary>
    /// 24 December 2026: an update stopped the agent while the merge waited for its last
    /// step. Every later round failed on the leftover.
    /// </summary>
    [Fact]
    public async Task MergeOverlay_FinishesAMergeThatAnEarlierAgentStarted()
    {
        using var vm = new FakeVm { JobRuns = true };
        File.Delete(vm.OverlayPath); // that agent had deleted it, QEMU still had it open

        Assert.Equal(vm.OverlayPath, await vm.Client.MergeOverlayAsync(FakeVm.Id, vm.DiskPath));

        Assert.DoesNotContain(vm.Sent, a => a.Contains("block-commit"));
        Assert.Equal("libvirt-7-format", vm.LiveNode);
    }

    /// <summary>A failed merge must not cost the VM the file it writes to.</summary>
    [Fact]
    public async Task MergeOverlay_KeepsTheFileWhenTheMergeFails()
    {
        using var vm = new FakeVm { JobFails = true };

        await Assert.ThrowsAsync<InvalidOperationException>(() => vm.Client.MergeOverlayAsync(FakeVm.Id, vm.DiskPath));

        Assert.True(File.Exists(vm.OverlayPath));
        Assert.DoesNotContain(vm.Sent, a => a.Contains("blockdev-del"));
    }

    /// <summary>Answers like QEMU for a VM whose disk has a base image below and a lazysync overlay on top.</summary>
    private sealed class FakeVm : IDisposable
    {
        public const string Id = "aac16611-0000-0000-0000-000000000000";
        private const string Overlay = "ls-ov-aac16611";
        private readonly string _folder = Directory.CreateTempSubdirectory().FullName;
        private bool _hasOverlay = true;

        public FakeVm()
        {
            File.WriteAllText(OverlayPath, "");
            var executor = new Mock<ICommandExecutor>();
            executor
                .Setup(e => e.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
                .ReturnsAsync((string _, string args, TimeSpan _, CancellationToken _) =>
                {
                    Sent.Add(args);
                    return new CommandResult { StandardOutput = $"{{\"return\":{Answer(args)}}}" };
                });
            Client = new QmpClient(executor.Object, NullLogger<QmpClient>.Instance);
        }

        public QmpClient Client { get; }
        public List<string> Sent { get; } = [];
        public string DiskPath => Path.Combine(_folder, "disk.qcow2");
        public string OverlayPath => Path.Combine(_folder, "lazysync-overlay-1798110622.qcow2");
        public string LiveNode { get; private set; } = Overlay;
        public bool JobRuns { get; set; }
        public bool JobFails { get; init; }

        private string Answer(string args)
        {
            if (args.Contains("query-named-block-nodes"))
                return JsonSerializer.Serialize(new[]
                {
                    Node("libvirt-7-storage", "file", DiskPath),
                    Node("libvirt-7-format", "qcow2", DiskPath),
                    Node("libvirt-8-format", "qcow2", "/var/lib/decloud/images/base.qcow2"),
                    Node(Overlay, "qcow2", "json:{\"driver\": \"qcow2\", \"file\": {\"driver\": \"file\", \"filename\": \"" + OverlayPath + "\"}}"),
                }.Where(n => _hasOverlay || !n.ContainsValue(Overlay)));
            if (args.Contains("query-block-jobs"))
                return JobRuns ? "[{\"device\":\"ls-commit-aac16611\",\"ready\":true}]" : "[]";
            if (args.Contains("query-block"))
                return $"[{{\"qdev\":\"/machine/peripheral/virtio-disk0/virtio-backend\",\"inserted\":{{\"node-name\":\"{LiveNode}\"}}}}]";
            if (args.Contains("block-commit")) JobRuns = !JobFails;
            if (args.Contains("job-complete")) (JobRuns, LiveNode) = (false, "libvirt-7-format");
            if (args.Contains("blockdev-del")) _hasOverlay = false;
            return "{}";
        }

        private static Dictionary<string, object> Node(string name, string driver, string file) =>
            new() { ["node-name"] = name, ["drv"] = driver, ["image"] = new { filename = file } };

        public void Dispose() => Directory.Delete(_folder, recursive: true);
    }
}
