using System.Diagnostics;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services.Upgrades;
using DeCloud.NodeAgent.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Bringing a VM to a newer version of its template, as its node does it.</summary>
public sealed class VmUpgradeTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("upgrade-").FullName;
    private readonly VmUpgradeScripts _scripts;

    public VmUpgradeTests() => _scripts = new VmUpgradeScripts(ShellHere()) { Root = _folder };

    public void Dispose() => Directory.Delete(_folder, true);

    /// <summary>This machine in place of a VM: the real scripts run, in a folder of their own.</summary>
    private static IQmpClient ShellHere()
    {
        var guest = new Mock<IQmpClient>();
        guest.Setup(g => g.RunInGuestAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .Returns(async (string _, string script, TimeSpan _, CancellationToken ct) =>
            {
                using var shell = Process.Start(new ProcessStartInfo("sh", ["-c", "exec 2>&1\n" + script.Replace("command -v systemd-run", "false")])
                    { RedirectStandardOutput = true })!;
                var output = await shell.StandardOutput.ReadToEndAsync(ct);
                await shell.WaitForExitAsync(ct);
                return (shell.ExitCode, output);
            });
        return guest.Object;
    }

    private async Task<ScriptsLook> LookUntilAsync(Func<ScriptsLook, bool> enough)
    {
        for (var i = 0; ; i++)
        {
            var look = await _scripts.LookAsync("vm", "u1", default);
            if (enough(look) || i == 100) return look;
            await Task.Delay(100);
        }
    }

    private void RestartVm() => File.WriteAllText(Path.Combine(_folder, "u1", "boot"), "another boot");

    [Fact]
    public async Task Scripts_run_once_and_in_order_and_the_vm_knows_when_it_was_restarted()
    {
        Assert.Equal(ScriptsState.NotStarted, (await _scripts.LookAsync("vm", "u1", default)).State);
        List<VmUpgradeStep> steps = [new("2", $"echo one >>{_folder}/did"), new("3", $"#!/bin/sh\r\nsleep 1\r\necho two >>{_folder}/did\r\n")];
        await _scripts.StartAsync("vm", "u1", steps, default);
        await _scripts.StartAsync("vm", "u1", steps, default); // the program stopped before it knew

        Assert.Equal((ScriptsState.Done, 2), await LookUntilAsync(l => l.State != ScriptsState.Running) is var done ? (done.State, done.Step) : default);
        Assert.Equal("one\ntwo\n", File.ReadAllText($"{_folder}/did"));

        RestartVm();
        Assert.Equal(new ScriptsLook(ScriptsState.DoneAndRestarted, 2), await _scripts.LookAsync("vm", "u1", default));
        await _scripts.NoteChecksBegunAsync("vm", "u1", default);
        Assert.True((await _scripts.LookAsync("vm", "u1", default)).ChecksBegun);
    }

    [Fact]
    public async Task The_first_error_ends_the_upgrade_and_says_what_was_written_last()
    {
        await _scripts.StartAsync("vm", "u1", [new("2", "echo before\nls /not-there\necho after"), new("3", $"touch {_folder}/did")], default);
        var look = await LookUntilAsync(l => l.State != ScriptsState.Running);
        Assert.Equal((ScriptsState.Failed, 1), (look.State, look.Step));
        Assert.StartsWith("before\n", look.Output);
        Assert.Contains("not-there", look.Output);
        Assert.DoesNotContain("after", look.Output);
        Assert.False(File.Exists($"{_folder}/did"));
    }

    [Fact]
    public async Task A_vm_that_goes_off_in_the_middle_of_a_script_has_failed()
    {
        await _scripts.StartAsync("vm", "u1", [new("2", "sleep 5")], default);
        Assert.Equal(ScriptsState.Running, (await _scripts.LookAsync("vm", "u1", default)).State);
        RestartVm();
        var look = await _scripts.LookAsync("vm", "u1", default);
        Assert.Equal(ScriptsState.Failed, look.State);
        Assert.NotEmpty((await _scripts.LookAsync("vm", "u1", default)).Output);
    }

    [Fact]
    public async Task An_id_that_is_a_command_is_refused() =>
        await Assert.ThrowsAsync<FormatException>(() => _scripts.LookAsync("vm", "a;id", default));

    // ── What the node makes of it ────────────────────────────────────────────

    private readonly VmInstance _vm = new()
    {
        VmId = "vm", Status = VmStatus.Running, Services = [new VmServiceModel { Name = "Old", Status = ServiceStatus.Ready }],
    };
    private static readonly VmUpgradeJob Job = new("u1", [new("2.0", "true")], [],
        [new VmServiceDefinition { Name = "New", CheckType = "TcpPort", Port = 80 }],
        [new VmServiceDefinition { Name = "Old", CheckType = "TcpPort", Port = 80 }]);
    private ScriptsLook _look = new(ScriptsState.NotStarted);
    private int _starts;

    private VmUpgrader NewUpgrader()
    {
        var orchestrator = new Mock<IOrchestratorClient>();
        orchestrator.Setup(o => o.GetVmUpgradeAsync("vm", It.IsAny<CancellationToken>())).ReturnsAsync(Job);
        var scripts = new Mock<IVmUpgradeScripts>();
        scripts.Setup(s => s.LookAsync("vm", "u1", It.IsAny<CancellationToken>())).ReturnsAsync(() => _look);
        scripts.Setup(s => s.StartAsync("vm", "u1", Job.Steps, It.IsAny<CancellationToken>())).Callback(() => _starts++).Returns(Task.CompletedTask);
        scripts.Setup(s => s.NoteChecksBegunAsync("vm", "u1", It.IsAny<CancellationToken>()))
            .Callback(() => _look = _look with { ChecksBegun = true }).Returns(Task.CompletedTask);
        return new VmUpgrader(orchestrator.Object, Mock.Of<IVmManager>(), scripts.Object, Mock.Of<IArtifactCacheService>(),
            new VmRepository(Path.Combine(_folder, "vms.db"), NullLogger<VmRepository>.Instance), NullLogger<VmUpgrader>.Instance);
    }

    private async Task<VmUpgradeState?> LookAfterAsync(VmUpgrader upgrader)
    {
        await upgrader.LookAfterAsync(_vm, "u1", default);
        return _vm.Upgrade?.State;
    }

    [Fact]
    public async Task The_new_services_are_checked_after_the_restart_and_not_before()
    {
        var upgrader = NewUpgrader();
        Assert.Equal(VmUpgradeState.Running, await LookAfterAsync(upgrader));
        Assert.Equal(1, _starts);

        _look = new(ScriptsState.Done, 1);
        Assert.Equal(VmUpgradeState.ScriptsDone, await LookAfterAsync(upgrader));
        Assert.Equal("Old", _vm.Services.Single().Name);

        _look = new(ScriptsState.DoneAndRestarted, 1);
        Assert.Equal(VmUpgradeState.Checking, await LookAfterAsync(upgrader));
        Assert.Equal(("New", ServiceStatus.Pending), (_vm.Services.Single().Name, _vm.Services.Single().Status));

        _vm.Services.Single().Status = ServiceStatus.Ready;
        Assert.Equal(VmUpgradeState.Ready, await LookAfterAsync(NewUpgrader())); // the program was restarted in between
        Assert.Equal("2.0", _vm.Upgrade!.Version);
    }

    [Fact]
    public async Task A_service_that_does_not_get_ready_is_a_failure_and_the_old_ones_come_back()
    {
        _look = new(ScriptsState.DoneAndRestarted, 1);
        Assert.Equal(VmUpgradeState.Checking, await LookAfterAsync(NewUpgrader()));
        _vm.Services.Single().Status = ServiceStatus.TimedOut;
        Assert.Equal(VmUpgradeState.Failed, await LookAfterAsync(NewUpgrader()));
        Assert.Equal("New isn't ready.", _vm.Upgrade!.Output);
        Assert.Equal("Old", _vm.Services.Single().Name);

        // Restarted before the orchestrator heard of it: old services that are ready prove nothing.
        _vm.Upgrade = null;
        _vm.Services.Single().Status = ServiceStatus.Ready;
        Assert.Equal(VmUpgradeState.Failed, await LookAfterAsync(NewUpgrader()));
    }
}
