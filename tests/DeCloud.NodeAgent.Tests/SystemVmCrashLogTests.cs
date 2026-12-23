using System.Text;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public sealed class SystemVmCrashLogTests : IDisposable
{
    private readonly string _storage = Directory.CreateTempSubdirectory("crash-log-").FullName;
    private readonly string _vmId = Guid.NewGuid().ToString();
    private readonly Mock<ICommandExecutor> _commands = new();

    public void Dispose() => Directory.Delete(_storage, recursive: true);

    [Fact]
    public async Task DeadGuestAgent_FallsBackToTheEndOfTheConsoleLog()
    {
        VirshAnswers(new CommandResult { ExitCode = 1 });
        WriteConsole(string.Concat(Enumerable.Range(1, 2000).Select(i => $"line {i}\n")));

        var log = await CaptureAsync();

        Assert.NotNull(log);
        Assert.EndsWith("line 2000\n", log);
        Assert.True(log.Length <= 8192);
    }

    [Fact]
    public async Task WorkingGuestAgent_KeepsTheEndOfTheJournal()
    {
        var journal = new string('a', 9000) + "last line";
        VirshAnswers(
            new CommandResult { StandardOutput = """{"return":{"pid":7}}""" },
            new CommandResult
            {
                StandardOutput = $$$"""{"return":{"exited":true,"out-data":"{{{Convert.ToBase64String(Encoding.UTF8.GetBytes(journal))}}}"}}"""
            });
        WriteConsole("console");

        var log = await CaptureAsync();

        Assert.NotNull(log);
        Assert.EndsWith("last line", log);
        Assert.Equal(8192, log.Length);
    }

    [Fact]
    public async Task NoLogAtAll_ReturnsNull()
    {
        VirshAnswers(new CommandResult { ExitCode = 1 });

        Assert.Null(await CaptureAsync());
    }

    private void VirshAnswers(params CommandResult[] results)
    {
        var queue = new Queue<CommandResult>(results);
        _commands
            .Setup(c => c.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(() => queue.Dequeue());
    }

    private void WriteConsole(string text)
    {
        var dir = Directory.CreateDirectory(Path.Combine(_storage, _vmId)).FullName;
        File.WriteAllText(Path.Combine(dir, "console.log"), text);
    }

    private Task<string?> CaptureAsync() =>
        new SystemVmService(
            Mock.Of<IVmManager>(),
            Mock.Of<IObligationStateService>(),
            _commands.Object,
            new VmGuestDiagnostics(
                Options.Create(new LibvirtVmManagerOptions { VmStoragePath = _storage }),
                NullLogger<VmGuestDiagnostics>.Instance),
            NullLogger<SystemVmService>.Instance)
        .CaptureCrashLogAsync(_vmId);
}
