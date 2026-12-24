using System.Diagnostics;
using DeCloud.NodeAgent.Services;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Against the real qemu-nbd (package qemu-utils).</summary>
public sealed class FrozenDiskTests : IDisposable
{
    // A space and a comma, which QEMU's options treat specially.
    private readonly string _folder = Directory.CreateTempSubdirectory("frozen disk,").FullName;

    private string Socket => Path.Combine(_folder, "disk.sock");

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    /// <summary>
    /// Like the disk of a new VM: its own changes on top of a compressed base image. The
    /// writer keeps the file open and locked the whole time, as a running VM does.
    /// </summary>
    [Fact]
    public async Task ReadsWhatTheVmSees()
    {
        var expected = new byte[(3 << 20) + 65536]; // the last block is not a full one
        new Random(1).NextBytes(expected.AsSpan(1 << 20));
        await File.WriteAllBytesAsync(In("base.raw"), expected);
        Run("qemu-img", "convert", "-c", "-f", "raw", "-O", "qcow2", In("base.raw"), In("base.qcow2"));
        Run("qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", "base.qcow2", In("disk.qcow2"));

        using var vm = Start("qemu-io", In("disk.qcow2"));
        await vm.StandardInput.WriteLineAsync("write -P 7 2M 64k");
        await vm.StandardInput.WriteLineAsync("flush");
        while (await vm.StandardOutput.ReadLineAsync() is { } line && !line.Contains("wrote")) { }
        await vm.StandardInput.WriteLineAsync("length"); // answered once the flush is done
        while (await vm.StandardOutput.ReadLineAsync() is { } line && !line.Contains("MiB")) { }
        expected.AsSpan(2 << 20, 65536).Fill(7);

        using (var disk = await FrozenDisk.OpenAsync(In("disk.qcow2"), Socket, default))
        {
            Assert.Equal(expected.Length, disk.Length);
            var actual = new byte[expected.Length];
            for (var offset = 0; offset < actual.Length; offset += 1 << 20)
                await disk.ReadAsync(offset, actual.AsMemory(offset, Math.Min(1 << 20, actual.Length - offset)), default);
            Assert.True(expected.AsSpan().SequenceEqual(actual));

            await Assert.ThrowsAsync<IOException>(() => disk.ReadAsync(disk.Length, new byte[512], default));
        }

        vm.StandardInput.Close();
        await vm.WaitForExitAsync();
    }

    /// <summary>Nothing may stay behind that still reads a disk the VM writes to again.</summary>
    [Fact]
    public async Task ServerExitsWhenTheDiskIsClosed()
    {
        Run("qemu-img", "create", "-f", "qcow2", In("disk.qcow2"), "1M");

        (await FrozenDisk.OpenAsync(In("disk.qcow2"), Socket, default)).Dispose();

        // qemu-nbd removes its socket on the way out.
        var waited = Stopwatch.StartNew();
        while (File.Exists(Socket) && waited.Elapsed < TimeSpan.FromSeconds(10)) await Task.Delay(20);
        Assert.False(File.Exists(Socket));
    }

    [Fact]
    public async Task UnreadableDisk_IsAnError() =>
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => FrozenDisk.OpenAsync(In("missing.qcow2"), Socket, default));

    private string In(string name) => Path.Combine(_folder, name);

    private static Process Start(string program, params string[] arguments)
    {
        var start = new ProcessStartInfo(program) { RedirectStandardInput = true, RedirectStandardOutput = true };
        foreach (var argument in arguments) start.ArgumentList.Add(argument);
        return Process.Start(start)!;
    }

    internal static void Run(string program, params string[] arguments)
    {
        using var process = Start(program, arguments);
        process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.Equal(0, process.ExitCode);
    }
}
