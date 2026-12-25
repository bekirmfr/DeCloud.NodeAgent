using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Infrastructure.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>
/// Uploads through the real controller to a real SFTP server (sshd, run by the test's own
/// user on a free port), spoken to over a WebSocket as the web app does.
/// </summary>
public sealed class SftpUploadTests : IAsyncLifetime
{
    private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory("sftp-upload-");
    private Process? _sshd;
    private int _sshPort;
    private WebApplication? _agent;
    private ClientWebSocket? _socket;

    private string Target => Path.Combine(_dir.FullName, "files", "target.bin");
    private string[] Files => Directory.GetFiles(Path.GetDirectoryName(Target)!).Select(f => Path.GetFileName(f)!).Order().ToArray();
    private string In(string name) => Path.Combine(_dir.FullName, name);

    public async Task InitializeAsync()
    {
        // xUnit doesn't clean up after a failed start, and a left-over sshd keeps the run open.
        try { await StartServersAsync(); }
        catch { await DisposeAsync(); throw; }
    }

    private async Task StartServersAsync()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Target)!);
        Run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", In("key"));
        File.Copy(In("key.pub"), In("authorized_keys"));
        using (var probe = new TcpListener(IPAddress.Loopback, 0))
        {
            probe.Start();
            _sshPort = ((IPEndPoint)probe.LocalEndpoint).Port;
        }
        await File.WriteAllTextAsync(In("sshd_config"), $"""
            ListenAddress 127.0.0.1:{_sshPort}
            HostKey {In("key")}
            AuthorizedKeysFile {In("authorized_keys")}
            PidFile none
            StrictModes no
            UsePAM no
            PermitRootLogin yes
            Subsystem sftp internal-sftp
            """);
        if (Environment.UserName == "root") Directory.CreateDirectory("/run/sshd"); // sshd insists on it
        _sshd = Process.Start(new ProcessStartInfo("/usr/sbin/sshd", ["-D", "-e", "-f", In("sshd_config")])
            { RedirectStandardError = true })!;
        _sshd.ErrorDataReceived += (_, _) => { };
        _sshd.BeginErrorReadLine();
        await Eventually(async () =>
        {
            using var tcp = new TcpClient();
            try { await tcp.ConnectAsync(IPAddress.Loopback, _sshPort); return true; }
            catch (SocketException) { return false; }
        });

        var builder = WebApplication.CreateBuilder(
            new WebApplicationOptions { ContentRootPath = _dir.FullName }); // not the agent's own settings;
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton(Mock.Of<IEphemeralSshKeyService>());
        builder.Services.AddControllers().AddApplicationPart(typeof(SftpProxyController).Assembly);
        _agent = builder.Build();
        _agent.UseWebSockets();
        _agent.MapControllers();
        await _agent.StartAsync();
        _socket = await ConnectAsync();
    }

    public async Task DisposeAsync()
    {
        _socket?.Dispose();
        if (_agent != null) await _agent.DisposeAsync();
        if (_sshd != null)
        {
            _sshd.Kill(entireProcessTree: true);
            await _sshd.WaitForExitAsync();
            _sshd.Dispose();
        }
        _dir.Delete(recursive: true);
    }

    [Fact]
    public async Task A_complete_upload_arrives_and_leaves_nothing_else_behind()
    {
        var content = Random(300_000);
        var id = await StartAsync(Target, content.Length);
        foreach (var piece in content.Chunk(65536)) await ChunkAsync(id, piece);
        Assert.False(File.Exists(Target)); // only once it is complete

        var done = await AskAsync(new { type = "upload_complete", sessionId = id });

        Assert.Equal("upload_complete", Type(done));
        Assert.Equal(id, done.GetProperty("sessionId").GetString());
        Assert.Equal(content, await File.ReadAllBytesAsync(Target));
        Assert.Equal("target.bin", Assert.Single(Files));
    }

    [Fact]
    public async Task An_empty_file_can_be_uploaded()
    {
        var id = await StartAsync(Target, 0);
        Assert.Equal("upload_complete", Type(await AskAsync(new { type = "upload_complete", sessionId = id })));
        Assert.Equal(0, new FileInfo(Target).Length);
    }

    [Fact]
    public async Task Replacing_a_file_keeps_its_permissions_and_follows_a_link()
    {
        const UnixFileMode mode = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
        await File.WriteAllTextAsync(Target, "old");
        File.SetUnixFileMode(Target, mode);
        var link = Path.Combine(Path.GetDirectoryName(Target)!, "link");
        File.CreateSymbolicLink(link, Target);

        var id = await StartAsync(link, 3);
        var temporary = Assert.Single(Directory.GetFiles(Path.GetDirectoryName(Target)!, ".decloud-upload-*"));
        Assert.Equal(mode, File.GetUnixFileMode(temporary)); // a private file stays private meanwhile
        await ChunkAsync(id, "new"u8.ToArray());
        await AskAsync(new { type = "upload_complete", sessionId = id });

        Assert.Equal("new", await File.ReadAllTextAsync(Target));
        Assert.Equal(mode, File.GetUnixFileMode(Target));
        Assert.Equal(Target, new FileInfo(link).LinkTarget);
    }

    [Fact]
    public async Task A_broken_off_upload_leaves_the_old_file_and_no_leftovers()
    {
        await File.WriteAllTextAsync(Target, "old");
        var id = await StartAsync(Target, 200_000);
        await ChunkAsync(id, Random(65536));
        Assert.Equal(2, Files.Length);

        _socket!.Abort();

        await Eventually(() => Task.FromResult(Files.Length == 1));
        Assert.Equal("old", await File.ReadAllTextAsync(Target));
    }

    [Fact]
    public async Task More_data_than_announced_ends_the_upload()
    {
        var id = await StartAsync(Target, 10);
        Assert.Equal("error", Type(await AskAsync(Chunk(id, Random(11)))));
        Assert.Empty(Files);
        Assert.Equal("INVALID_SESSION", Error(await AskAsync(Chunk(id, Random(1)))));
    }

    [Fact]
    public async Task Less_data_than_announced_does_not_replace_the_file()
    {
        await File.WriteAllTextAsync(Target, "old");
        var id = await StartAsync(Target, 10);
        await ChunkAsync(id, Random(9));
        Assert.Equal("UPLOAD_ERROR", Error(await AskAsync(new { type = "upload_complete", sessionId = id })));
        Assert.Equal("old", await File.ReadAllTextAsync(Target));
        Assert.Equal("target.bin", Assert.Single(Files));
    }

    [Fact]
    public async Task Another_connection_cannot_write_into_an_upload()
    {
        var id = await StartAsync(Target, 10);
        using var other = await ConnectAsync();
        Assert.Equal("INVALID_SESSION", Error(await AskAsync(Chunk(id, Random(5)), other)));
    }

    [Fact]
    public async Task A_message_without_an_end_is_cut_off()
    {
        var part = new byte[64 * 1024];
        Array.Fill(part, (byte)'x');
        for (var i = 0; i <= 16; i++) // just over 1 MB, never ending the message
            await _socket!.SendAsync(part, WebSocketMessageType.Text, endOfMessage: false, CancellationToken.None);

        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        var result = await _socket!.ReceiveAsync(new byte[1024], timeout.Token);
        Assert.Equal(WebSocketCloseStatus.MessageTooBig, result.CloseStatus);
    }

    private async Task<ClientWebSocket> ConnectAsync()
    {
        var socket = new ClientWebSocket();
        socket.Options.SetRequestHeader("X-SSH-PrivateKey", Convert.ToBase64String(await File.ReadAllBytesAsync(In("key"))));
        var address = _agent!.Urls.Single().Replace("http://", "ws://");
        await socket.ConnectAsync(
            new Uri($"{address}/api/vms/vm/sftp?ip=127.0.0.1&port={_sshPort}&user={Environment.UserName}"), CancellationToken.None);
        var hello = await ReceiveAsync(socket);
        Assert.True(Type(hello) == "connected", hello.ToString());
        return socket;
    }

    private async Task<string> StartAsync(string path, long size)
    {
        var ready = await AskAsync(new { type = "upload_start", path, fileSize = size });
        Assert.True(Type(ready) == "upload_ready", ready.ToString());
        return ready.GetProperty("sessionId").GetString()!;
    }

    private async Task ChunkAsync(string id, byte[] bytes)
    {
        var answer = await AskAsync(Chunk(id, bytes));
        Assert.True(Type(answer) == "upload_progress", answer.ToString());
    }

    private static object Chunk(string id, byte[] bytes) =>
        new { type = "upload_chunk", sessionId = id, chunkData = Convert.ToBase64String(bytes) };

    private async Task<JsonElement> AskAsync(object command, ClientWebSocket? socket = null)
    {
        socket ??= _socket!;
        await socket.SendAsync(JsonSerializer.SerializeToUtf8Bytes(command), WebSocketMessageType.Text, true, CancellationToken.None);
        return await ReceiveAsync(socket);
    }

    private static async Task<JsonElement> ReceiveAsync(ClientWebSocket socket)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        var buffer = new byte[16 * 1024];
        var text = new StringBuilder();
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, timeout.Token);
            text.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
        } while (!result.EndOfMessage);
        return JsonDocument.Parse(text.ToString()).RootElement;
    }

    private static string Type(JsonElement reply) => reply.GetProperty("type").GetString()!;
    private static string Error(JsonElement reply) => reply.GetProperty("errorCode").GetString()!;
    private static byte[] Random(int size) => System.Security.Cryptography.RandomNumberGenerator.GetBytes(size);

    private static async Task Eventually(Func<Task<bool>> condition)
    {
        var until = DateTime.UtcNow.AddSeconds(15);
        while (!await condition())
        {
            Assert.True(DateTime.UtcNow < until, "Timed out");
            await Task.Delay(50);
        }
    }

    private static void Run(string program, params string[] arguments)
    {
        using var process = Process.Start(new ProcessStartInfo(program, arguments))!;
        process.WaitForExit();
        Assert.Equal(0, process.ExitCode);
    }
}
