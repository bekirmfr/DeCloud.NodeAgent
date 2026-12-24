using System.Buffers.Binary;
using System.Diagnostics;
using System.Net.Sockets;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Reads a frozen qcow2 disk, base image included, as the VM sees it, without writing a
/// raw copy of it first.
///
/// qemu-nbd serves the disk on a local socket and exits by itself once this connection
/// closes, also when the agent dies. It only reads, and does not take QEMU's file locks,
/// which the running VM holds. No /dev/nbd device is involved: the host would look for
/// partitions and file systems on it, on a disk the tenant controls.
///
/// Protocol: https://github.com/NetworkBlockDevice/nbd/blob/master/doc/proto.md
/// </summary>
internal sealed class FrozenDisk : IDisposable
{
    private readonly NetworkStream _server;

    /// <summary>Size of the disk as the VM sees it.</summary>
    public long Length { get; private set; }

    private FrozenDisk(Socket socket) => _server = new NetworkStream(socket, ownsSocket: true);

    /// <param name="socketPath">One open disk at a time per path.</param>
    public static async Task<FrozenDisk> OpenAsync(string qcow2Path, string socketPath, CancellationToken ct)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(socketPath)!,
            UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        File.Delete(socketPath);

        // --fork: returns once the socket accepts connections. Its output is not captured:
        // QEMU 6.2 keeps the pipe open while it serves, so reading to the end would never
        // return. Errors go to the agent's own log.
        using (var start = Process.Start("qemu-nbd", new[]
        {
            "--fork", "--read-only", $"--socket={socketPath}", "--image-opts",
            // In QEMU options a comma ends the value, unless doubled.
            $"driver=qcow2,force-share=on,file.driver=file,file.filename={qcow2Path.Replace(",", ",,")}",
        }))
        {
            await start.WaitForExitAsync(ct);
            if (start.ExitCode != 0)
                throw new InvalidOperationException($"qemu-nbd could not open {qcow2Path} (exit code {start.ExitCode})");
        }

        var socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        try
        {
            await socket.ConnectAsync(new UnixDomainSocketEndPoint(socketPath), ct);
            var disk = new FrozenDisk(socket);
            await disk.HandshakeAsync(ct);
            return disk;
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    private async Task HandshakeAsync(CancellationToken ct)
    {
        var hello = new byte[18]; // "NBDMAGIC", "IHAVEOPT", flags
        await _server.ReadExactlyAsync(hello, ct);
        if (!hello.AsSpan(0, 16).SequenceEqual("NBDMAGICIHAVEOPT"u8))
            throw new InvalidDataException("qemu-nbd: unexpected greeting");

        var open = new byte[20];
        BinaryPrimitives.WriteUInt32BigEndian(open, 3);             // fixed newstyle, no padding
        "IHAVEOPT"u8.CopyTo(open.AsSpan(4));
        BinaryPrimitives.WriteUInt32BigEndian(open.AsSpan(12), 1);  // NBD_OPT_EXPORT_NAME, empty name
        await _server.WriteAsync(open, ct);

        var export = new byte[10]; // size, flags
        await _server.ReadExactlyAsync(export, ct);
        Length = BinaryPrimitives.ReadInt64BigEndian(export);
    }

    /// <summary>Fills the whole buffer, or throws.</summary>
    public async Task ReadAsync(long offset, Memory<byte> buffer, CancellationToken ct)
    {
        var request = new byte[28];
        BinaryPrimitives.WriteUInt32BigEndian(request, 0x25609513);
        // flags 0, NBD_CMD_READ 0
        BinaryPrimitives.WriteInt64BigEndian(request.AsSpan(8), offset); // handle, comes back in the reply
        BinaryPrimitives.WriteInt64BigEndian(request.AsSpan(16), offset);
        BinaryPrimitives.WriteInt32BigEndian(request.AsSpan(24), buffer.Length);
        await _server.WriteAsync(request, ct);

        var reply = new byte[16];
        await _server.ReadExactlyAsync(reply, ct);
        var error = BinaryPrimitives.ReadUInt32BigEndian(reply.AsSpan(4));
        if (BinaryPrimitives.ReadUInt32BigEndian(reply) != 0x67446698 ||
            BinaryPrimitives.ReadInt64BigEndian(reply.AsSpan(8)) != offset)
            throw new InvalidDataException("qemu-nbd: unexpected reply");
        if (error != 0)
            throw new IOException($"qemu-nbd: read at {offset} failed, error {error}");

        await _server.ReadExactlyAsync(buffer, ct);
    }

    public void Dispose() => _server.Dispose();
}
