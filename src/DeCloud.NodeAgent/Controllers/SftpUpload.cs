using Renci.SshNet;
using Renci.SshNet.Common;
using Renci.SshNet.Sftp;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// One file upload into a VM. The bytes go straight to a temporary file next to
/// the destination, so an upload uses the VM's own disk and none of the node's
/// memory. The destination changes only when everything has arrived; an upload
/// that is broken off leaves it as it was.
/// </summary>
public sealed class SftpUpload : IAsyncDisposable
{
    private readonly SftpClient _sftp;
    private readonly string _destination;
    private readonly string _temporary;
    private readonly long _expectedSize;
    private SftpFileStream? _stream;
    private bool _completed;

    public string Id { get; } = Guid.NewGuid().ToString("N")[..8];
    /// <summary>The path that was asked for.</summary>
    public string Path { get; }
    public long BytesReceived { get; private set; }

    private SftpUpload(SftpClient sftp, string path, string destination, long expectedSize)
    {
        _sftp = sftp;
        Path = path;
        _destination = destination;
        _expectedSize = expectedSize;
        var slash = destination.LastIndexOf('/');
        _temporary = $"{destination[..(slash + 1)]}.decloud-upload-{Id}";
    }

    public static async Task<SftpUpload> StartAsync(SftpClient sftp, string path, long expectedSize)
    {
        // The resolved name: replacing a link must change the file it points to, not the link.
        var existing = sftp.Exists(path) ? sftp.Get(path) : null;
        if (existing?.IsDirectory == true)
            throw new IOException($"{path} is a folder");

        var upload = new SftpUpload(sftp, path, existing?.FullName ?? path, expectedSize);
        try
        {
            upload._stream = sftp.Create(upload._temporary);
            if (existing != null) upload.CopyOwnerAndPermissions(existing); // before any content is in it
            return upload;
        }
        catch
        {
            await upload.DisposeAsync();
            throw;
        }
    }

    public async Task WriteAsync(byte[] bytes)
    {
        if (BytesReceived + bytes.Length > _expectedSize)
            throw new IOException("More data arrived than the announced file size");

        await _stream!.WriteAsync(bytes);
        BytesReceived += bytes.Length;
    }

    public async Task CompleteAsync()
    {
        if (BytesReceived != _expectedSize)
            throw new IOException($"Only {BytesReceived} of {_expectedSize} bytes arrived");

        await _stream!.DisposeAsync();
        _stream = null;
        _sftp.RenameFile(_temporary, _destination, isPosix: true); // replaces an existing file in one step
        _completed = true;
    }

    /// <summary>Removes what an unfinished upload left behind.</summary>
    public async ValueTask DisposeAsync()
    {
        if (_completed) return;
        try
        {
            if (_stream != null) await _stream.DisposeAsync();
        }
        catch (Exception) { /* a full disk or a lost connection; the file still has to go */ }
        try
        {
            if (_sftp.IsConnected) _sftp.DeleteFile(_temporary);
        }
        catch (Exception ex) when (ex is SshException or IOException or ObjectDisposedException)
        {
            // Never created, or the VM is gone.
        }
    }

    private void CopyOwnerAndPermissions(ISftpFile from)
    {
        var to = _sftp.GetAttributes(_temporary);
        if (to.UserId != from.UserId || to.GroupId != from.GroupId)
        {
            try
            {
                to.UserId = from.UserId;
                to.GroupId = from.GroupId;
                _sftp.SetAttributes(_temporary, to);
            }
            catch (SftpPermissionDeniedException) { /* only root can give a file away */ }
            to = _sftp.GetAttributes(_temporary);
        }

        to.OwnerCanRead = from.OwnerCanRead;
        to.OwnerCanWrite = from.OwnerCanWrite;
        to.OwnerCanExecute = from.OwnerCanExecute;
        to.GroupCanRead = from.GroupCanRead;
        to.GroupCanWrite = from.GroupCanWrite;
        to.GroupCanExecute = from.GroupCanExecute;
        to.OthersCanRead = from.OthersCanRead;
        to.OthersCanWrite = from.OthersCanWrite;
        to.OthersCanExecute = from.OthersCanExecute;
        _sftp.SetAttributes(_temporary, to);
    }
}
