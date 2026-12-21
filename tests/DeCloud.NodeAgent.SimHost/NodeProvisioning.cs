using System.Security.Cryptography;
using System.Text;

namespace DeCloud.NodeAgent.SimHost;

/// <summary>
/// The host files a real node gets from install.sh, created once per simulated
/// node (each node is its own container, so these are private to it).
/// </summary>
public static class NodeProvisioning
{
    public static void EnsureHostFiles(ILogger log)
    {
        EnsureMachineId(log);
        EnsureSshCaPublicKey(log);
    }

    /// <summary>/etc/machine-id: the node id is derived from it and the wallet.</summary>
    private static void EnsureMachineId(ILogger log)
    {
        const string path = "/etc/machine-id";
        if (File.Exists(path) && !string.IsNullOrWhiteSpace(File.ReadAllText(path))) return;
        File.WriteAllText(path, Guid.NewGuid().ToString("N") + "\n");
        log.LogInformation("Sim: generated {Path}", path);
    }

    /// <summary>
    /// /etc/ssh/decloud_ca.pub: the node's SSH CA public key, sent at registration
    /// and rendered into VM cloud-init. install.sh creates an ed25519 key with
    /// ssh-keygen; .NET has no ed25519, so the sim writes an ecdsa-sha2-nistp256 key
    /// in the same OpenSSH public-key format. Nothing in the simulation signs with it.
    /// </summary>
    private static void EnsureSshCaPublicKey(ILogger log)
    {
        const string path = "/etc/ssh/decloud_ca.pub";
        if (File.Exists(path)) return;

        using var ecdsa = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var q = ecdsa.ExportParameters(includePrivateParameters: false).Q;
        var point = new byte[1 + q.X!.Length + q.Y!.Length];
        point[0] = 0x04;
        q.X.CopyTo(point, 1);
        q.Y.CopyTo(point, 1 + q.X.Length);

        using var blob = new MemoryStream();
        WriteSshString(blob, Encoding.ASCII.GetBytes("ecdsa-sha2-nistp256"));
        WriteSshString(blob, Encoding.ASCII.GetBytes("nistp256"));
        WriteSshString(blob, point);

        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, $"ecdsa-sha2-nistp256 {Convert.ToBase64String(blob.ToArray())} DeCloud SSH CA (simulated)\n");
        log.LogInformation("Sim: generated {Path}", path);
    }

    private static void WriteSshString(Stream s, byte[] data)
    {
        Span<byte> len = stackalloc byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(len, data.Length);
        s.Write(len);
        s.Write(data);
    }
}
