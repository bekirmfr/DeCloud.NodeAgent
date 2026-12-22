using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;

namespace DeCloud.NodeAgent.Security;

/// <summary>
/// The agent's HTTPS endpoint for the orchestrator's calls (and the tenant web
/// traffic its Caddy forwards). Port 5100 stays plain HTTP for this machine and
/// the VMs on its bridge; calls from the network are only served here.
///
/// The certificate is self-signed, made once on first start and kept on disk.
/// The node reports it in every heartbeat, and the orchestrator and its Caddy
/// trust exactly that certificate and nothing else (pinning). No CA, no DNS name
/// and no renewal are needed: the heartbeat is authenticated with the node's
/// token, so only this node can tell the orchestrator which certificate it has.
/// </summary>
public sealed class AgentTls
{
    /// <summary>Name in the certificate. Caddy checks it (server_name); it identifies nothing.</summary>
    public const string ServerName = "decloud-node-agent";

    public const int DefaultPort = 5443;
    public const string DefaultCertificatePath = "/var/lib/decloud/agent-tls.pfx";

    public int Port { get; }
    public X509Certificate2 Certificate { get; }

    /// <summary>The certificate as base64 DER, as the heartbeat carries it.</summary>
    public string CertificateBase64 => Convert.ToBase64String(Certificate.RawData);

    private AgentTls(int port, X509Certificate2 certificate)
    {
        Port = port;
        Certificate = certificate;
    }

    public static AgentTls LoadOrCreate(IConfiguration configuration)
    {
        var port = configuration.GetValue("AgentTls:Port", DefaultPort);
        var path = configuration["AgentTls:CertificatePath"] ?? DefaultCertificatePath;

        if (!File.Exists(path))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var pfx = Create().Export(X509ContentType.Pkcs12);
            // Write to a temporary file readable only by this user, then move it
            // into place, so a crash never leaves half a key behind.
            var temp = path + ".tmp";
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                if (!OperatingSystem.IsWindows())
                    File.SetUnixFileMode(temp, UnixFileMode.UserRead | UnixFileMode.UserWrite);
                stream.Write(pfx);
            }
            File.Move(temp, path, overwrite: true);
        }

        var certificate = new X509Certificate2(path, (string?)null, X509KeyStorageFlags.EphemeralKeySet);
        return new AgentTls(port, certificate);
    }

    private static X509Certificate2 Create()
    {
        using var key = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var request = new CertificateRequest($"CN={ServerName}", key, HashAlgorithmName.SHA256);

        var names = new SubjectAlternativeNameBuilder();
        names.AddDnsName(ServerName);
        request.CertificateExtensions.Add(names.Build());
        request.CertificateExtensions.Add(new X509BasicConstraintsExtension(false, false, 0, true));
        request.CertificateExtensions.Add(
            new X509KeyUsageExtension(X509KeyUsageFlags.DigitalSignature, true));
        request.CertificateExtensions.Add(new X509EnhancedKeyUsageExtension(
            new OidCollection { new Oid("1.3.6.1.5.5.7.3.1") }, false)); // server authentication

        // Pinned, so expiry protects nothing; a long life avoids a renewal step.
        var now = DateTimeOffset.UtcNow;
        return request.CreateSelfSigned(now.AddDays(-1), now.AddYears(30));
    }
}
