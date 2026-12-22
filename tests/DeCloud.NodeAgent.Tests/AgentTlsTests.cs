using DeCloud.NodeAgent.Security;
using Microsoft.Extensions.Configuration;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class AgentTlsTests
{
    private static IConfiguration Config(string path) => new ConfigurationBuilder()
        .AddInMemoryCollection(new Dictionary<string, string?> { ["AgentTls:CertificatePath"] = path })
        .Build();

    [Fact]
    public void The_certificate_is_made_once_and_then_kept()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var path = Path.Combine(dir.FullName, "sub", "agent-tls.pfx");
            var first = AgentTls.LoadOrCreate(Config(path));
            var second = AgentTls.LoadOrCreate(Config(path));

            Assert.Equal(first.CertificateBase64, second.CertificateBase64);
            Assert.True(first.Certificate.HasPrivateKey);
            Assert.Equal(AgentTls.DefaultPort, first.Port);
            Assert.Contains(AgentTls.ServerName, first.Certificate.Subject);
            Assert.False(File.Exists(path + ".tmp"));
            if (!OperatingSystem.IsWindows())
                Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(path));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Fact]
    public void Every_node_gets_its_own_certificate()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var a = AgentTls.LoadOrCreate(Config(Path.Combine(dir.FullName, "a.pfx")));
            var b = AgentTls.LoadOrCreate(Config(Path.Combine(dir.FullName, "b.pfx")));
            Assert.NotEqual(a.CertificateBase64, b.CertificateBase64);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
