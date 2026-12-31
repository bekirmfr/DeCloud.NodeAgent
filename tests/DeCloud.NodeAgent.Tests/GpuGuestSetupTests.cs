using DeCloud.NodeAgent.Infrastructure.Libvirt;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>What a VM with a shared graphics card gets, so that programs in it use the card.</summary>
public class GpuGuestSetupTests
{
    private static readonly string Yaml = LibvirtVmManager.EnsureGpuProxyShim(
        "#cloud-config\nhostname: test\n\nruncmd:\n  - echo hello\n", null, "secret");

    private static string ContentOf(string path)
    {
        var file = Yaml[Yaml.IndexOf($"- path: {path}\n", StringComparison.Ordinal)..].ReplaceLineEndings("\n");
        var content = file[(file.IndexOf("content: |\n", StringComparison.Ordinal) + 11)..];
        return string.Join('\n', content.Split('\n').TakeWhile(l => l.StartsWith("      ") || l == "").Select(l => l.Trim()));
    }

    [Theory]
    [InlineData("/etc/profile.d/gpu-proxy.sh")]
    [InlineData("/etc/decloud/gpu-proxy.env")]
    public void Programs_load_our_libraries_before_the_ones_they_ship(string path)
    {
        var content = ContentOf(path);
        Assert.Contains("LD_PRELOAD=/usr/local/lib/libdecloud_cuda_shim.so:/usr/local/lib/libcuda_pytorch_stubs.so:" +
                        "/usr/local/lib/libcublas_stub.so:/usr/local/lib/libcublasLt_stub.so\n", content);
        Assert.Contains("OLLAMA_LLM_LIBRARY=cuda_v12\n", content);
    }

    [Fact]
    public void A_service_that_the_Ollama_installer_adds_later_uses_the_card() =>
        Assert.Equal("[Service]\nEnvironmentFile=-/etc/decloud/gpu-proxy.env",
            ContentOf("/etc/systemd/system/ollama.service.d/gpu-proxy.conf"));

    [Fact]
    public void The_device_files_are_made_at_every_start_of_the_VM()
    {
        Assert.StartsWith("c /dev/nvidia0 0666 root root - 195:0\nc /dev/nvidiactl 0666 root root - 195:255\n" +
                          "c /dev/nvidia-uvm 0666 root root - 510:0\n", ContentOf("/etc/tmpfiles.d/decloud-gpu.conf"));
        Assert.Contains("  - systemd-tmpfiles --create /etc/tmpfiles.d/decloud-gpu.conf || true\n", Yaml.ReplaceLineEndings("\n"));
    }

    [Fact]
    public void The_key_is_not_in_the_profile() => Assert.DoesNotContain("secret", ContentOf("/etc/profile.d/gpu-proxy.sh"));
}
