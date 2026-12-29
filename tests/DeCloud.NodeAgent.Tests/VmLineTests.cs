using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Services.Lines;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using Microsoft.Extensions.Logging.Abstractions;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Private lines between VMs, as a node sets them up inside a VM.</summary>
public class VmLineTests
{
    private const string Key = "xTIBA5rboUvnH4htodjb6e697QjLERt1NAB4mZqp8Dg=";
    private static readonly VmLines Lines = new("10.128.0.1",
    [
        new(Key, "10.128.0.2", null, null, null, [], [new(5432, "tcp", new("line_a", "create", "remove"))]),
        new(Key, "10.128.0.3", "shop-db.internal", "198.51.100.21", 40007, [new(5432, "line_b", new() { ["DATABASE"] = "decloud" })], []),
        new(Key, "10.128.0.4", "cache.internal", null, 40008, [new(6379, null, null)], []),
    ]);

    [Fact]
    public void Only_the_ports_of_a_line_are_open_and_only_to_its_other_end()
    {
        var firewall = new VmLineSetup.Files(Lines).Firewall;
        Assert.Equal("iifname \"decloud\" ip saddr 10.128.0.2 tcp dport 5432 accept", Assert.Single(
            firewall.Split('\n'), l => l.Contains("accept") && !l.Contains("established")).Trim());
        Assert.EndsWith("iifname \"decloud\" drop\n  }\n}\n", firewall);
    }

    [Fact]
    public void A_vm_calls_others_by_their_public_address_and_its_neighbour_by_way_of_the_node()
    {
        var files = new VmLineSetup.Files(Lines);
        Assert.Contains("Endpoint = 198.51.100.21:40007\n", files.Config);
        Assert.Contains("Endpoint = 192.168.122.1:40008\n", files.Config);
        Assert.Equal("10.128.0.3 shop-db.internal # decloud\n10.128.0.4 cache.internal # decloud\n", files.Hosts);
        Assert.Equal(files.Id, new VmLineSetup.Files(Lines).Id);
    }

    /// <summary>The values end up in a script that runs as root in the VM.</summary>
    [Fact]
    public void Values_that_are_not_what_they_claim_to_be_are_refused()
    {
        var good = Lines.Peers[1];
        foreach (var bad in new[]
                 {
                     good with { PublicKey = Key + "\nPostUp = id" }, good with { Address = "10.0.0.1/0" },
                     good with { Name = "a b" }, good with { Host = "$(id)" }, good with { Port = 0 },
                     good with { Name = "a\n" }, good with { Open = [new(22, "tcp accept #")] },
                 })
            Assert.Throws<FormatException>(() => new VmLineSetup.Files(Lines with { Peers = [bad] }));
    }

    [Fact]
    public async Task A_vm_that_is_as_it_should_be_is_only_looked_at()
    {
        var guest = new Mock<IQmpClient>();
        var id = "none";
        var setUps = 0;
        guest.Setup(g => g.RunInGuestAsync("vm", It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string script, TimeSpan _, CancellationToken _) =>
            {
                if (!script.Contains("wg genkey")) return (0, $"key {Key}\nid {id}\nup {Key}\nup nonsense\n");
                setUps++;
                id = new VmLineSetup.Files(Lines).Id;
                return (0, "");
            });
        var setup = new VmLineSetup(guest.Object);

        for (var i = 0; i < 3; i++)
        {
            var report = await setup.SyncAsync("vm", Lines, default);
            Assert.Equal((Key, null), (report!.PublicKey, report.Problem));
            Assert.Equal([Key], report.Up);
        }
        Assert.Equal(1, setUps);
    }

    [Fact]
    public async Task A_vm_that_does_not_answer_keeps_its_key_and_says_why()
    {
        var setup = new Mock<IVmLineSetup>();
        setup.Setup(s => s.SyncAsync("vm", Lines, It.IsAny<CancellationToken>())).ThrowsAsync(new InvalidOperationException("no agent"));
        var vm = new VmInstance { VmId = "vm", Status = VmStatus.Running, Lines = new(Key, [Key], null) };
        var keeper = new VmLineKeeper(Mock.Of<IOrchestratorClient>(), Mock.Of<IVmManager>(), setup.Object, NullLogger<VmLineKeeper>.Instance);

        await keeper.LookAfterAsync(vm, Lines, default);

        Assert.Equal(Key, vm.Lines!.PublicKey);
        Assert.Empty(vm.Lines.Up);
        Assert.Contains("qemu-guest-agent", vm.Lines.Problem);
    }
}
