using DeCloud.NodeAgent.Infrastructure.Libvirt;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public class OwnMachineIdTests
{
    /// <summary>Two VMs with one machine id get one private address on the same node.</summary>
    [Fact]
    public void A_new_VM_from_a_snapshot_gets_its_own_machine_id_as_systemd_writes_it() =>
        Assert.Equal(
            "  - \"[ ! -e /etc/machine-id ] || echo d354c803510542888eabefa21dd7d974 > /etc/machine-id\"\n",
            LibvirtVmManager.OwnMachineId("d354c803-5105-4288-8eab-efa21dd7d974"));
}
