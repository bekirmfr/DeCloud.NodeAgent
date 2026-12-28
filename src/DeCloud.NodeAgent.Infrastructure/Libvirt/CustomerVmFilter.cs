namespace DeCloud.NodeAgent.Infrastructure.Libvirt;

/// <summary>
/// What a customer VM may send and receive on the bridge that all VMs of a node share.
/// It reaches the host and the internet, but no other VM: not directly, not by a detour
/// through the host or a system VM, and not by broadcast.
///
/// libvirt puts these rules on the VM's own network port whenever it starts the VM, also
/// when the machine boots before the agent runs. It refuses to start a VM whose filter is
/// missing.
/// </summary>
internal static class CustomerVmFilter
{
    public const string Name = "decloud-customer";

    // The parts of libvirt's "clean-traffic" that stop a VM from using another MAC or IP
    // address, without its part that lets every IPv4 packet in: a neighbour could send
    // packets for other addresses, such as those of containers inside this VM.
    //
    // The lowest priority number comes first. The fixed uuid lets libvirt replace the
    // filter; running VMs get a changed one at once.
    public const string Xml = """
        <filter name='decloud-customer' chain='root'>
          <uuid>5d1c0f0e-7f5b-4f0e-9a55-3f0f6a1f3c21</uuid>
          <filterref filter='no-mac-spoofing'/>
          <filterref filter='no-ip-spoofing'/>
          <filterref filter='no-arp-spoofing'/>
          <!-- out: the host, asking for an address, and everything beyond the bridge -->
          <rule action='accept' direction='out' priority='-690'><ip dstipaddr='$DHCPSERVER'/></rule>
          <rule action='accept' direction='out' priority='-690'><ip dstipaddr='255.255.255.255' protocol='udp' dstportstart='67'/></rule>
          <rule action='drop' direction='out' priority='-680'><ip dstipaddr='192.168.122.0' dstipmask='24'/></rule>
          <rule action='drop' direction='out' priority='-680'><ip dstipaddr='224.0.0.0' dstipmask='3'/></rule>
          <rule action='accept' direction='out' priority='-650'><mac protocolid='ipv4'/></rule>
          <!-- in: only what is meant for this VM's own address -->
          <rule action='accept' direction='in' priority='-650'><ip dstipaddr='$IP'/></rule>
          <rule action='accept' direction='in' priority='-650'><ip srcipaddr='$DHCPSERVER' protocol='udp' srcportstart='67'/></rule>
          <rule action='accept' direction='inout' priority='-500'><mac protocolid='arp'/></rule>
          <filterref filter='no-other-l2-traffic'/>
          <filterref filter='qemu-announce-self'/>
        </filter>
        """;
}
