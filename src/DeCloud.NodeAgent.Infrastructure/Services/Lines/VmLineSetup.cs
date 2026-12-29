using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.Shared.Contracts;

namespace DeCloud.NodeAgent.Infrastructure.Services.Lines;

/// <summary>Sets up the private lines inside one running VM.</summary>
public interface IVmLineSetup
{
    /// <summary>
    /// Makes the VM's lines what they are to be, if they aren't yet, and says how they are.
    /// Throws if the VM's helper program doesn't answer.
    /// </summary>
    Task<VmLinesReport> SyncAsync(string vmId, VmLines wanted, CancellationToken ct);
}

/// <summary>
/// WireGuard inside the VM, set up through its guest agent with the tools of the VM's own
/// system (wg-quick, nft). The VM itself knows what it was last set up with, so nothing has to
/// be remembered here, and lines come back by themselves when the VM boots.
/// </summary>
public sealed partial class VmLineSetup(IQmpClient guest) : IVmLineSetup
{
    /// <summary>The port of WireGuard inside every VM. The orchestrator opens it to the outside.</summary>
    public const int ListenPort = 51871;

    /// <summary>How a VM reaches its own node. It can't reach another VM there directly.</summary>
    private const string ThisNode = "192.168.122.1";

    private static readonly TimeSpan LookTime = TimeSpan.FromSeconds(20);
    private static readonly TimeSpan SetUpTime = TimeSpan.FromMinutes(10); // it may have to install WireGuard

    public async Task<VmLinesReport> SyncAsync(string vmId, VmLines wanted, CancellationToken ct)
    {
        if (wanted.Address == null)
        {
            var (left, said) = await guest.RunInGuestAsync(vmId, TakeAway, SetUpTime, ct);
            return new VmLinesReport(null, [], left == 0 ? null : ProblemIn(said));
        }

        var files = new Files(wanted);
        var look = await LookAsync(vmId, ct);
        if (look.Id == files.Id) return new VmLinesReport(look.PublicKey, look.Up, null);

        var (exitCode, output) = await guest.RunInGuestAsync(vmId, SetUp(files), SetUpTime, ct);
        look = await LookAsync(vmId, ct);
        return new VmLinesReport(look.PublicKey, look.Up, exitCode == 0 ? null : ProblemIn(output));
    }

    private sealed record Look(string? Id, string? PublicKey, List<string> Up);

    private async Task<Look> LookAsync(string vmId, CancellationToken ct)
    {
        var (_, output) = await guest.RunInGuestAsync(vmId, HowItIs, LookTime, ct);
        var said = output.Split('\n').Select(line => line.Split(' ', 2)).Where(l => l.Length == 2)
            .ToLookup(l => l[0], l => l[1].Trim());
        return new Look(said["id"].FirstOrDefault(), said["key"].FirstOrDefault(IsKey), said["up"].Where(IsKey).ToList());
    }

    private static string ProblemIn(string output)
    {
        var last = output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).LastOrDefault() ?? "";
        return $"Private connections could not be set up in this VM: {(last.Length > 200 ? last[..200] : last)}";
    }

    /// <summary>What a VM is set up with. The same lines always give the same files.</summary>
    internal sealed class Files
    {
        public string Config { get; } // without the VM's secret key, which stays in the VM
        public string Firewall { get; }
        public string Hosts { get; }

        /// <summary>One for each login that another VM has here: its key, user, port and the two scripts.</summary>
        public string Logins { get; }

        /// <summary>For the programs in this VM. A line "password" becomes the password that goes with the key.</summary>
        public string Calls { get; }
        public string Id { get; }

        /// <summary>The values end up in a script that runs as root, so each must be what it claims to be.</summary>
        public Files(VmLines lines)
        {
            StringBuilder config = new(), firewall = new(), hosts = new(), logins = new(), calls = new();
            // 1280: whole packets still fit when a relay's tunnel wraps them once more.
            config.Append($"Address = {Ip(lines.Address)}/32\nListenPort = {ListenPort}\nMTU = 1280\nPreUp = nft -f /etc/wireguard/decloud.nft\n");
            // Before Docker rewrites the port of a container (dstnat), so that it counts as well.
            firewall.Append("""
                table inet decloud
                delete table inet decloud
                table inet decloud {
                  chain lines {
                    type filter hook prerouting priority mangle
                    iifname "decloud" ct state established,related accept

                """);
            foreach (var peer in lines.Peers)
            {
                var address = Ip(peer.Address);
                if (!IsKey(peer.PublicKey)) throw new FormatException("Not a WireGuard key");
                config.Append($"\n[Peer]\nPublicKey = {peer.PublicKey}\nAllowedIPs = {address}/32\n");
                if (peer.Port is { } port)
                    config.Append($"Endpoint = {(peer.Host == null ? ThisNode : Ip(peer.Host))}:{Port(port)}\nPersistentKeepalive = 25\n");
                foreach (var open in peer.Open)
                {
                    firewall.Append($"    iifname \"decloud\" ip saddr {address} {(open.Protocol is "tcp" or "udp" ? open.Protocol : throw new FormatException("Unknown protocol"))} dport {Port(open.Port)} accept\n");
                    if (open.Login is { } login)
                        logins.Append($"{peer.PublicKey} {User(login.User)} {open.Port} {Encoded(login.Create)} {Encoded(login.Remove)}\n");
                }
                foreach (var call in peer.Name == null ? [] : peer.Calls)
                {
                    var prefix = $"{peer.Name.Replace(".internal", "").Replace('-', '_').Replace('.', '_').ToUpperInvariant()}_{Port(call.Port)}";
                    calls.Append($"set {prefix}_HOST={peer.Name}\nset {prefix}_ADDRESS={address}\nset {prefix}_PORT={call.Port}\n");
                    foreach (var (name, value) in call.Values ?? [])
                        calls.Append($"set {prefix}_{(Word().IsMatch(name) ? name : throw new FormatException("Not a name"))}={(Word().IsMatch(value) ? value : throw new FormatException("Not a value"))}\n");
                    if (call.User != null)
                        calls.Append($"set {prefix}_USER={User(call.User)}\npassword {prefix}_PASSWORD {peer.PublicKey} {call.User} {call.Port}\n");
                }
                if (peer.Name != null)
                    hosts.Append($"{address} {(HostName().IsMatch(peer.Name) ? peer.Name : throw new FormatException("Not a name"))} # decloud\n");
            }
            firewall.Append("    iifname \"decloud\" drop\n  }\n}\n");
            (Config, Firewall, Hosts, Logins, Calls) =
                (config.ToString(), firewall.ToString(), hosts.ToString(), logins.ToString(), calls.ToString());
            Id = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(Config + Firewall + Hosts + Logins + Calls)));
        }

        private static string Ip(string? value) =>
            IPAddress.TryParse(value, out var ip) && ip.AddressFamily == AddressFamily.InterNetwork
                ? ip.ToString() : throw new FormatException("Not an IPv4 address");

        private static string User(string value) => Word().IsMatch(value) ? value : throw new FormatException("Not a user name");

        private static int Port(int value) => value is > 0 and < 65536 ? value : throw new FormatException("Not a port");
    }

    [GeneratedRegex(@"^[A-Za-z0-9+/]{43}=\z")]
    private static partial Regex Key();
    private static bool IsKey(string? value) => value != null && Key().IsMatch(value);

    [GeneratedRegex(@"^[a-z0-9]([a-z0-9.-]{0,98}[a-z0-9])?\z")]
    private static partial Regex HostName();

    [GeneratedRegex(@"^[A-Za-z0-9_]{1,60}\z")]
    private static partial Regex Word();

    // A line that carries nothing is still renewed every two minutes, because the calling VM
    // sends a sign of life every 25 seconds.
    private const string HowItIs = """
        cd /etc/wireguard 2>/dev/null && command -v wg >/dev/null || exit 0
        [ -s decloud.key ] && echo "key $(wg pubkey <decloud.key)"
        # Another program in the VM may have emptied the firewall: then it is set up again.
        ip link show decloud >/dev/null 2>&1 && nft list table inet decloud >/dev/null 2>&1 || exit 0
        [ -s decloud.id ] && echo "id $(cat decloud.id)"
        now=$(date +%s)
        wg show decloud latest-handshakes | while read -r key at; do
          [ $((now - at)) -lt 180 ] && echo "up $key"
        done
        exit 0
        """;

    private const string TakeAway = """
        command -v wg-quick >/dev/null && wg-quick down decloud
        command -v nft >/dev/null && nft delete table inet decloud
        if [ -s /etc/wireguard/decloud.logins ]; then
          while read -r key user port create remove; do
            echo "$remove" | base64 -d | LINE_USER=$user sh || exit 1
          done </etc/wireguard/decloud.logins
        fi
        rm -f /etc/decloud/connections.env
        command -v systemctl >/dev/null && systemctl disable -q wg-quick@decloud
        rm -f /etc/wireguard/decloud.* /etc/local.d/decloud.start
        for hosts in /etc/hosts /etc/cloud/templates/hosts.*.tmpl; do
          [ -e "$hosts" ] && left=$(grep -v '# decloud$' "$hosts") && printf '%s\n' "$left" >"$hosts"
        done
        exit 0
        """;

    /// <summary>
    /// A change of lines that are up doesn't touch the ones that stay. The id is written last:
    /// after a failure the next look finds none, and it is done again.
    /// </summary>
    internal static string SetUp(Files files) => $$"""
        set -e
        if ! command -v wg-quick >/dev/null || ! command -v nft >/dev/null || ! command -v openssl >/dev/null; then
          if command -v apt-get >/dev/null; then
            export DEBIAN_FRONTEND=noninteractive
            apt-get -o DPkg::Lock::Timeout=300 -q update </dev/null
            apt-get -o DPkg::Lock::Timeout=300 -qy --no-install-recommends install wireguard-tools nftables openssl </dev/null
          elif command -v dnf >/dev/null; then dnf -qy install wireguard-tools nftables openssl </dev/null
          elif command -v apk >/dev/null; then apk add -q wireguard-tools nftables openssl
          else echo "WireGuard is not installed, and this system has no apt, dnf or apk"; exit 1; fi
        fi
        umask 077; mkdir -p /etc/wireguard; cd /etc/wireguard; rm -f decloud.id
        [ -s decloud.key ] || { wg genkey >decloud.new; mv decloud.new decloud.key; }
        { printf '[Interface]\nPrivateKey = '; cat decloud.key; echo {{Encoded(files.Config)}} | base64 -d; } >decloud.conf
        echo {{Encoded(files.Firewall)}} | base64 -d >decloud.nft
        if ip link show decloud >/dev/null 2>&1; then
          nft -f decloud.nft
          wg-quick strip decloud >decloud.live
          wg syncconf decloud decloud.live
          rm -f decloud.live
          for ip in $(wg show decloud allowed-ips | cut -f2); do ip -4 route replace "$ip" dev decloud; done
        else
          wg-quick up decloud
        fi
        if command -v systemctl >/dev/null; then systemctl enable -q wg-quick@decloud
        elif command -v rc-update >/dev/null; then
          # Alpine: not every version brings a service for wg-quick.
          echo 'wg-quick up decloud' >/etc/local.d/decloud.start; chmod 755 /etc/local.d/decloud.start
          rc-update -q add local default
        fi
        # cloud-init may write /etc/hosts anew at every start, from its template.
        for hosts in /etc/hosts /etc/cloud/templates/hosts.*.tmpl; do
          [ -e "$hosts" ] || continue
          { grep -v '# decloud$' "$hosts" || true; echo {{Encoded(files.Hosts)}} | base64 -d; } >decloud.hosts
          cat decloud.hosts >"$hosts"; rm -f decloud.hosts
        done

        # The password of a login comes from the keys of the two VMs: each has its own secret half
        # and the other's public one, and both arrive at the same secret (X25519, as WireGuard does).
        password() { # password <public key of the other VM> <user> <port>
          { printf '\060\056\002\001\000\060\005\006\003\053\145\156\004\042\004\040'; base64 -d <decloud.key; } >decloud.own
          { printf '\060\052\060\005\006\003\053\145\156\003\041\000'; echo "$1" | base64 -d; } >decloud.other
          openssl pkeyutl -derive -inkey decloud.own -keyform DER -peerkey decloud.other -peerform DER -out decloud.shared
          [ "$(wc -c <decloud.shared)" -eq 32 ]
          printf 'decloud login %s %s' "$2" "$3" >>decloud.shared
          PASSWORD=$(sha256sum <decloud.shared | cut -c1-40)
          rm -f decloud.own decloud.other decloud.shared
        }
        echo {{Encoded(files.Logins)}} | base64 -d >decloud.logins.new
        [ -e decloud.logins ] || : >decloud.logins
        while read -r key user port create remove; do
          grep -q " $user $port " decloud.logins.new || echo "$remove" | base64 -d | LINE_USER=$user sh
        done <decloud.logins
        cat decloud.logins.new >>decloud.logins # both, until all is done: so that none is forgotten
        while read -r key user port create remove; do
          password "$key" "$user" "$port"
          echo "$create" | base64 -d >decloud.create
          LINE_USER=$user LINE_PASSWORD=$PASSWORD sh decloud.create </dev/null
          rm -f decloud.create
        done <decloud.logins.new
        mv decloud.logins.new decloud.logins

        mkdir -p /etc/decloud
        echo {{Encoded(files.Calls)}} | base64 -d >decloud.calls
        : >decloud.env
        while read -r what value key user port; do
          if [ "$what" = password ]; then password "$key" "$user" "$port"; value="$value=$PASSWORD"; fi
          echo "$value" >>decloud.env
        done <decloud.calls
        if [ -s decloud.env ]; then mv decloud.env /etc/decloud/connections.env; else rm -f decloud.env /etc/decloud/connections.env; fi
        rm -f decloud.calls
        echo {{files.Id}} >decloud.id
        """;

    private static string Encoded(string text) => Convert.ToBase64String(Encoding.UTF8.GetBytes(text));
}
