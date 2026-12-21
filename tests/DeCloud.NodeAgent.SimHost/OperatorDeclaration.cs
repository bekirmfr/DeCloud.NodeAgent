using System.Net.Http.Json;
using System.Text.Json;
using DeCloud.Shared;
using Nethereum.Signer;

namespace DeCloud.NodeAgent.SimHost;

/// <summary>
/// Plays the operator's part of `decloud register`: fetch the current Terms of
/// Service from the orchestrator, build the node declaration, sign it with the
/// operator key, and write /etc/decloud/pending-auth for the real
/// AuthenticationManager to pick up.
///
/// The message text must match cli/cli-decloud-node create_signing_message()
/// (format defined in docs/NODE-LIFECYCLE.md section 2). The orchestrator checks the
/// signature, the timestamp window and the ToS version and hash lines.
/// </summary>
public static class OperatorDeclaration
{
    private const string PendingAuthFile = "/etc/decloud/pending-auth";

    public static async Task WriteAsync(
        string orchestratorUrl, string operatorPrivateKey, string country, string region,
        ILogger logger, CancellationToken ct)
    {
        var key = new EthECKey(operatorPrivateKey);
        var wallet = key.GetPublicAddress();
        var machineId = NodeIdGenerator.GetMachineId();
        var tos = await FetchTosAsync(orchestratorUrl, logger, ct);

        var timestamp = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");
        var message =
$"""
DeCloud Node Declaration

Country:    {country}
Region:     {region}
Machine ID: {machineId}
Wallet:     {wallet}
Terms of Service version: {tos.Version}
Terms of Service hash: {tos.Hash}
Timestamp:  {timestamp}

This signature attests that the operator of this wallet declares
the above DeCloud node to be located in the stated country and
network region, and that the operator has read and accepts the
DeCloud Terms of Service identified above. The orchestrator will
use this declaration for jurisdictional placement of tenant
workloads.
""".Replace("\r\n", "\n");

        var signature = new EthereumMessageSigner().EncodeUTF8AndSign(message, key);

        Directory.CreateDirectory(Path.GetDirectoryName(PendingAuthFile)!);
        var json = JsonSerializer.Serialize(new
        {
            walletAddress = wallet,
            signature,
            message,
            timestamp = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            machineId,
        });
        await File.WriteAllTextAsync(PendingAuthFile, json, ct);
        if (OperatingSystem.IsLinux())
            File.SetUnixFileMode(PendingAuthFile, UnixFileMode.UserRead | UnixFileMode.UserWrite);

        logger.LogInformation(
            "Sim: wrote signed node declaration for wallet {Wallet} (ToS {Version})", wallet, tos.Version);
    }

    private sealed record Tos(string Version, string Hash);

    /// <summary>GET /api/tos, retrying until the orchestrator is up.</summary>
    private static async Task<Tos> FetchTosAsync(string orchestratorUrl, ILogger logger, CancellationToken ct)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
        var url = $"{orchestratorUrl.TrimEnd('/')}/api/tos";
        for (var attempt = 1; ; attempt++)
        {
            try
            {
                using var doc = JsonDocument.Parse(await http.GetStringAsync(url, ct));
                var root = doc.RootElement;
                if (root.TryGetProperty("data", out var data)) root = data;   // ApiResponse envelope
                return new Tos(
                    root.GetProperty("version").GetString()!,
                    root.GetProperty("hash").GetString()!);
            }
            catch (Exception ex) when (!ct.IsCancellationRequested && attempt < 60)
            {
                logger.LogInformation("Sim: waiting for orchestrator at {Url} ({Error})", url, ex.Message);
                await Task.Delay(TimeSpan.FromSeconds(2), ct);
            }
        }
    }
}
