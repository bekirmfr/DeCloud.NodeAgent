using System.Net;

namespace DeCloud.NodeAgent.Services;

/// <summary>
/// Whether this node reaches the internet: asks services that answer with the caller's address.
/// It has its own HTTP client, because the orchestrator's carries this node's login key.
/// </summary>
public sealed class InternetCheck(HttpClient http, ILogger<InternetCheck> logger)
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);
    private static readonly string[] Services = ["https://api.ipify.org", "https://icanhazip.com", "https://ifconfig.me/ip"];

    public async Task<bool> IsReachableAsync(CancellationToken ct)
    {
        foreach (var service in Services)
        {
            try
            {
                using var timer = CancellationTokenSource.CreateLinkedTokenSource(ct);
                timer.CancelAfter(Patience);
                if (IPAddress.TryParse((await http.GetStringAsync(service, timer.Token)).Trim(), out _)) return true;
            }
            catch (Exception ex) when (ex is HttpRequestException or OperationCanceledException)
            {
                logger.LogDebug(ex, "{Service} didn't answer, trying the next one", service);
            }
        }

        logger.LogWarning("No internet connectivity - all public IP services unreachable");
        return false;
    }
}
