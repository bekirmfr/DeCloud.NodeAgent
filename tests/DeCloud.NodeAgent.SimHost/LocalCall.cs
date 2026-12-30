using System.Text;

namespace DeCloud.NodeAgent.SimHost;

/// <summary>
/// Stands in for the decloud CLI inside a simulated node: one HTTP call to the
/// agent through its socket for this machine's tools, as the real CLI makes it.
/// Endpoints for this machine only (evaluate, the VM API, ...) refuse the same
/// call made over the network, from 127.0.0.1 included.
///
///   docker exec &lt;node&gt; dotnet DeCloud.NodeAgent.SimHost.dll local-call POST /api/orchestrator/evaluate '{}'
///
/// Prints the response body; exit code 0 for a 2xx answer, 1 otherwise.
/// </summary>
public static class LocalCall
{
    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("usage: local-call METHOD PATH [JSON-BODY]");
            return 2;
        }

        using var http = new HttpClient(new SocketsHttpHandler
        {
            ConnectCallback = async (_, cancel) =>
            {
                var socket = new System.Net.Sockets.Socket(System.Net.Sockets.AddressFamily.Unix,
                    System.Net.Sockets.SocketType.Stream, System.Net.Sockets.ProtocolType.Unspecified);
                await socket.ConnectAsync(new System.Net.Sockets.UnixDomainSocketEndPoint(Security.LocalDoor.Path), cancel);
                return new System.Net.Sockets.NetworkStream(socket, ownsSocket: true);
            },
        }) { BaseAddress = new Uri("http://localhost") };
        var request = new HttpRequestMessage(new HttpMethod(args[0].ToUpperInvariant()), args[1]);
        if (args.Length > 2)
            request.Content = new StringContent(args[2], Encoding.UTF8, "application/json");

        var response = await http.SendAsync(request);
        Console.WriteLine(await response.Content.ReadAsStringAsync());
        if (!response.IsSuccessStatusCode)
            Console.Error.WriteLine($"HTTP {(int)response.StatusCode}");
        return response.IsSuccessStatusCode ? 0 : 1;
    }
}
