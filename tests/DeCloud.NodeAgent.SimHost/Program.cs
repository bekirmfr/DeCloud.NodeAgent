using DeCloud.NodeAgent.SimHost;

// =============================================================================
// DeCloud simulated node: the real NodeAgent with in-memory VMs and networking.
// Test environment only (see README.md). Configuration is the agent's own
// (OrchestratorClient:BaseUrl, Node:PublicIp, Node:Name, ...) plus the Sim section.
// =============================================================================

// `local-call METHOD PATH [BODY]`: what the decloud CLI does on a real node.
if (args.Length > 0 && args[0] == "local-call")
    return await LocalCall.RunAsync(args[1..]);

var config = new ConfigurationBuilder()
    .AddEnvironmentVariables()
    .AddCommandLine(args)
    .Build();

using var loggerFactory = LoggerFactory.Create(b => b.AddSimpleConsole(o => o.SingleLine = true));
var log = loggerFactory.CreateLogger("SimHost");

var sim = config.GetSection("Sim").Get<SimOptions>() ?? new SimOptions();
var orchestratorUrl = config["OrchestratorClient:BaseUrl"];
if (string.IsNullOrWhiteSpace(sim.OperatorPrivateKey) || string.IsNullOrWhiteSpace(orchestratorUrl))
{
    log.LogCritical("Sim__OperatorPrivateKey and OrchestratorClient__BaseUrl are required.");
    return 2;
}

// The operator wallet is derived from the key, so the two can never disagree.
var operatorWallet = new Nethereum.Signer.EthECKey(sim.OperatorPrivateKey).GetPublicAddress();
Environment.SetEnvironmentVariable("OrchestratorClient__WalletAddress", operatorWallet);

// Host files install.sh would create (each simulated node is its own container).
NodeProvisioning.EnsureHostFiles(log);

using var cts = new CancellationTokenSource(TimeSpan.FromMinutes(3));
await OperatorDeclaration.WriteAsync(
    orchestratorUrl!, sim.OperatorPrivateKey,
    country: (config["Node:Country"] ?? "ZZ").ToUpperInvariant(),
    region: config["Node:Region"] ?? "default",
    log, cts.Token);

log.LogInformation("Sim: starting node agent (wallet {Wallet})", operatorWallet);
return SimAgentHost.Run(args);
