using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Interfaces.SystemVm;
using DeCloud.Shared.Json;
using DeCloud.NodeAgent.Core.Settings;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Network;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Lines;
using DeCloud.NodeAgent.Infrastructure.Services.Upgrades;
using DeCloud.NodeAgent.Infrastructure.Services.Auth;
using DeCloud.NodeAgent.Infrastructure.Services.CloudInit;
using DeCloud.NodeAgent.Infrastructure.Services.Exports;
using DeCloud.NodeAgent.Infrastructure.Services.Snapshots;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.NodeAgent.Infrastructure.Services.State;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.NodeAgent.Services;
using Microsoft.Extensions.Options;
using System.Runtime.InteropServices;
using DeCloud.NodeAgent.Infrastructure.Services.Compliance;

var builder = WebApplication.CreateBuilder(args);

// Operator settings — written exclusively by 'decloud configure'.
// Survives updates (install.sh never touches this file).
// Added after the default sources so operator values override appsettings.
builder.Configuration.AddJsonFile(
    "/etc/decloud/settings.json", optional: true, reloadOnChange: true);

// HTTPS for calls from the network (the orchestrator and its Caddy). Port 5100
// (Kestrel config) stays plain HTTP for this machine and the VMs on its bridge.
var agentTls = DeCloud.NodeAgent.Security.AgentTls.LoadOrCreate(builder.Configuration);
builder.Services.AddSingleton(agentTls);
// This machine's own tools (the decloud CLI) come through a socket only root can
// open; 127.0.0.1 is trusted for nothing. See Security/AgentCallers.cs.
DeCloud.NodeAgent.Security.LocalDoor.Prepare();
builder.WebHost.ConfigureKestrel(kestrel =>
{
    kestrel.ListenAnyIP(agentTls.Port, listen => listen.UseHttps(agentTls.Certificate));
    DeCloud.NodeAgent.Security.LocalDoor.Listen(kestrel);
});
builder.Services.AddSingleton(TimeProvider.System);
builder.Services.AddSingleton<DeCloud.NodeAgent.Security.DashboardSignIn>();

// Configuration
builder.Services.Configure<LibvirtVmManagerOptions>(
    builder.Configuration.GetSection("Libvirt"));
builder.Services.Configure<ImageManagerOptions>(
    builder.Configuration.GetSection("Images"));
builder.Services.Configure<WireGuardOptions>(
    builder.Configuration.GetSection("WireGuard"));
builder.Services.Configure<HeartbeatOptions>(
    builder.Configuration.GetSection("Heartbeat"));
builder.Services.Configure<CommandProcessorOptions>(
    builder.Configuration.GetSection("CommandProcessor"));
builder.Services.Configure<OrchestratorClientOptions>(
    builder.Configuration.GetSection("OrchestratorClient"));
builder.Services.Configure<PortSecurityOptions>(
    builder.Configuration.GetSection("PortSecurity"));
builder.Services.Configure<AuditLogOptions>(
    builder.Configuration.GetSection("AuditLog"));

// =====================================================
// GenericProxyController Configuration
// =====================================================
// Configure ProxySettings for GenericProxyController
// Note: GenericProxyController has sensible defaults and works without this,
// but this allows runtime customization via appsettings.json
builder.Services.Configure<ProxySettings>(
    builder.Configuration.GetSection("ProxySettings"));

// =====================================================
// HTTP Clients
// =====================================================
builder.Services.ConfigureHttpJsonOptions(options =>
{
    var wire = JsonOptions.Wire;
    options.SerializerOptions.PropertyNamingPolicy = wire.PropertyNamingPolicy;
    options.SerializerOptions.PropertyNameCaseInsensitive = wire.PropertyNameCaseInsensitive;
    options.SerializerOptions.DefaultIgnoreCondition = wire.DefaultIgnoreCondition;
});
// COUPLED: these two registrations must stay in sync. AddHttpClient<TConcrete>()
// registers TConcrete with typed-client wiring; the AddSingleton<TInterface>
// forwarding factory below depends on that concrete registration being resolvable.
// Switching the AddHttpClient line to the two-arg form `<TInterface, TConcrete>`
// will compile but crash at startup — the two-arg form does not register
// TConcrete as a service. See the OrchestratorClient registration for the
// canonical pattern.
// No limit here: PatientDownload gives up when nothing arrives any more.
builder.Services.AddHttpClient<ImageManager>()
    .ConfigureHttpClient(client =>
    {
        client.Timeout = Timeout.InfiniteTimeSpan;
        client.DefaultRequestHeaders.UserAgent.ParseAdd("DeCloud-NodeAgent/1.0");
    });
builder.Services.AddTransient(sp => new TimeBySizeHandler(
    sp.GetRequiredService<IOptions<OrchestratorClientOptions>>().Value.Timeout));
builder.Services.AddHttpClient<OrchestratorClient>()
    .ConfigureHttpClient(client => client.Timeout = Timeout.InfiniteTimeSpan) // TimeBySizeHandler sets it
    .AddHttpMessageHandler<TimeBySizeHandler>();
// Not through TimeBySizeHandler, which holds whole answers in memory.
builder.Services.AddHttpClient<NetworkSpeedTest>(client => client.Timeout = Timeout.InfiniteTimeSpan);
builder.Services.AddHttpClient<ProcessorTest>(client => client.Timeout = Timeout.InfiniteTimeSpan);
builder.Services.AddHttpClient<InternetCheck>();

// HttpClient for VM proxy (used by InternalProxyController and GenericProxyController)
// Both controllers share this named HttpClient for proxying to VMs
builder.Services.AddHttpClient("VmProxy", client =>
{
    client.Timeout = TimeSpan.FromSeconds(30);
})
.ConfigurePrimaryHttpMessageHandler(() => new HttpClientHandler
{
    AllowAutoRedirect = false,
    UseCookies = false
});

// Large artifact downloads (binaries up to several hundred MB).
builder.Services.AddHttpClient("ArtifactDownload", client =>
{
    client.Timeout = Timeout.InfiniteTimeSpan; // PatientDownload gives up when nothing arrives any more
    client.DefaultRequestHeaders.UserAgent.ParseAdd("DeCloud-NodeAgent/1.0");
});

// =====================================================
// In-Memory Queues
// =====================================================
builder.Services.AddSingleton<CommandQueue>();

// =====================================================
// Core Services
// =====================================================
builder.Services.AddSingleton<INodeMetadataService, NodeMetadataService>();
builder.Services.AddSingleton<INodeStateService, NodeStateService>();
builder.Services.AddSingleton<ICommandExecutor, CommandExecutor>();
builder.Services.AddSingleton<INatRuleManager, NatRuleManager>();
builder.Services.AddSingleton<IResourceDiscoveryService, ResourceDiscoveryService>();
builder.Services.AddSingleton<IImageManager>(sp =>
    sp.GetRequiredService<ImageManager>());
builder.Services.AddSingleton<IOrchestratorClient>(sp =>
    sp.GetRequiredService<OrchestratorClient>());

// =====================================================
// Port Mapping Repository (Smart Port Allocation)
// =====================================================
builder.Services.AddSingleton<PortMappingRepository>(sp =>
{
    var options = sp.GetRequiredService<IOptions<LibvirtVmManagerOptions>>().Value;
    var logger = sp.GetRequiredService<ILogger<PortMappingRepository>>();

    // Check if running on Windows
    var isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
        System.Runtime.InteropServices.OSPlatform.Windows);

    if (isWindows)
    {
        logger.LogWarning("Running on Windows - PortMappingRepository will not be used");
        var tempPath = Path.Combine(Path.GetTempPath(), "decloud-port-mappings-dummy.db");
        return new PortMappingRepository(tempPath, logger);
    }

    var dbPath = Path.Combine(options.VmStoragePath, "port-mappings.db");
    return new PortMappingRepository(dbPath, logger);
});

// =====================================================
// Obligation State Repository
// Stores system VM identity (Ed25519 keys, WireGuard keys,
// auth tokens) in SQLite so identity survives VM redeploys.
// SECURITY: DB file is enforced to 0600 permissions at init.
// =====================================================
builder.Services.AddSingleton<ObligationStateRepository>(sp =>
{
    var options = sp.GetRequiredService<IOptions<LibvirtVmManagerOptions>>().Value;
    var logger = sp.GetRequiredService<ILogger<ObligationStateRepository>>();

    var isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
    if (isWindows)
    {
        // Windows dev path — obligation state is never used in production there.
        var tempPath = Path.Combine(Path.GetTempPath(), "decloud-obligation-state-dummy.db");
        logger.LogWarning("Running on Windows — ObligationStateRepository using temp path");
        return new ObligationStateRepository(tempPath, logger);
    }

    var dbPath = Path.Combine(options.VmStoragePath, "obligation-state.db");
    return new ObligationStateRepository(dbPath, logger);
});

// =====================================================
// Artifact Cache Service
// Caches template artifacts (binaries, scripts, configs)
// locally. Serves over virbr0 to VMs at cloud-init time.
// SECURITY: only HTTPS source URLs; SHA256 verified on download.
// =====================================================
builder.Services.AddSingleton<IArtifactCacheService>(sp =>
{
    var options = sp.GetRequiredService<IOptions<LibvirtVmManagerOptions>>().Value;
    var logger = sp.GetRequiredService<ILogger<ArtifactCacheService>>();

    var httpClient = new HttpClient
    {
        Timeout = TimeSpan.FromMinutes(10),
    };
    httpClient.DefaultRequestHeaders.UserAgent.ParseAdd("DeCloud-NodeAgent/1.0");

    var isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
    var cacheDir = isWindows
        ? Path.Combine(Path.GetTempPath(), "decloud-artifact-cache")
        : Path.Combine(options.VmStoragePath, "artifact-cache");

    return new ArtifactCacheService(cacheDir, httpClient, logger);
});

// =====================================================
// Obligation State Service
// Business logic: version-based conflict resolution,
// role validation, and security logging guardrails.
// =====================================================
builder.Services.AddSingleton<IObligationStateService, ObligationStateService>();
builder.Services.AddSingleton<IRealityProjection, RealityProjection>();
builder.Services.AddHttpClient<INodeRelayConfigProvider, NodeRelayConfigProvider>(client =>
{
    client.Timeout = TimeSpan.FromSeconds(5);
});
builder.Services.AddSingleton<ISystemVmService, SystemVmService>();

// =====================================================
// Smart Port Allocation Services
// =====================================================
builder.Services.AddSingleton<IPortPoolManager, PortPoolManager>();
builder.Services.AddSingleton<IPortForwardingManager, PortForwardingManager>();

// =====================================================
// VM Repository with Encryption Support
// =====================================================
builder.Services.AddSingleton<VmRepository>(sp =>
{
    var options = sp.GetRequiredService<IOptions<LibvirtVmManagerOptions>>().Value;
    var logger = sp.GetRequiredService<ILogger<VmRepository>>();
    var config = sp.GetRequiredService<IConfiguration>();

    // Check if running on Windows
    var isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
        System.Runtime.InteropServices.OSPlatform.Windows);

    if (isWindows)
    {
        logger.LogWarning("Running on Windows - VmRepository will not be used");
        var tempPath = Path.Combine(Path.GetTempPath(), "decloud-dummy.db");
        return new VmRepository(tempPath, logger);
    }

    var dbPath = Path.Combine(options.VmStoragePath, "vms.db");
    string? encryptionKey = null;

    try
    {
        // Get wallet address from configuration
        var walletAddress = config.GetValue<string>("Orchestrator:WalletAddress");

        if (!string.IsNullOrEmpty(walletAddress))
        {
            // Generate deterministic encryption key using machine identifier + wallet
            // This ensures the same key is generated across node agent restarts
            var machineId = File.ReadAllText("/etc/machine-id").Trim();
            encryptionKey = VmRepository.GenerateEncryptionKey(machineId, walletAddress);

            logger.LogInformation(
                "✓ VmRepository encryption ENABLED (machine: {Machine}, wallet: {Wallet})",
                machineId,
                walletAddress.Substring(0, Math.Min(10, walletAddress.Length)) + "...");
        }
        else
        {
            logger.LogWarning(
                "⚠️  VmRepository encryption DISABLED - no wallet address configured. " +
                "VM data will be stored UNENCRYPTED in SQLite. " +
                "Set 'Orchestrator:WalletAddress' in appsettings.json to enable encryption.");
        }
    }
    catch (Exception ex)
    {
        logger.LogError(ex,
            "❌ Failed to generate encryption key - VmRepository will run UNENCRYPTED");
    }

    return new VmRepository(dbPath, logger, encryptionKey);
});

// =====================================================
// VM Manager with Repository Integration
// =====================================================
builder.Services.AddSingleton(sp => new Lazy<IOrchestratorClient>(sp.GetRequiredService<IOrchestratorClient>));
builder.Services.AddSingleton<CopyKeys>();
builder.Services.AddSingleton<VmDiskLimits>();
builder.Services.AddSingleton<LineSpeed>();
builder.Services.AddHttpClient<DownloadProbe>();
builder.Services.AddSingleton<LibvirtVmManager>();
builder.Services.AddSingleton<IVmManager>(sp => sp.GetRequiredService<LibvirtVmManager>());

// =====================================================
// GPU Proxy Service (host-side daemon for proxied GPU access via vsock)
// =====================================================
builder.Services.AddSingleton<GpuProxyService>();

// =====================================================
// Unified VM deploy pipeline (P2.5).
// Single prefetch + manager-dispatch path, called by both
// SystemVmReconciler.ActCreateAsync and CommandProcessorService.HandleCreateVmAsync.
// =====================================================
builder.Services.AddSingleton<IVmDeploymentPipeline, VmDeploymentPipeline>();

// =====================================================
// Network Services
// =====================================================
builder.Services.AddSingleton<INetworkManager, WireGuardNetworkManager>();
builder.Services.AddSingleton<ICloudInitCleaner, CloudInitCleaner>();
builder.Services.AddSingleton<IEphemeralSshKeyService, EphemeralSshKeyService>();
builder.Services.AddSingleton<IVmGuestDiagnostics, VmGuestDiagnostics>();

// =====================================================
// Background Services
// =====================================================
builder.Services.AddHostedService<AuthenticationManager>();
builder.Services.AddHostedService<HeartbeatService>();
builder.Services.AddHostedService<WireGuardConfigManager>();
builder.Services.AddHostedService<CommandProcessorService>();
builder.Services.AddHostedService<DatabaseMaintenanceService>();
builder.Services.AddHostedService<VmHealthService>();

// Initialize VM Manager on startup to load VMs from database
builder.Services.AddHostedService<VmManagerInitializationService>();
builder.Services.AddHostedService<DiskLimitStarter>();

// Restart any system VMs (Relay, DHT, BlockStore) that are shut off after a node restart.
// Must run after VmManagerInitializationService so the VM list is populated.
builder.Services.AddSingleton<StartupRepair>();
builder.Services.AddHostedService<SystemVmWatchdogService>();

// =====================================================
// system vm reconciler (node-side matrix — p6)
// runs create / delete decisions every 30 s using the
// (intent, reality, pending) matrix from system_vm_resilience_design.md.
// waits for the startup repair of systemvmwatchdogservice: virbr0 is active
// then, and the vms that can start have started.
// =====================================================
builder.Services.AddSingleton<IIntentComputation, IntentComputation>();
builder.Services.AddSingleton<IOutstandingCommands, OutstandingCommands>();
builder.Services.AddSingleton<SystemVmUpdater>();
builder.Services.AddHostedService<SystemVmReconciler>();

// Reconcile port forwarding rules on startup (Smart Port Allocation)
builder.Services.AddHostedService<PortForwardingReconciliationService>();

// Periodic cleanup of orphaned ports (hourly)
builder.Services.AddHostedService<OrphanedPortCleanupService>();

// Per-service VM readiness monitoring via qemu-guest-agent
builder.Services.AddHostedService<VmReadinessMonitor>();

// Private lines between VMs
builder.Services.AddSingleton<IVmLineSetup, VmLineSetup>();
builder.Services.AddHostedService<VmLineKeeper>();
builder.Services.AddHostedService<LineSharing>();
builder.Services.AddSingleton<IVmUpgradeScripts, VmUpgradeScripts>();
builder.Services.AddHostedService<VmUpgrader>();

// Auto-start GPU proxy daemon on non-IOMMU nodes with GPUs
builder.Services.AddHostedService<GpuProxyStartupService>();

// CSAM scanner seam (Phase 6 pass 1, Decisions 1/9/15) — honest null
// implementation until the real matcher (Microsoft CSAM Matching API) is
// wired. Enabled=false ⇒ every VM's scan state records NotScanned, never
// Clean, and no external surface may claim scanning coverage.
builder.Services.AddSingleton<ICsamScanner, NullCsamScanner>();

// Lazysync daemon — continuous overlay disk replication to local BlockStore VM
builder.Services.AddSingleton<IQmpClient, QmpClient>();
builder.Services.AddSingleton<VmDiskFreezer>();
builder.Services.AddHttpClient<LazysyncDaemon>()
    .ConfigureHttpClient(c => c.Timeout = TimeSpan.FromSeconds(30));
builder.Services.AddHostedService<LazysyncDaemon>();

// Images of VMs that their owners can download
builder.Services.AddSingleton<IVmImageMaker, VmImageMaker>();
builder.Services.AddSingleton<VmExporter>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<VmExporter>());

// Snapshots of VMs that their owners keep in the block stores
builder.Services.AddSingleton<ISnapshotMaker, SnapshotMaker>();
builder.Services.AddSingleton<VmSnapshots>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<VmSnapshots>());

// =====================================================
// Security services for port validation and auditing
// =====================================================

// Port security (validates ingress target ports)
builder.Services.AddSingleton<IPortSecurityService, PortSecurityService>();

// Security audit logging
builder.Services.AddSingleton<IAuditService, AuditService>();

// =====================================================
// API
// =====================================================
// Program.cs
builder.Services.AddControllers()
    .AddJsonOptions(options =>
    {
        var wire = JsonOptions.Wire;
        options.JsonSerializerOptions.PropertyNamingPolicy = wire.PropertyNamingPolicy;
        options.JsonSerializerOptions.PropertyNameCaseInsensitive = wire.PropertyNameCaseInsensitive;
        options.JsonSerializerOptions.DefaultIgnoreCondition = wire.DefaultIgnoreCondition;
    });
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(c =>
{
    c.SwaggerDoc("v1", new()
    {
        Title = "DeCloud Node Agent API",
        Version = "v1",
        Description = "Local API for managing VMs and monitoring node resources"
    });
});

var app = builder.Build();

var nodeMetadata = app.Services.GetRequiredService<INodeMetadataService>();
await nodeMetadata.InitializeAsync();

var orchestratorClient = app.Services.GetRequiredService<IOrchestratorClient>();
await orchestratorClient.InitializeAsync();
// In the background: `decloud` commands and VMs need this node's API, whether the orchestrator answers or not.
_ = orchestratorClient.FetchStateAsync(app.Lifetime.ApplicationStopping);

// =====================================================
// Startup Checks
// =====================================================
using (var scope = app.Services.CreateScope())
{
    var logger = scope.ServiceProvider.GetRequiredService<ILogger<Program>>();

    // Check cloud-init cleaner tools
    var cleaner = scope.ServiceProvider.GetRequiredService<ICloudInitCleaner>();
    var tools = await cleaner.CheckToolsAsync(CancellationToken.None);

    if (!tools.AnyToolAvailable)
    {
        logger.LogWarning(
            "⚠️  Cloud-init cleaning tools not found! VMs may boot with stale configuration. " +
            "Install 'virt-sysprep' or 'guestfs-tools' for best results.");
    }
    else
    {
        logger.LogInformation(
            "Cloud-init tools available: virt-customize={Virt}, guestmount={Guest}, qemu-nbd={Nbd}",
            tools.VirtCustomizeAvailable,
            tools.GuestMountAvailable,
            tools.QemuNbdAvailable);
    }

    // Platform check
    var isWindows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
        System.Runtime.InteropServices.OSPlatform.Windows);

    if (isWindows)
    {
        logger.LogWarning(
            "⚠️  Running on Windows - VM management disabled. " +
            "Deploy to Linux with KVM/libvirt for full functionality.");
    }

    // Verify VmRepository encryption status
    var repository = scope.ServiceProvider.GetRequiredService<VmRepository>();
    // Note: VmRepository doesn't expose encryption status, but logs will show it

    // =====================================================
    // Log GenericProxyController configuration
    // =====================================================
    try
    {
        var proxySettings = scope.ServiceProvider.GetService<IOptions<ProxySettings>>()?.Value;
        if (proxySettings != null && proxySettings.EnablePortWhitelist)
        {
            logger.LogInformation(
                "✓ GenericProxyController configured with {Count} allowed ports: {Ports}",
                proxySettings.AllowedPorts?.Count ?? 0,
                string.Join(", ", proxySettings.AllowedPorts ?? new List<int>()));
        }
        else
        {
            logger.LogInformation(
                "✓ GenericProxyController using default configuration (port whitelist: all ports)");
        }
    }
    catch (Exception ex)
    {
        logger.LogWarning(ex, "Could not load ProxySettings - using defaults");
    }
}

// =====================================================
// Middleware Pipeline
// =====================================================
// Enable request body buffering early so proxy can read POST bodies.
// Without this, middleware may consume the body and GenericProxyController sees empty body.
app.Use(async (context, next) =>
{
    context.Request.EnableBuffering();
    await next();
});
app.UseWebSockets(new WebSocketOptions
{
    KeepAliveInterval = TimeSpan.FromSeconds(120)
});
// Who may call what: this machine's tools, VMs on the bridge, the orchestrator,
// or the owner's browser on the web dashboard.
// Runs after routing (so it knows the endpoint) and before static files, which
// therefore serve this machine only. See Security/AgentCallers.cs.
app.UseMiddleware<DeCloud.NodeAgent.Security.AgentCallerMiddleware>();

// Swagger lists every endpoint and lets anyone try them: development only.
if (app.Environment.IsDevelopment())
{
    app.UseSwagger();
    app.UseSwaggerUI();
}

app.UseDefaultFiles();  // maps GET / → /wwwroot/index.html (but we override / in the controller)
app.UseStaticFiles();   // serves /wwwroot/* at their URL paths (CSS, JS assets if any)

app.MapControllers();

app.Run();

// =====================================================
// VM Manager Initialization Service
// =====================================================
/// <summary>
/// Background service that initializes the VM Manager on startup.
/// Uses BackgroundService (not IHostedService) so startup is non-blocking —
/// Kestrel binds the port immediately while VM reconciliation runs in the background.
/// </summary>
public class VmManagerInitializationService : BackgroundService
{
    private readonly LibvirtVmManager _vmManager;
    private readonly ILogger<VmManagerInitializationService> _logger;

    public VmManagerInitializationService(
        LibvirtVmManager vmManager,
        ILogger<VmManagerInitializationService> logger)
    {
        _vmManager = vmManager;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("Initializing VM Manager and loading state from database...");

        // Again until it works: the system VMs are left alone until the list is loaded.
        while (!_vmManager.IsVmListComplete)
        {
            try
            {
                using var cts = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
                cts.CancelAfter(TimeSpan.FromSeconds(60));

                await _vmManager.InitializeAsync(cts.Token);
                _logger.LogInformation("VM Manager initialization complete");
                return;
            }
            catch (OperationCanceledException) when (!stoppingToken.IsCancellationRequested)
            {
                _logger.LogWarning(
                    "VM Manager initialization timed out after 60s — trying again. " +
                    "Check libvirt connectivity (virsh list --all).");
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogError(ex, "Failed to initialize VM Manager — trying again");
            }

            await Task.Delay(TimeSpan.FromSeconds(10), stoppingToken);
        }
    }
}

// =====================================================
// GPU Proxy Daemon Auto-Start Service
// =====================================================
/// <summary>
/// Background service that auto-starts the GPU proxy daemon on nodes
/// that have GPU(s) but no IOMMU (i.e., proxy mode is required).
/// Runs once at startup so the daemon is ready before any VM boots.
/// </summary>
public class GpuProxyStartupService : BackgroundService
{
    private readonly GpuProxyService _gpuProxy;
    private readonly INodeStateService _nodeState;
    private readonly ILogger<GpuProxyStartupService> _logger;

    public GpuProxyStartupService(
        GpuProxyService gpuProxy,
        INodeStateService nodeState,
        ILogger<GpuProxyStartupService> logger)
    {
        _gpuProxy = gpuProxy;
        _nodeState = nodeState;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        // Wait for resource discovery to complete so we know the GPU/IOMMU state
        await _nodeState.WaitForDiscoveryAsync(stoppingToken);

        try
        {
            var started = await _gpuProxy.EnsureStartedAsync(stoppingToken);
            if (started)
            {
                _logger.LogInformation(
                    "GPU proxy daemon auto-started — node is in proxy mode (no IOMMU)");
            }
            else
            {
                // If not started, EnsureStartedAsync already logged the reason
                // (no GPU, IOMMU available, daemon binary missing, etc.)
                return;
            }

            // Health monitoring loop: periodically check if the daemon is
            // still alive and auto-restart with exponential backoff if it crashes.
            while (!stoppingToken.IsCancellationRequested)
            {
                await Task.Delay(TimeSpan.FromSeconds(10), stoppingToken);

                if (!await _gpuProxy.HealthCheckAsync(stoppingToken))
                {
                    _logger.LogWarning("GPU proxy daemon health check failed — attempting recovery");
                    await _gpuProxy.EnsureHealthyAsync(stoppingToken);
                }
            }
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
        {
            // Normal shutdown
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "GPU proxy daemon monitoring failed");
        }
    }

    public override async Task StopAsync(CancellationToken cancellationToken)
    {
        _logger.LogInformation("Stopping GPU proxy daemon...");
        await _gpuProxy.StopAsync(cancellationToken);
        await base.StopAsync(cancellationToken);
    }
}