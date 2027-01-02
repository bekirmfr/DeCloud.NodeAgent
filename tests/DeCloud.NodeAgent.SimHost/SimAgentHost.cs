using DeCloud.NodeAgent.Infrastructure.Services.Snapshots;
using DeCloud.NodeAgent.Services;
using System.Diagnostics;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Exports;
using DeCloud.NodeAgent.Infrastructure.Services.Lines;
using DeCloud.NodeAgent.Infrastructure.Services.SystemVm;
using DeCloud.NodeAgent.Infrastructure.Services.Upgrades;
using DeCloud.NodeAgent.SimHost.Fakes;

namespace DeCloud.NodeAgent.SimHost;

/// <summary>
/// Runs the real NodeAgent entry point (its own Program.cs, unchanged, in this
/// process) and swaps only what touches the host: hypervisor, networking, firewall,
/// hardware probes and shell.
///
/// How the swap gets in: every .NET host announces itself on the
/// "Microsoft.Extensions.Hosting" DiagnosticListener with a "HostBuilding" event
/// just before it builds its service provider. That is the same public hook
/// WebApplicationFactory and the EF Core tools use. A ConfigureServices callback
/// added there runs after all of Program.cs's registrations, so registrations
/// here replace the agent's. The agent then starts normally with Kestrel on its
/// configured port: one host, one set of background services.
/// </summary>
public static class SimAgentHost
{
    /// <summary>
    /// Background services that exist only to manage real host resources
    /// (libvirt domains, guest agents, WireGuard interfaces, iptables, GPU daemon,
    /// lazysync over the DHT VM). Removed, not faked: in the simulation there is
    /// nothing for them to manage. A host-touching path that is not listed here
    /// reaches the RefusingCommandExecutor and shows up in the logs.
    /// </summary>
    private static readonly HashSet<string> HostOnlyBackgroundServices = new(StringComparer.Ordinal)
    {
        "VmManagerInitializationService",   // needs concrete LibvirtVmManager
        "DiskLimitStarter",                  // qemu-img, virsh
        "GpuProxyStartupService",
        "SystemVmWatchdogService",           // virsh, ip
        "VmReadinessMonitor",                // virsh qemu-agent-command; fake VMs report readiness themselves
        "VmHealthService",                   // virsh, iptables
        "WireGuardConfigManager",            // wg, wg-quick, ip
        "PortForwardingReconciliationService",
        "OrphanedPortCleanupService",
        "LazysyncDaemon",                    // reads VM disks; SimulatedReplication reports in its place
    };

    /// <summary>Runs the agent until it shuts down (Ctrl+C / SIGTERM). Returns its exit code.</summary>
    public static int Run(string[] args)
    {
        var swapped = 0;
        using var subscription = DiagnosticListener.AllListeners.Subscribe(new Observer<DiagnosticListener>(listener =>
        {
            if (listener.Name != "Microsoft.Extensions.Hosting") return;
            listener.Subscribe(new Observer<KeyValuePair<string, object?>>(evt =>
            {
                if (evt.Key == "HostBuilding" && evt.Value is IHostBuilder builder &&
                    Interlocked.Increment(ref swapped) == 1)
                {
                    builder.ConfigureServices((_, services) => Swap(services));
                }
            }));
        }));

        var entryPoint = typeof(DeCloud.NodeAgent.Services.HeartbeatService).Assembly.EntryPoint
            ?? throw new InvalidOperationException("NodeAgent assembly has no entry point");
        var result = entryPoint.Invoke(null, new object[] { args });

        if (swapped != 1)
            throw new InvalidOperationException($"Expected exactly one NodeAgent host, saw {swapped}");
        return result is int code ? code : 0;
    }

    private static void Swap(IServiceCollection services)
    {
        Replace<IVmManager, SimulatedVmManager>(services);
        Replace<IResourceDiscoveryService, SimulatedResourceDiscovery>(services);
        Replace<INetworkManager, NoopNetworkManager>(services);
        Replace<INatRuleManager, NoopNatRuleManager>(services);
        Replace<IPortForwardingManager, NoopPortForwardingManager>(services);
        Replace<ICommandExecutor, RefusingCommandExecutor>(services);
        Replace<IVmImageMaker, SimulatedImageMaker>(services);
        Replace<IVmLineSetup, SimulatedLineSetup>(services);
        Replace<IVmUpgradeScripts, SimulatedUpgradeScripts>(services);

        foreach (var d in services
                     .Where(d => d.ServiceType == typeof(IHostedService) &&
                                 d.ImplementationType is { } t &&
                                 HostOnlyBackgroundServices.Contains(t.Name))
                     .ToList())
        {
            services.Remove(d);
        }

        // No watchdog here, so nothing to repair first.
        var repaired = new StartupRepair();
        repaired.Finish();
        services.AddSingleton(repaired);

        services.AddOptions<SimOptions>().BindConfiguration("Sim");
        services.AddTransient<SimulatedLine>();
        services.AddHttpClient<NetworkSpeedTest>().AddHttpMessageHandler<SimulatedLine>();
        // Nothing here has a real line to measure, and the public server is not for tests.
        services.AddHttpClient<DownloadProbe>().ConfigurePrimaryHttpMessageHandler(() => new NoServer());
        services.AddHostedService(sp => (SimulatedVmManager)sp.GetRequiredService<IVmManager>());
        Replace<ISnapshotMaker, SimulatedReplication>(services);
        services.AddHostedService(sp => (SimulatedReplication)sp.GetRequiredService<ISnapshotMaker>());
    }

    private sealed class NoServer : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.NotFound));
    }

    private static void Replace<TService, TImpl>(IServiceCollection services)
        where TService : class where TImpl : class, TService
    {
        foreach (var d in services.Where(d => d.ServiceType == typeof(TService)).ToList())
            services.Remove(d);
        services.AddSingleton<TService, TImpl>();
    }

    private sealed class Observer<T>(Action<T> onNext) : IObserver<T>
    {
        public void OnNext(T value) => onNext(value);
        public void OnError(Exception error) { }
        public void OnCompleted() { }
    }
}
