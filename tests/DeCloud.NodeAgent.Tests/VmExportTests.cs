using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.Qmp;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.NodeAgent.Infrastructure.Services.Exports;
using DeCloud.NodeAgent.Infrastructure.Services.Resilience;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

/// <summary>Owners can download an image of their VM.</summary>
public sealed class VmExportTests : IDisposable
{
    private const string VmId = "fe342fc0-0000-0000-0000-000000000000";
    private readonly string _storage = Directory.CreateTempSubdirectory("vm-export-").FullName;
    private readonly VmInstance _vm = new()
    {
        VmId = VmId, Status = VmStatus.Running, Spec = new VmSpec { Id = VmId, Name = "vm", DiskBytes = 8 << 20 }
    };
    private readonly Clock _clock = new();
    private readonly Maker _maker = new();
    private readonly VmExporter _exporter;

    public VmExportTests()
    {
        Directory.CreateDirectory(Path.Combine(_storage, VmId));
        _exporter = Exporter();
    }

    public void Dispose()
    {
        SqliteConnection.ClearAllPools();
        Directory.Delete(_storage, recursive: true);
    }

    [Fact]
    public async Task Image_IsKeptForThreeDays()
    {
        Assert.Equal(VmExportState.None, _exporter.Get(VmId).State);
        _exporter.Start(VmId);
        Assert.Equal(VmExportState.Preparing, _exporter.Get(VmId).State);
        Assert.Throws<VmExportException>(() => _exporter.Delete(VmId));

        await _exporter.MakeAsync(VmId, default);

        var made = _exporter.Get(VmId);
        Assert.Equal((VmExportState.Ready, 5L, "52:54:00:00:00:01"), (made.State, made.SizeBytes, made.MacAddress));
        Assert.Equal(Convert.ToHexString(SHA256.HashData("image"u8)).ToLowerInvariant(), made.Sha256);
        Assert.Equal(VmExportState.Ready, Exporter().Get(VmId).State); // the agent restarted

        _clock.Now += VmExporter.Kept - TimeSpan.FromMinutes(1);
        _exporter.DeleteLeftovers();
        Assert.NotNull(_exporter.Open(VmId));
        _clock.Now += TimeSpan.FromMinutes(1);
        Assert.Null(_exporter.Open(VmId));
        _exporter.DeleteLeftovers();
        Assert.Empty(Directory.GetFiles(_storage, "*", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task HeldVm_GivesNothingAway()
    {
        _exporter.Start(VmId);
        await _exporter.MakeAsync(VmId, default);
        _vm.ComplianceHold = true;

        Assert.Null(_exporter.Open(VmId));
        Assert.Throws<VmExportException>(() => _exporter.Start(VmId));
    }

    [Fact]
    public async Task Failure_IsToldAndCanBeTriedAgain()
    {
        _maker.Fails = new VmExportException("no room");
        _exporter.Start(VmId);
        await _exporter.MakeAsync(VmId, default);
        Assert.Equal((VmExportState.Failed, "no room"), (_exporter.Get(VmId).State, _exporter.Get(VmId).Error));

        _maker.Fails = new IOException("/var/lib/secret");
        _exporter.Start(VmId);
        await _exporter.MakeAsync(VmId, default);
        Assert.DoesNotContain("secret", _exporter.Get(VmId).Error);

        _maker.Fails = null;
        _exporter.Start(VmId);
        await _exporter.MakeAsync(VmId, default);
        Assert.Equal(VmExportState.Ready, _exporter.Get(VmId).State);
    }

    [Fact]
    public async Task WhatAStoppedAgentLeft_IsDeleted()
    {
        File.WriteAllText(In("export.qcow2.part"), "half");
        File.WriteAllText(In("export.qcow2"), "without a description");

        await _exporter.StartAsync(default);
        _exporter.Start(VmId);
        while (_exporter.Get(VmId).State != VmExportState.Ready) await Task.Delay(20).WaitAsync(TimeSpan.FromSeconds(10));
        await _exporter.StopAsync(default);

        Assert.False(File.Exists(In("export.qcow2.part")));
        Assert.Equal("image", File.ReadAllText(In("export.qcow2")));
    }

    [Fact]
    public async Task BrokenDownload_GoesOnWhereItStopped()
    {
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { ContentRootPath = _storage }); // without the agent's settings
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton(_exporter);
        builder.Services.AddControllers().AddApplicationPart(typeof(VmExportController).Assembly)
            .ConfigureApplicationPartManager(parts => parts.FeatureProviders.Add(new OnlyExports()));
        await using var app = builder.Build();
        app.MapControllers();
        await app.StartAsync();
        using var http = new HttpClient
        {
            BaseAddress = new Uri(app.Urls.Single() + $"/api/vms/{VmId}/")
        };

        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync("export/file")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync("../unknown/export")).StatusCode);
        Assert.Equal(VmExportState.Preparing, (await (await http.PostAsync("export", null)).Content.ReadFromJsonAsync<VmExport>())!.State);
        await _exporter.MakeAsync(VmId, default);

        var whole = await http.GetAsync("export/file");
        Assert.Equal("image", await whole.Content.ReadAsStringAsync());
        using var rest = new HttpRequestMessage(HttpMethod.Get, "export/file");
        rest.Headers.Range = new RangeHeaderValue(3, null);
        rest.Headers.IfRange = new RangeConditionHeaderValue(whole.Headers.ETag!);
        var answer = await http.SendAsync(rest);
        Assert.Equal((HttpStatusCode.PartialContent, "ge"), (answer.StatusCode, await answer.Content.ReadAsStringAsync()));

        // The orchestrator names the image that the owner asked for.
        using var other = new HttpRequestMessage(HttpMethod.Get, "export/file");
        other.Headers.IfMatch.Add(new EntityTagHeaderValue("\"another\""));
        Assert.Equal(HttpStatusCode.PreconditionFailed, (await http.SendAsync(other)).StatusCode);

        await http.DeleteAsync("export");
        Assert.Equal(HttpStatusCode.NotFound, (await http.GetAsync("export/file")).StatusCode);
    }

    /// <summary>With the real qemu-img: a disk on top of a base image becomes one file of its own.</summary>
    [Fact]
    public async Task ImageOfAStoppedVm_NeedsNothingElse()
    {
        FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", In("base.qcow2"), "8M");
        FrozenDiskTests.Run("qemu-io", "-c", "write -P 5 0 1M", In("base.qcow2"));
        FrozenDiskTests.Run("qemu-img", "create", "-f", "qcow2", "-b", In("base.qcow2"), "-F", "qcow2", In("disk.qcow2"));
        FrozenDiskTests.Run("qemu-io", "-c", "write -P 6 2M 1M", In("disk.qcow2"));
        _vm.Status = VmStatus.Stopped;
        using var repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        await repository.SaveVmAsync(_vm);

        var commands = new Mock<ICommandExecutor>();
        commands.Setup(c => c.ExecuteAsync("ip", It.IsAny<string>(), It.IsAny<CancellationToken>())).ReturnsAsync(new CommandResult());
        commands.Setup(c => c.ExecuteAsync("virsh", It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CommandResult { StandardOutput = " vnet3  network  default  virtio  52:54:00:AB:CD:EF" });
        var resources = new Mock<IResourceDiscoveryService>();
        resources.Setup(r => r.GetFreeDiskBytes(_storage)).Returns(1L << 30);
        var options = Options.Create(new LibvirtVmManagerOptions
        {
            VmStoragePath = _storage, ImageCachePath = Path.Combine(_storage, "images"), ReconcileOnStartup = false,
        });
        var manager = new LibvirtVmManager(
            commands.Object, Mock.Of<IImageManager>(), Mock.Of<ICloudInitCleaner>(), options, repository,
            Mock.Of<Core.Interfaces.State.INodeStateService>(),
            Mock.Of<Core.Interfaces.State.IObligationStateService>(), new Lazy<IOrchestratorClient>(Mock.Of<IOrchestratorClient>),
            new GpuProxyService(commands.Object, resources.Object, NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 16), NullLogger<LibvirtVmManager>.Instance);
        await manager.InitializeAsync();
        var maker = new VmImageMaker(
            manager, new VmDiskFreezer(commands.Object, Mock.Of<IQmpClient>(), options, VmDiskLimitsTests.Limits(_storage, 16), NullLogger<VmDiskFreezer>.Instance), resources.Object, options);

        Assert.Equal("52:54:00:ab:cd:ef", await maker.MakeAsync(manager.GetAllVms().Single(), In("image"), default));

        Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(In("image")));
        // The other VMs keep the room that they were promised.
        manager.GetAllVms().Single().Spec.DiskBytes = 1L << 40;
        await Assert.ThrowsAsync<VmExportException>(() => maker.MakeAsync(manager.GetAllVms().Single(), In("another"), default));

        File.Delete(In("base.qcow2"));
        FrozenDiskTests.Run("qemu-io", "-f", "qcow2", "-r", "-c", "read -P 5 0 1M", "-c", "read -P 6 2M 1M", "-c", "read -P 0 3M 5M", In("image"));
    }

    private string In(string file) => Path.Combine(_storage, VmId, file);

    private VmExporter Exporter()
    {
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.GetAllVms(null, null)).Returns([_vm]);
        return new VmExporter(vms.Object, _maker, Options.Create(new LibvirtVmManagerOptions { VmStoragePath = _storage }),
            NullLogger<VmExporter>.Instance, _clock);
    }

    private sealed class Maker : IVmImageMaker
    {
        public Exception? Fails;

        public async Task<string?> MakeAsync(VmInstance vm, string path, CancellationToken ct)
        {
            await File.WriteAllTextAsync(path, "image", ct);
            return Fails == null ? "52:54:00:00:00:01" : throw Fails;
        }
    }

    private sealed class Clock : TimeProvider
    {
        public DateTimeOffset Now = DateTimeOffset.UtcNow;
        public override DateTimeOffset GetUtcNow() => Now;
    }

    /// <summary>The agent's other controllers need the whole agent.</summary>
    private sealed class OnlyExports :
        Microsoft.AspNetCore.Mvc.ApplicationParts.IApplicationFeatureProvider<Microsoft.AspNetCore.Mvc.Controllers.ControllerFeature>
    {
        public void PopulateFeature(
            IEnumerable<Microsoft.AspNetCore.Mvc.ApplicationParts.ApplicationPart> parts,
            Microsoft.AspNetCore.Mvc.Controllers.ControllerFeature feature)
        {
            foreach (var other in feature.Controllers.Where(c => c.AsType() != typeof(VmExportController)).ToList())
                feature.Controllers.Remove(other);
        }
    }
}
