using System.Net;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Libvirt;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using DeCloud.Shared.Contracts;
using DeCloud.Shared.Enums;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

[Collection("Port 5090")]
public sealed class DataDiskTests : IDisposable
{
    private readonly string _storage = Directory.CreateTempSubdirectory("data-disk-").FullName;
    private readonly Mock<IObligationStateService> _obligations = new();
    private readonly VmRepository _repository;
    private readonly LibvirtVmManager _manager;
    private readonly Mock<ICommandExecutor> _commands = new();
    private readonly List<string> _run = [];
    private bool _diskCreationFails;
    private bool _filterFails;
    private long _virtualSize = 20L << 30;
    private const string SlowImage = "https://example.com/slow.img";

    private string DataDisk => Path.Combine(_storage, "data", "blockstore.qcow2");

    public DataDiskTests()
    {
        _commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, CancellationToken _) => Run(command, arguments));
        _commands
            .Setup(c => c.ExecuteAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string command, string arguments, TimeSpan _, CancellationToken _) => Run(command, arguments));

        var images = new Mock<IImageManager>();
        images.Setup(i => i.EnsureImageAvailableAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .Returns(async (string url, string _, CancellationToken ct) =>
            {
                if (url == SlowImage) await Task.Delay(Timeout.Infinite, ct);
                return new EnsureImageResult("/base.img", new string('a', 64));
            });
        images.Setup(i => i.CreateOverlayDiskAsync(It.IsAny<string>(), It.IsAny<string>(), It.IsAny<long>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync((string _, string vmId, long _, CancellationToken _) => Path.Combine(_storage, vmId, "disk.qcow2"));

        var cleaner = new Mock<ICloudInitCleaner>();
        cleaner.Setup(c => c.CleanAsync(It.IsAny<string>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new CloudInitCleanResult { Success = true, MethodUsed = CleanMethod.Skipped });

        var node = new Mock<INodeStateService>();
        node.Setup(n => n.IsFullyInitialized).Returns(true);
        node.Setup(n => n.SchedulingConfig).Returns(new AgentSchedulingConfig { Version = 1 });
        node.Setup(n => n.PerformanceEvaluation).Returns(new NodePerformanceEvaluation { TotalComputePoints = 16 });

        _repository = new VmRepository(Path.Combine(_storage, "vms.db"), NullLogger.Instance);
        _manager = new LibvirtVmManager(
            _commands.Object,
            images.Object,
            cleaner.Object,
            Options.Create(new LibvirtVmManagerOptions
            {
                VmStoragePath = _storage,
                ImageCachePath = Path.Combine(_storage, "images"),
                ReconcileOnStartup = false,
            }),
            _repository,
            node.Object,
            _obligations.Object, new Lazy<IOrchestratorClient>(Mock.Of<IOrchestratorClient>),
            new GpuProxyService(_commands.Object, Mock.Of<IResourceDiscoveryService>(), NullLogger<GpuProxyService>.Instance), VmDiskLimitsTests.Limits(_storage, 16),
            NullLogger<LibvirtVmManager>.Instance);
    }

    public void Dispose()
    {
        _repository.Dispose();
        SqliteConnection.ClearAllPools();
        Directory.Delete(_storage, recursive: true);
    }

    [Fact]
    public async Task TheNextVm_GetsTheDataOfTheDeletedOne()
    {
        var first = await CreateAsync(BlockStoreSpec());
        File.WriteAllText(DataDisk, "blocks");

        Assert.True((await _manager.DeleteVmAsync(first)).Success);
        var second = await CreateAsync(BlockStoreSpec());

        Assert.False(Directory.Exists(Path.Combine(_storage, first)));
        Assert.Equal("blocks", File.ReadAllText(DataDisk));
        Assert.Equal(new[] { Path.Combine(_storage, second, "disk.qcow2"), DataDisk }, DisksOf(second));
        // This option can also delete the data disk.
        Assert.DoesNotContain(_run, c => c.Contains("--remove-all-storage"));
    }

    [Theory]
    [InlineData(10, 20, true)]  // the node now offers more: the disk grows
    [InlineData(20, 20, false)]
    [InlineData(40, 20, false)] // it offers less: shrinking would cut off blocks
    public async Task AnExistingDataDisk_OnlyGrows(long hasGb, long wantsGb, bool grows)
    {
        var first = await CreateAsync(BlockStoreSpec());
        await _manager.DeleteVmAsync(first);
        _virtualSize = hasGb << 30;
        var spec = BlockStoreSpec();
        spec.DataDiskBytes = wantsGb << 30;

        await CreateAsync(spec);

        Assert.Equal(grows, _run.Contains($"qemu-img resize \"{DataDisk}\" {wantsGb << 30}"));
        // What the node reports as used.
        Assert.Equal(Math.Max(hasGb, wantsGb) << 30, spec.DataDiskBytes);
    }

    [Fact]
    public async Task OtherVms_HaveNoDataDisk()
    {
        var spec = BlockStoreSpec();
        spec.Role = VmRole.Dht;
        spec.DataDiskBytes = 0;

        var id = await CreateAsync(spec);

        Assert.Single(DisksOf(id));
        Assert.False(Directory.Exists(Path.Combine(_storage, "data")));
    }

    [Fact]
    public async Task WithoutItsDataDisk_TheVmIsNotCreated()
    {
        _diskCreationFails = true;

        var result = await _manager.CreateVmAsync(BlockStoreSpec());

        Assert.False(result.Success);
        Assert.False(File.Exists(DataDisk));
        Assert.DoesNotContain(_run, c => c.StartsWith("virsh define"));
    }

    /// <summary>
    /// A node also deletes its VM after that moved to another one. The blocks are a copy of it
    /// then, so what becomes of them is for the store to say. Of a VM without copies nothing
    /// stays; the store refuses to delete blocks without the key of its node.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public async Task DeletingAVm_DeletesItsBlocks_OnlyIfItHasNoCopies(int copies)
    {
        _obligations.Setup(o => o.GetStateJsonAsync("blockstore", It.IsAny<CancellationToken>()))
            .ReturnsAsync(JsonSerializer.Serialize(new BlockStoreObligationState { AuthToken = "key" }, JsonOptions.Wire));
        using var store = new HttpListener { Prefixes = { "http://127.0.0.1:5090/" } };
        store.Start();
        var asked = Task.Run(async () =>
        {
            var call = await store.GetContextAsync();
            call.Response.StatusCode = 204;
            call.Response.Close();
            return $"{call.Request.HttpMethod} {call.Request.Url!.AbsolutePath} {call.Request.Headers["Authorization"]}";
        });
        var storeVm = await CreateAsync(BlockStoreSpec());
        var running = (await _manager.GetVmAsync(storeVm))!;
        running.Spec.IpAddress = "127.0.0.1";
        running.Status = VmStatus.Running;
        var spec = CustomerSpec();
        spec.ReplicationFactor = copies;
        var customer = await CreateAsync(spec);

        Assert.True((await _manager.DeleteVmAsync(customer)).Success);

        if (copies == 0)
            Assert.Equal($"DELETE /owners/{customer} Bearer key", await asked.WaitAsync(TimeSpan.FromSeconds(10)));
        else
            Assert.False(asked.IsCompleted); // DeleteVmAsync would have waited for the answer
    }

    /// <summary>
    /// A customer VM may use only the address it got from the host and reaches no other VM;
    /// the relay forwards packets of others.
    /// </summary>
    [Fact]
    public async Task OnlyCustomerVms_GetTheAddressFilter()
    {
        var customer = FilterOf(await CreateAsync(CustomerSpec()));
        Assert.Equal("decloud-customer", customer?.Attribute("filter")?.Value);
        Assert.Equal(new[] { "CTRL_IP_LEARNING=dhcp", "DHCPSERVER=192.168.122.1" },
            customer!.Elements("parameter").Select(p => $"{p.Attribute("name")!.Value}={p.Attribute("value")!.Value}"));

        Assert.Null(FilterOf(await CreateAsync(BlockStoreSpec())));
    }

    [Fact]
    public async Task ACustomerVm_IsNotCreated_WhenItCantBeSeparatedFromTheOthers()
    {
        _filterFails = true;

        var result = await _manager.CreateVmAsync(CustomerSpec());

        Assert.Equal("NETWORK_FILTER_FAILED", result.ErrorCode);
        Assert.DoesNotContain(_run, c => c.StartsWith("virsh define") || c.StartsWith("virsh start"));
        await CreateAsync(BlockStoreSpec()); // system VMs don't use the filter
    }

    [Fact]
    public async Task ASlowDownload_HoldsUpNoOtherVm_AndADeletionEndsIt()
    {
        var slow = CustomerSpec();
        slow.BaseImageUrl = SlowImage;
        var creation = _manager.CreateVmAsync(slow);

        await CreateAsync(CustomerSpec()).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.False(creation.IsCompleted);

        Assert.True((await _manager.DeleteVmAsync(slow.Id).WaitAsync(TimeSpan.FromSeconds(10))).Success);
        Assert.False((await creation).Success);
        Assert.DoesNotContain(_manager.GetAllVms(), v => v.VmId == slow.Id);
        Assert.False(Directory.Exists(Path.Combine(_storage, slow.Id)));
        Assert.DoesNotContain(_run, c => c.Contains($"start {slow.Id}"));
    }

    private XElement? FilterOf(string vmId) =>
        XDocument.Load(Path.Combine(_storage, vmId, "domain.xml")).Descendants("interface").Single().Element("filterref");

    private static VmSpec CustomerSpec()
    {
        var spec = BlockStoreSpec();
        spec.Category = VmCategory.Tenant;
        spec.Role = VmRole.General;
        spec.DataDiskBytes = 0;
        return spec;
    }

    private static VmSpec BlockStoreSpec() => new()
    {
        Id = Guid.NewGuid().ToString(),
        Name = "blockstore",
        Category = VmCategory.System,
        Role = VmRole.BlockStore,
        BaseImageUrl = "https://example.com/base.img",
        CloudInitUserData = "#cloud-config\n",
        ComputePointCost = 1,
        DataDiskBytes = 20L * 1024 * 1024 * 1024,
    };

    private async Task<string> CreateAsync(VmSpec spec)
    {
        var result = await _manager.CreateVmAsync(spec);
        Assert.True(result.Success, result.ErrorMessage);
        return spec.Id;
    }

    private string[] DisksOf(string vmId) =>
        XDocument.Load(Path.Combine(_storage, vmId, "domain.xml")).Descendants("disk")
            .Where(d => d.Attribute("device")!.Value == "disk")
            .Select(d => d.Element("source")!.Attribute("file")!.Value)
            .ToArray();

    [Fact]
    public async Task OnlyACustomersVm_HasADiskLimit_AndOnlyOnItsDisk()
    {
        var spec = CustomerSpec(); // 1 of the node's 16 points: a quarter of the disk
        var customer = XDocument.Load(Path.Combine(_storage, await CreateAsync(spec), "domain.xml"));
        var system = XDocument.Load(Path.Combine(_storage, await CreateAsync(BlockStoreSpec()), "domain.xml"));

        var limit = Assert.Single(customer.Descendants("iotune"));
        Assert.Equal("vda", limit.Parent!.Element("target")!.Attribute("dev")!.Value);
        Assert.Equal(("26214400", "500"), (limit.Element("total_bytes_sec")!.Value, limit.Element("total_iops_sec")!.Value));
        Assert.Empty(system.Descendants("iotune"));
    }

    /// <summary>A card passed through whole needs the VM's memory to stay in place.</summary>
    [Fact]
    public async Task ACustomersVm_GivesFreeMemoryBack_UnlessItHasAWholeGraphicsCard()
    {
        var withCard = CustomerSpec();
        withCard.GpuPciAddress = "0000:01:00.0";

        Assert.Equal("on", FreePagesOf(await CreateAsync(CustomerSpec())));
        Assert.Null(FreePagesOf(await CreateAsync(withCard)));
        Assert.Null(FreePagesOf(await CreateAsync(BlockStoreSpec())));
    }

    private string? FreePagesOf(string vmId) =>
        XDocument.Load(Path.Combine(_storage, vmId, "domain.xml")).Descendants("memballoon").SingleOrDefault()
            ?.Attribute("freePageReporting")?.Value;

    /// <summary>Every command succeeds, and the ones that make a file make it.</summary>
    private CommandResult Run(string command, string arguments)
    {
        _run.Add($"{command} {arguments}");
        if (command == "qemu-img" && _diskCreationFails)
            return new CommandResult { ExitCode = 1, StandardError = "no space left" };

        if (arguments.StartsWith("nwfilter-define") && _filterFails)
            return new CommandResult { ExitCode = 1, StandardError = "no such filter" };

        if (command == "qemu-img" && arguments.StartsWith("info"))
            return new CommandResult { StandardOutput = $$"""{"virtual-size": {{_virtualSize}}}""" };

        var made = command switch
        {
            "qemu-img" => Regex.Match(arguments, "^create -f qcow2 \"([^\"]+)\""),
            "genisoimage" => Regex.Match(arguments, "-output \"?([^\" ]+)"),
            _ => System.Text.RegularExpressions.Match.Empty,
        };
        if (made.Success) File.WriteAllText(made.Groups[1].Value, "");
        return new CommandResult();
    }
}
