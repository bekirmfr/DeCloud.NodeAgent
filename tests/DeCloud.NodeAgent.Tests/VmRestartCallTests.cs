using DeCloud.NodeAgent.Controllers;
using DeCloud.NodeAgent.Core.Interfaces;
using DeCloud.NodeAgent.Core.Models;
using DeCloud.Shared.Enums;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Moq;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public sealed class VmRestartCallTests
{
    /// <summary>The address that the terminal dashboard's R key calls (cli/dashboard/api/node_agent.py).</summary>
    [Fact]
    public async Task Restart_asks_the_VM_and_does_not_cut_its_power()
    {
        var vms = new Mock<IVmManager>();
        vms.Setup(v => v.RestartVmAsync("vm-1", false, It.IsAny<CancellationToken>()))
            .ReturnsAsync(VmOperationResult.Ok("vm-1", VmStatus.Running));

        // Not the agent's own appsettings.json, which names its real port.
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { ContentRootPath = Path.GetTempPath() });
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton(vms.Object);
        builder.Services.AddSingleton(Mock.Of<IVmGuestDiagnostics>());
        builder.Services.AddControllers().AddApplicationPart(typeof(VmsController).Assembly);
        await using var agent = builder.Build();
        agent.MapControllers();
        await agent.StartAsync();

        using var dashboard = new HttpClient { BaseAddress = new Uri(agent.Urls.Single()) };
        var answer = await dashboard.PostAsync("/api/vms/vm-1/restart", null);

        Assert.True(answer.IsSuccessStatusCode, $"answered {(int)answer.StatusCode}");
        vms.Verify(v => v.RestartVmAsync("vm-1", false, It.IsAny<CancellationToken>()), Times.Once);
    }
}
