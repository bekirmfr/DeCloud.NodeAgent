using DeCloud.NodeAgent.Infrastructure.Services.Exports;
using DeCloud.NodeAgent.Security;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Net.Http.Headers;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// The image of a VM for its owner. The orchestrator checks who asks, and passes the image on.
/// </summary>
[AllowCallers(AgentCaller.Local | AgentCaller.Orchestrator)]
[ApiController]
[Route("api/vms/{vmId}/export")]
public class VmExportController(VmExporter exporter) : ControllerBase
{
    [HttpGet]
    public ActionResult<VmExport> Get(string vmId) => Answer(vmId, () => { });

    [HttpPost]
    public ActionResult<VmExport> Start(string vmId) => Answer(vmId, () => exporter.Start(vmId));

    [HttpDelete]
    public ActionResult<VmExport> Delete(string vmId) => Answer(vmId, () => exporter.Delete(vmId));

    /// <summary>In parts too (Range), so that a broken download can go on.</summary>
    [HttpGet("file")]
    public IActionResult Download(string vmId)
    {
        try
        {
            if (exporter.Open(vmId) is not { } image) return NotFound(new { error = "There is no image of this VM" });
            return PhysicalFile(image.Path, "application/octet-stream", image.About.CreatedAt,
                new EntityTagHeaderValue($"\"{image.About.Sha256}\""), enableRangeProcessing: true);
        }
        catch (KeyNotFoundException ex)
        {
            return NotFound(new { error = ex.Message });
        }
    }

    private ActionResult<VmExport> Answer(string vmId, Action change)
    {
        try
        {
            change();
            return exporter.Get(vmId);
        }
        catch (KeyNotFoundException ex)
        {
            return NotFound(new { error = ex.Message });
        }
        catch (VmExportException ex)
        {
            return Conflict(new { error = ex.Message });
        }
    }
}
