using DeCloud.NodeAgent.Infrastructure.Services.Snapshots;
using DeCloud.NodeAgent.Security;
using DeCloud.Shared.Models;
using Microsoft.AspNetCore.Mvc;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// Snapshots of the VMs on this node. The orchestrator checks who asks, and keeps the list of
/// them; here they only exist while they are taken or a disk is built from one.
/// </summary>
[AllowCallers(AgentCaller.Local | AgentCaller.Orchestrator)]
[ApiController]
[Route("api/vms/{vmId}/snapshots/{id}")]
public class VmSnapshotController(VmSnapshots snapshots) : ControllerBase
{
    [HttpPost]
    public ActionResult<SnapshotWork> Take(string vmId, string id) => Answer(() => snapshots.Take(vmId, id));

    [HttpGet]
    public ActionResult<SnapshotWork> Taken(string vmId, string id) => snapshots.Get(vmId, id, buildsDisk: false);

    /// <summary>Builds the disk that the VM can be started with to go back.</summary>
    [HttpPost("disk")]
    public ActionResult<SnapshotWork> BuildDisk(string vmId, string id, SnapshotSource source) =>
        source.Id == id ? Answer(() => snapshots.BuildDisk(vmId, source)) : BadRequest();

    [HttpGet("disk")]
    public ActionResult<SnapshotWork> Built(string vmId, string id) => snapshots.Get(vmId, id, buildsDisk: true);

    private ActionResult<SnapshotWork> Answer(Func<SnapshotWork> ask)
    {
        try { return ask(); }
        catch (KeyNotFoundException ex) { return NotFound(new { error = ex.Message }); }
        catch (SnapshotException ex) { return Conflict(new { error = ex.Message }); }
    }
}
