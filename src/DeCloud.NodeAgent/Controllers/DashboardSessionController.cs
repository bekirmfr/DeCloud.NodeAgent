using DeCloud.NodeAgent.Security;
using Microsoft.AspNetCore.Mvc;

namespace DeCloud.NodeAgent.Controllers;

/// <summary>
/// Sign-in of the web dashboard with the node owner's wallet (<see cref="DashboardSignIn"/>).
/// Open to a browser on this machine that has not signed in yet; that is its purpose.
/// </summary>
[ApiController]
[Route("api/dashboard/session")]
[AllowCallers(AgentCaller.Loopback | AgentCaller.Dashboard)]
public class DashboardSessionController(DashboardSignIn signIn) : ControllerBase
{
    public record SignInRequest(string? Nonce, string? Signature);

    /// <summary>Whether this browser is signed in, and if not, the text for the wallet to sign.</summary>
    [HttpGet]
    public IActionResult Get()
    {
        if (signIn.HasSession(Request.Cookies[DashboardSignIn.Cookie])) return Ok(new { signedIn = true });
        if (signIn.NewChallenge(Request.Host.Value!) is not { } challenge)
            return Ok(new { signedIn = false, owner = (string?)null });
        return Ok(new { signedIn = false, owner = signIn.Owner, nonce = challenge.Nonce, text = challenge.Text });
    }

    [HttpPost]
    public IActionResult Post([FromBody] SignInRequest request)
    {
        if (signIn.SignIn(request.Nonce, request.Signature) is not { } session)
            return Unauthorized(new { error = "This is not a fresh signature of the wallet that owns this node." });

        Response.Cookies.Append(DashboardSignIn.Cookie, session, new CookieOptions
        {
            HttpOnly = true,
            SameSite = SameSiteMode.Strict,
            Path = "/",
            MaxAge = DashboardSignIn.SessionLifetime,
        });
        return Ok(new { signedIn = true });
    }

    [HttpDelete]
    public IActionResult Delete()
    {
        signIn.SignOut(Request.Cookies[DashboardSignIn.Cookie]);
        Response.Cookies.Delete(DashboardSignIn.Cookie);
        return Ok(new { signedIn = false });
    }
}
