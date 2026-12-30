using System.Collections.Concurrent;
using System.Security.Cryptography;
using DeCloud.NodeAgent.Core.Interfaces;
using Nethereum.Signer;

namespace DeCloud.NodeAgent.Security;

/// <summary>
/// Sign-in to the web dashboard with the wallet this node was registered with. The node
/// already knows that wallet and anyone can check a wallet's signature, so no password
/// or key is created for it. The node writes the text to sign itself, with a number it
/// hands out once; the browser only sends the signature back.
/// Sessions and numbers live in memory only: a restart of the node program signs
/// everyone out.
/// </summary>
public sealed class DashboardSignIn(INodeMetadataService node, TimeProvider clock)
{
    public const string Cookie = "decloud_dashboard";

    public static readonly TimeSpan ChallengeLifetime = TimeSpan.FromMinutes(5);
    public static readonly TimeSpan SessionLifetime = TimeSpan.FromHours(12);

    /// <summary>More open challenges or sessions than this: the oldest go. Nobody honest needs more.</summary>
    private const int Limit = 64;

    private readonly ConcurrentDictionary<string, (string Text, DateTimeOffset Until)> _challenges = new();
    private readonly ConcurrentDictionary<string, DateTimeOffset> _sessions = new();

    /// <summary>The wallet that may sign in, or null when this node has none.</summary>
    public string? Owner
    {
        get
        {
            var wallet = node.WalletAddress;
            return string.IsNullOrWhiteSpace(wallet) || wallet.Trim('0', 'x', 'X').Length == 0 ? null : wallet;
        }
    }

    /// <summary>
    /// The names a browser on this machine uses for it. Under any other name the request
    /// comes from a web page that pointed its own name at 127.0.0.1.
    /// </summary>
    public static bool IsOwnName(string? host) =>
        host is "localhost" or "127.0.0.1" or "[::1]" or "::1";

    /// <summary>
    /// A text for the owner's wallet to sign, good once and for a few minutes. It is a
    /// standard "Sign-In with Ethereum" text, so the wallet shows it as a sign-in and warns
    /// when a page of another name asks for it. Null when the node has no owner wallet.
    /// </summary>
    public (string Nonce, string Text)? NewChallenge(string host)
    {
        if (Owner is not { } owner) return null;
        var now = clock.GetUtcNow();
        Trim(_challenges, c => c.Until, now);

        var nonce = Convert.ToHexString(RandomNumberGenerator.GetBytes(16)).ToLowerInvariant();
        var text =
            $"{host} wants you to sign in with your Ethereum account:\n{owner}\n\n" +
            $"Sign in to the dashboard of DeCloud node {node.Name}.\n\n" +
            $"URI: http://{host}\nVersion: 1\nChain ID: 1\nNonce: {nonce}\n" +
            $"Issued At: {now:yyyy-MM-ddTHH:mm:ssZ}";
        _challenges[nonce] = (text, now + ChallengeLifetime);
        return (nonce, text);
    }

    /// <summary>
    /// Takes the signature for a challenge. The challenge is spent whatever the outcome.
    /// Returns a new session, or null when the signature isn't the owner's.
    /// </summary>
    public string? SignIn(string? nonce, string? signature)
    {
        if (string.IsNullOrEmpty(nonce) || string.IsNullOrEmpty(signature)) return null;
        if (!_challenges.TryRemove(nonce, out var challenge)) return null;
        var now = clock.GetUtcNow();
        if (challenge.Until < now || Owner is not { } owner) return null;

        string signer;
        try { signer = new EthereumMessageSigner().EncodeUTF8AndEcRecover(challenge.Text, signature); }
        catch { return null; } // not a signature at all
        if (!string.Equals(signer, owner, StringComparison.OrdinalIgnoreCase)) return null;

        Trim(_sessions, until => until, now);
        var session = Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant();
        _sessions[session] = now + SessionLifetime;
        return session;
    }

    public bool HasSession(string? session) =>
        !string.IsNullOrEmpty(session) && _sessions.TryGetValue(session, out var until) && until >= clock.GetUtcNow();

    public void SignOut(string? session)
    {
        if (!string.IsNullOrEmpty(session)) _sessions.TryRemove(session, out _);
    }

    /// <summary>Drops what has run out and, past the limit, the entries that run out first.</summary>
    private static void Trim<T>(ConcurrentDictionary<string, T> entries, Func<T, DateTimeOffset> until, DateTimeOffset now)
    {
        foreach (var entry in entries.Where(e => until(e.Value) < now)) entries.TryRemove(entry.Key, out _);
        foreach (var entry in entries.OrderBy(e => until(e.Value)).Take(Math.Max(0, entries.Count - Limit + 1)))
            entries.TryRemove(entry.Key, out _);
    }
}
