using System.Net.Http.Headers;
using System.Text.Json;
using DeCloud.NodeAgent.Core.Interfaces.State;
using DeCloud.Shared.Json;
using DeCloud.Shared.Models;

namespace DeCloud.NodeAgent.Infrastructure.Services.Resilience;

/// <summary>
/// The key of this node's block store. Everybody on the bridge and in the mesh reaches the
/// store's port 5090, so it lets only a caller with this key read, add or delete blocks.
/// </summary>
public static class BlockStoreKey
{
    /// <summary>Null while this node has no key yet: the store then refuses the request.</summary>
    public static async Task<AuthenticationHeaderValue?> GetBlockStoreKeyAsync(
        this IObligationStateService obligationState, CancellationToken ct = default)
    {
        var state = await obligationState.GetStateJsonAsync(ObligationRole.BlockStore, ct);
        var token = string.IsNullOrWhiteSpace(state)
            ? null
            : JsonSerializer.Deserialize<BlockStoreObligationState>(state, JsonOptions.Wire)?.AuthToken;
        return string.IsNullOrEmpty(token) ? null : new AuthenticationHeaderValue("Bearer", token);
    }
}
