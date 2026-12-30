using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.NodeAgent.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public sealed class PortPoolTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("port-pool-").FullName;
    private readonly PortPoolManager _pool;

    public PortPoolTests() => _pool = new PortPoolManager(
        new PortMappingRepository(Path.Combine(_dir, "ports.db"), NullLogger<PortMappingRepository>.Instance),
        NullLogger<PortPoolManager>.Instance);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public async Task A_port_that_was_just_closed_is_not_the_next_one_given_out()
    {
        var again = 0;
        for (var i = 0; i < 20; i++)
        {
            var closed = (await _pool.AllocatePortAsync())!.Value;
            await _pool.ReleasePortAsync(closed);
            if (await _pool.AllocatePortAsync() == closed) again++;
        }
        Assert.InRange(again, 0, 1); // by chance: once in 25,536
    }

    [Fact]
    public async Task Every_port_is_given_out_once_except_those_of_the_node_itself()
    {
        var given = new List<int>();
        while (await _pool.AllocatePortAsync() is { } port) given.Add(port);

        Assert.Equal(Enumerable.Range(40000, 25536).Except([51820, 51821]), given.Order());
    }
}
