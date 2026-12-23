using DeCloud.NodeAgent.Core.Models;
using DeCloud.NodeAgent.Infrastructure.Persistence;
using DeCloud.Shared.Enums;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace DeCloud.NodeAgent.Tests;

public sealed class VmRepositoryTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("vm-repository-").FullName;
    private string DbPath => Path.Combine(_dir, "vms.db");

    public void Dispose()
    {
        SqliteConnection.ClearAllPools();
        Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public async Task SavingAVmAgain_KeepsWhyItIsBeingDeleted()
    {
        using var repository = new VmRepository(DbPath, NullLogger.Instance);
        var vm = new VmInstance { VmId = Guid.NewGuid().ToString(), Name = "blockstore", Status = VmStatus.Running };
        await repository.SaveVmAsync(vm);
        await repository.SetDeletionReasonAsync(vm.VmId, "unhealthy");
        await repository.SetCrashJournalAsync(vm.VmId, "last words");

        // A heartbeat or a check saves the VM while the delete is running.
        vm.Name = "renamed";
        vm.Status = VmStatus.Stopped;
        await repository.SaveVmAsync(vm);

        Assert.Equal(("renamed", "Stopped", "unhealthy", "last words"), ReadRow(vm.VmId));
    }

    private (string, string, string?, string?) ReadRow(string vmId)
    {
        using var connection = new SqliteConnection($"Data Source={DbPath};Mode=ReadOnly");
        connection.Open();
        using var command = connection.CreateCommand();
        command.CommandText = "SELECT Name, State, DeletionReason, CrashJournal FROM VmRecords WHERE VmId = $id";
        command.Parameters.AddWithValue("$id", vmId);
        using var row = command.ExecuteReader();
        Assert.True(row.Read());
        return (row.GetString(0), row.GetString(1), row[2] as string, row[3] as string);
    }
}
