# Simulated node (test only)

`DeCloud.NodeAgent.SimHost` runs the **real NodeAgent** (its own `Program.cs`,
controllers, heartbeat, registration, obligation reconciler, SQLite state)
with only the parts that touch a real machine swapped for in-memory fakes.
It is how the local test stack gets one or two nodes without KVM, libvirt,
WireGuard or root on your machine.

It is never shipped: `release.yml` publishes only `src/DeCloud.NodeAgent`,
and nothing in `src/` references this project.

## What is real and what is fake

| Real (unchanged agent code) | Fake (in `Fakes/`) |
|---|---|
| Registration with a signed operator declaration (same message as `decloud register`) | `SimulatedVmManager`: VMs live in memory and the agent's SQLite; they go Provisioning → Running after `VmBootSeconds` and report every service Ready |
| Login, heartbeats, settings-drift hash, command polling | `SimulatedResourceDiscovery`: reports the hardware in `Sim:*` |
| Obligations, system templates, system-VM reconciler, artifact cache (downloads and verifies the real DHT binary) | `NoopNetworkManager`, `NoopUserWireGuardManager`, `NoopNatRuleManager`, `NoopPortForwardingManager`: keep state in memory, touch nothing |
| BlockStore obligation and its system VM (only with `StorageGb` of 100 or more) | `SimulatedReplication`: joins the orchestrator as the DHT and BlockStore VMs, reports a list of blocks for each replicated VM, and answers "which of these blocks do you have?" on port 5090 (block store) and "who has this block?" on port 8080 (DHT). No block is stored or sent |
| Port security validation, audit log, API on port 5100 | `RefusingCommandExecutor`: every shell command fails (exit 127) and is logged as `Sim: refused host command` |

Background services that only manage host resources (libvirt, guest agent,
WireGuard, iptables, GPU proxy, lazysync) are removed. See `SimAgentHost.cs`.

The hook: .NET announces every host on the `Microsoft.Extensions.Hosting`
DiagnosticListener just before it builds. `SimAgentHost` adds a
`ConfigureServices` there, which runs after `Program.cs`'s registrations,
so the swaps win. One host, one Kestrel.

## Settings

Required:

- `Sim__OperatorPrivateKey`: a throwaway key. Never a real wallet key.
- `OrchestratorClient__BaseUrl`: the local orchestrator, e.g. `http://orchestrator:5000`.

Usual:

- `Node__PublicIp`: the address the orchestrator should use for this node.
  Set it, otherwise the agent asks public IP services on the internet.
- `Node__Name`, `Node__Country` (default `ZZ`), `Node__Region` (default `default`).

Fake hardware (`Sim__*`): `CpuCores` 4, `BenchmarkScore` 1000, `MemoryGb` 8,
`StorageGb` 80, `BandwidthMbps` 40, `VmBootSeconds` 3, `FailResizeToCores` 0, `FailCreateFor`
(comma-separated VM ids whose create fails, for failure tests),
`VmDiskBlocks` 100 (blocks on a replicated VM's disk), `BlockCopies` 5
(invented peers the DHT names for each block, on top of the other nodes), `FirstSyncSeconds` 30 (from a VM being ready to
its blocks being reported), `RefillSeconds` 60 (a replaced block store is empty for this long, then has every block again).

The defaults are chosen on purpose: 40 Mbps is below the relay threshold and
80 GB is below the BlockStore threshold, so a simulated node gets only the DHT
obligation. With `Sim__StorageGb=120` it also gets BlockStore, and can host
replicated VMs. Copies are confirmed only if `Node__PublicIp` is a 10.20.x.x
address, the only kind the orchestrator accepts from a DHT or BlockStore VM. That covers what the orchestrator does with block reports
(confirming copies, billing them), not storing or moving blocks. Relay needs a
real VM with a WireGuard server, which this level cannot provide.

## Run it

From the NodeAgent repo root, with `Decloud.Shared` cloned next to it:

```bash
docker build -f tests/DeCloud.NodeAgent.SimHost/Dockerfile \
  --build-context shared=../Decloud.Shared -t decloud-simnode .
```

The local stack in `DeCloud.Orchestrator/dev` builds and starts it for you.
On start the node writes its declaration, registers, and waits. Call
`POST http://<node>:5100/api/orchestrator/evaluate` (what `decloud evaluate`
does) to receive obligations; the DHT system VM then comes up and the node
logs in as scheduling-ready.

Without Docker, only in a throwaway Linux machine or container, never on a real
node (it runs as root and overwrites `/etc/decloud`, `/etc/machine-id` and
`/etc/ssh/decloud_ca.pub`):

```bash
Sim__OperatorPrivateKey=0x... OrchestratorClient__BaseUrl=http://127.0.0.1:5050 \
Node__PublicIp=127.0.0.1 dotnet run --project tests/DeCloud.NodeAgent.SimHost
```
