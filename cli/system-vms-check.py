#!/usr/bin/env python3
"""Did this node's system VMs do their job lately? Called by 'decloud system-vms check'.

Only reads what the node keeps anyway: its program's answers, its log and database, and
each VM's screen log. Nothing keeps running. Times are the server's local time.
Exit code: 0 all fine, 1 something to look at.
"""
import argparse, base64, collections, glob, json, re, sqlite3, subprocess, sys, time
from datetime import datetime, timedelta, timezone

VMS = "/var/lib/decloud/vms"
SOCKET = "/run/decloud/agent.sock"
ROLES = [("Relay", "relay", "Relay"), ("Dht", "dht", "DHT"), ("BlockStore", "blockstore", "Store")]
LOW_MEMORY_MB, FULL_DISK = 20, 0.9
MOST_EVENTS = 5

BOOT, START = "udhcpc: started", re.compile(r"Starting DeCloud|Block Store Node starting")
ERROR = re.compile(r"error|fail|panic|fatal|watchdog|self-check|out of memory|oom|cannot|refused|timed? ?out|oops|bug:|segfault|i/o", re.I)
STAMP = re.compile(r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)(?:\.\d+)? ?(.*)")
# A start this soon after its cause (the VM was made, the host started) is expected.
STARTING = timedelta(minutes=10)


# --- What the node knows

def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace").stdout


def ask_node(path):
    """The node program's answer, or None."""
    try:
        return json.loads(run("curl", "-s", "-m", "10", "--unix-socket", SOCKET, "http://localhost" + path))
    except ValueError:
        return None


def in_vm(vm, script):
    """Asks the VM through its guest agent."""
    def ask(what, **arguments):
        out = run("virsh", "qemu-agent-command", "--timeout", "5", vm, json.dumps({"execute": what, "arguments": arguments}))
        return json.loads(out)["return"] if out.strip() else {}
    pid = ask("guest-exec", path="/bin/sh", arg=["-c", script], **{"capture-output": True}).get("pid")
    for _ in range(20):
        state = ask("guest-exec-status", pid=pid) if pid else {}
        if state.get("exited"):
            return base64.b64decode(state.get("out-data", "")).decode().split()
        time.sleep(0.2)


def inside(vm):
    """(up for, MB free, MB in total, programs stopped for lack of memory), or None without an answer."""
    now = in_vm(vm, "cut -d. -f1 /proc/uptime; awk '/MemAvailable|MemTotal/{print int($2/1024)}' /proc/meminfo; "
                    "awk '/^oom_kill /{print $2}' /proc/vmstat")
    if not now or len(now) != 4:
        return None
    up, total, free, killed = map(int, now)
    return timedelta(seconds=up), free, total, killed


def console(vm):
    """What the VM wrote on its screen. libvirt keeps older parts as console.log.0, .1, ..."""
    parts = sorted(glob.glob(f"{VMS}/{vm}/console.log.*"), key=lambda p: -int(p.rsplit(".", 1)[1]))
    text = ""
    for part in parts + [f"{VMS}/{vm}/console.log"]:
        try:
            text += open(part, errors="replace").read()
        except OSError:
            pass
    return text


def host_starts(boots):
    """When this machine started, from 'journalctl --list-boots'."""
    return [datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").astimezone()
            for line in boots.splitlines() if (m := re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line))]


# --- Reading it

def utc(text):
    """The database has UTC in most columns and local time in some; the ending tells."""
    ending = re.search(r"[+-]\d\d:\d\d$", text)
    return datetime.fromisoformat(text[:19] + (ending[0] if ending else "+00:00"))


def read_log(text, since):
    """Only the lines with a date show a time: a start gets the next one, other lines the one before."""
    lines = [(STAMP.search(line), line) for line in text.splitlines()]
    times = [datetime.strptime(m[1], "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc) if m else None for m, _ in lines]
    after, following = None, times[:]
    for i in reversed(range(len(times))):
        after = following[i] = times[i] or after
    boots, starts, errors, before = [], [], collections.defaultdict(list), None
    for (m, line), time_of, next_time in zip(lines, times, following):
        before = time_of or before
        now = next_time if BOOT in line else before or next_time
        if now and now < since:
            continue
        line = m[2] if m else line
        if BOOT in line:
            boots.append(now)
        elif START.search(line):
            starts.append(now)
        elif ERROR.search(line):
            # The same message with other ids, addresses and numbers counts as one.
            kind = re.sub(r"\b(12D3Koo|Qm|baf)\w+|\b[0-9a-f]{8,}[0-9a-f-]*|\d+", "#", line.strip())[:150]
            errors[kind].append(now)
    return boots, starts, errors


def without_cause(starts, causes):
    """The starts that don't belong to a cause. Each cause explains one: the first soon after it."""
    causes, left = sorted(causes), []
    for start in sorted(t for t in starts if t):
        cause = next((c for c in causes if timedelta(0) <= start - c <= STARTING), None)
        if cause is None:
            left.append(start)
        else:
            causes.remove(cause)
    return left


def restarts(boots, starts, made, hosts):
    """The starts that nobody asked for: [(when, what)]."""
    # The VM's own clock can be a little behind the host's.
    causes = [t - timedelta(minutes=1) for t in [made, *hosts]]
    return [(t, "the VM started again by itself") for t in without_cause(boots, causes)] + \
        [(t, "its program stopped and started again") for t in without_cause(starts, [b for b in boots if b])]


def why_replaced(reason):
    """(is it a warning, in plain words). The node gives a reason only when it decided by itself."""
    if not reason:
        return False, "replaced by an update or by hand"
    if reason.startswith("no obligation"):
        return False, "removed, because this node no longer needs it"
    for state, words in (("(Stopped)", "it was switched off"), ("(Error)", "it could not start"),
                         ("(Running)", "it failed its checks for too long")):
        if state in reason:
            return True, "replaced, because " + words
    return True, "replaced: " + reason


# --- Showing it

def local(t, seconds=False):
    return t.astimezone().strftime("%d %b %H:%M" + (":%S" if seconds else ""))


def span(t):
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if (n := int(t.total_seconds() // size)) >= 1:
            return f"{n} {name}{'s' if n > 1 else ''}"
    return "just now"


def gb(size):
    return f"{size / 2**30:.3g}"


def marked(ok, text):
    return ("✓ " if ok else "! ") + text


def row(label, facts, events):
    """One VM's line of the table, and what is wrong with it now."""
    health, memory = facts["health"] or {}, facts["inside"]
    links = health.get("connectedPeers", health.get("peer_count"))  # without it, this is no answer of the VM
    warnings = [e for e in events if e[1]]
    problems = []
    if not facts["on"]:
        now = "off"
    elif facts["ready"] is None:
        now = "unknown"
    elif facts["ready"] and links is not None and memory:
        now = "works"
    elif memory and memory[0] < STARTING:
        now = "starting"
    else:
        now = "no answer" if facts["ready"] else "fails checks"
    if now != "works":
        problems.append({"off": "is off", "unknown": "can't be judged, because the node program doesn't answer",
                         "starting": "is still starting, look again in a few minutes", "fails checks": "fails its checks", "no answer": "doesn't answer"}[now])
    steady = marked(False, f"{len(warnings)} event{'s' if len(warnings) > 1 else ''}") if warnings else \
        marked(True, span(memory[0])) if memory else "-"
    free = "-"
    if memory:
        low = memory[1] < LOW_MEMORY_MB
        free = ("! " if low else "") + f"{memory[1]} of {memory[2]} MB"
        if low:
            problems.append("is short of memory")
        if memory[3]:
            problems.append(f"had to stop {memory[3]} program{'s' if memory[3] > 1 else ''} for lack of memory")
    disk = "-"
    if health.get("capacityBytes"):
        full = health["usedBytes"] > FULL_DISK * health["capacityBytes"]
        disk = ("! " if full else "") + f"{gb(health['usedBytes'])} of {gb(health['capacityBytes'])} GB"
        if full:
            problems.append("is almost full")
    return [label, marked(now == "works", now), steady, free, "-" if links is None else str(links), disk], problems


def table(rows):
    rows = [["", "NOW", "STEADY", "MEMORY FREE", "LINKS", "DISK"]] + rows
    widths = [max(len(r[i]) for r in rows) for i in range(6)]
    return ["   ".join(cell.ljust(width) for cell, width in zip(r, widths)).rstrip() for r in rows]


def summary(name, days, vms, events, missing, updates, agent_up):
    """The short view and whether all is fine. vms: [(label, facts)], events: [(when, warning, label, text)]."""
    out, problems, rows = [f"System VMs on {name}, last {days:g} day{'' if days == 1 else 's'}", ""], [], []
    for label, facts in vms:
        cells, wrong = row(label, facts, [e for e in events if e[2] == label])
        rows.append(cells)
        problems += [f"{label} {p}" for p in wrong]
    rows += [[label, "! no VM", "-", "-", "-", "-"] for label in missing]
    problems += [f"{label} should run here, but there is no VM" for label in missing]
    if not agent_up:
        problems = ["The node program doesn't answer. See: sudo decloud status"] + [p for p in problems if "node program" not in p]
    if not rows and agent_up:
        return [out[0] + ": this node has none."], True
    out += table(rows) + [""]
    out += [f"! {p}" for p in problems]
    newest = sorted(events, reverse=True)
    out += [f"{'!' if warning else 'i'} {label}, {local(when)}: {text}" for when, warning, label, text in newest[:MOST_EVENTS]]
    if len(newest) > MOST_EVENTS:
        out.append(f"  and {len(newest) - MOST_EVENTS} more, see --details")
    if updates:
        out.append(f"i Update ready for: {', '.join(updates)}")
    if out[-1]:
        out.append("")
    bad = len(problems) + sum(1 for e in events if e[1])
    if not bad:
        out.append("Result: all fine.")
    else:
        out.append(f"Result: {'' if problems else 'all work now, '}{bad} thing{'s' if bad > 1 else ''} to look at. More: --details")
    return out, not bad


def show_errors(errors):
    for kind, at in sorted(errors.items(), key=lambda e: -len(e[1]))[:10]:
        times = [t for t in at if t]
        print(f"    {len(at):6} x  {kind}" + (f"   (last {local(times[-1], True)})" if times else ""))


def details(vm, name, state, made, facts, log, agent_log):
    boots, starts, errors = log
    print(f"\n== {name} ({vm}): {state}")
    if facts["inside"]:
        up, free, total, killed = facts["inside"]
        print(f"  up for {up}, {free} of {total} MB free, stopped for lack of memory: {killed}")
    else:
        print("  the VM gives no answer now")
    print(f"  made {local(made, True)}")
    for what, times in (("VM", boots), ("its program", starts)):
        print(f"  starts of {what} in this time: {len(times)}" + "".join(f"\n    {local(t, True)}" for t in times[-10:] if t))
    for line in agent_log.splitlines():
        if vm in line and re.search("fails its checks|passes its checks", line):
            print("  " + line.split(" ", 1)[0][:19], re.sub(r"^.*?\]: +|SystemVmReconciler \[\w+\]: VM [0-9a-f-]+ ", "", line)[:160])
    print("  messages that look like errors (most come from slow lines):" if errors else "  no messages that look like errors")
    show_errors(errors)


def main():
    args = argparse.ArgumentParser(prog="decloud system-vms check", description="Did this node's system VMs do their job lately?")
    args.add_argument("--days", type=float, default=4, help="how far to look back (default 4)")
    args.add_argument("--details", action="store_true", help="also what each VM wrote, for finding a cause")
    args = args.parse_args()
    if args.days <= 0:
        sys.exit("--days must be more than 0")
    since = datetime.now(timezone.utc) - timedelta(days=args.days)

    db = sqlite3.connect(f"file:{VMS}/vms.db?mode=ro", uri=True)
    records = db.execute("SELECT VmId, Name, Role, State, LastUpdated, DeletionReason, CrashJournal, CreatedAt FROM VmRecords "
                         "WHERE Category='System' ORDER BY LastUpdated").fetchall()
    seen = ask_node("/api/vms")
    ready = {vm["vmId"]: vm["isFullyReady"] for vm in seen or []}
    duties = (ask_node("/api/dashboard/obligations") or {}).get("obligations") or []
    hosts = host_starts(run("journalctl", "--list-boots", "--no-pager"))
    agent_log = run("journalctl", "-u", "decloud-node-agent", "-o", "short-iso", "--no-pager", "--since", f"@{int(since.timestamp())}",
                    "-g", "running but fails its checks|passes its checks after") if args.details else ""

    vms, events, missing, updates, blocks, gone = [], [], [], [], [], []
    for role, slug, label in ROLES:
        for vm, name, _, state, updated, reason, crash, created in (r for r in records if r[2] == role):
            if state == "Deleted":
                if utc(updated) > since:
                    events.append((utc(updated), *(lambda w: (w[0], label, w[1]))(why_replaced(reason))))
                    gone.append((utc(updated), name, reason, crash))
                continue
            on = run("virsh", "domstate", vm).strip() == "running"
            facts = {"on": on, "ready": ready.get(vm, False) if seen is not None else None,
                     "inside": inside(vm) if on else None,
                     "health": ask_node(f"/api/system-vms/{slug}/proxy/health") if on else None}
            log = read_log(console(vm), since)
            events += [(when, True, label, what) for when, what in restarts(log[0], log[1], utc(created), hosts)]
            vms.append((label, facts))
            blocks.append((vm, name, "running" if on else state, utc(created), facts, log, agent_log))
        duty = next((d for d in duties if d["roleName"] == role), None)
        if duty and not any(shown == label for shown, _ in vms):
            missing.append(label)
        if duty and duty.get("updateWaiting"):
            updates.append(label)

    lines, fine = summary(run("hostname").strip(), args.days, vms, events, missing, updates, seen is not None)
    colors = {"✓": "\033[32m", "!": "\033[33m"} if sys.stdout.isatty() else {}
    print("\n".join(re.sub(r"(?<!\S)[✓!](?= )", lambda m: f"{colors[m[0]]}{m[0]}\033[0m", line) if colors else line for line in lines))

    if args.details:
        for block in blocks:
            details(*block)
        print(f"\n== Replaced or removed in this time: {len(gone)}")
        for when, name, reason, crash in gone:
            print(f"  {local(when, True)}  {name}: {reason or 'by an update or by hand'}")
            show_errors(read_log(crash or "", since)[2])
    return 0 if fine else 1


if __name__ == "__main__":
    sys.exit(main())
