"""
widgets/badges.py — Inline state badges for VM and obligation states.

Pure rendering functions returning Rich Text — no Textual widget needed,
which keeps DataTable cells lightweight.
"""

from __future__ import annotations

from rich.text import Text

from theme import COLOR, VM_STATE_GLYPH, DOT_FILLED, DOT_OPEN


# Map VM state name → severity class
_VM_STATE_SEV = {
    "Running":   "ok",
    "Pending":   "warn",
    "Scheduling": "warn",
    "Provisioning": "warn",
    "Stopping":  "warn",
    "Migrating": "warn",
    "Stopped":   "unknown",
    "Error":     "crit",
    "Paused":    "warn",
    "Suspended": "warn",
    "Deleting":  "warn",
    "Deleted":   "unknown",
}

_SEV_COLOR = {
    "ok":      COLOR["ok"],
    "warn":    COLOR["warn"],
    "crit":    COLOR["crit"],
    "info":    COLOR["info"],
    "unknown": COLOR["dim"],
}


def vm_status_name(status: int | None) -> str:
    """Name of a VM's `status`, which /api/vms sends as a number."""
    if status is None:
        return "Unknown"
    return _VM_STATUS_NAMES.get(status, f"Status {status}")


def vm_status_badge(status: int | None) -> Text:
    """Render a VM status as 'GLYPH Status' coloured."""
    name = vm_status_name(status)
    sev = _VM_STATE_SEV.get(name, "unknown")
    glyph = VM_STATE_GLYPH.get(name, "·")
    color = _SEV_COLOR[sev]
    out = Text()
    out.append(glyph + " ", style=f"{color}")
    out.append(name, style=f"{color}")
    return out


# The VmStatus enum of DeCloud.Shared.
RUNNING = 3
ERROR = 11
_VM_STATUS_NAMES = {
    0: "Pending", 1: "Scheduling", 2: "Provisioning", RUNNING: "Running",
    4: "Paused", 5: "Suspended", 6: "Stopping", 7: "Stopped",
    8: "Deleting", 9: "Deleted", 10: "Migrating", ERROR: "Error",
}

# The VmRole enum, which /api/vms sends by name.
SYSTEM_ROLES = {"Relay", "Dht", "BlockStore"}


# SystemVmObligation status → severity (for the obligations list)
_OBL_STATUS = {
    "Active":      ("ok",      DOT_FILLED),
    "Healthy":     ("ok",      DOT_FILLED),
    "Deploying":   ("warn",    DOT_FILLED),
    "Provisioning":("warn",    DOT_FILLED),
    "Pending":     ("warn",    DOT_OPEN),
    "Failed":      ("crit",    DOT_FILLED),
    "Unhealthy":   ("crit",    DOT_FILLED),
    "Stopped":     ("crit",    DOT_FILLED),
    "Unknown":     ("unknown", DOT_OPEN),
}


def obligation_badge(status: str | None) -> Text:
    sev, glyph = _OBL_STATUS.get(status or "Unknown", ("unknown", DOT_OPEN))
    color = _SEV_COLOR[sev]
    out = Text()
    out.append(glyph + " ", style=f"{color}")
    out.append(status or "Unknown", style=f"{color}")
    return out
