"""What 'decloud system-vms check' concludes from what a node knows. Run: python3 test_system_vms_check.py"""
import importlib.util, pathlib, unittest
from datetime import datetime, timedelta, timezone

spec = importlib.util.spec_from_file_location(
    "check", pathlib.Path(__file__).parents[2] / "cli" / "system-vms-check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

NOON = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def facts(on=True, ready=True, free=80, killed=0, **health):
    return {"on": on, "ready": ready, "inside": (2 * DAY, free, 118, killed) if on else None,
            "health": {"connectedPeers": 3, **health} if on else None}


def shown(vms=None, events=(), missing=(), updates=(), agent_up=True):
    lines, fine = check.summary("node", 4, [("DHT", facts())] if vms is None else vms, list(events), missing, updates, agent_up)
    return "\n".join(lines), fine


class Summary(unittest.TestCase):
    def test_a_good_day(self):
        text, fine = shown([("DHT", facts()), ("Store", facts(usedBytes=4 * 2**30, capacityBytes=48 * 2**30))])
        self.assertTrue(fine)
        self.assertIn("Result: all fine.", text)
        self.assertIn("4 of 48 GB", text)
        self.assertNotIn("!", text)

    def test_an_update_by_the_operator_is_no_warning(self):
        text, fine = shown(events=[(NOON, *(lambda w: (w[0], "DHT", w[1]))(check.why_replaced(None)))], updates=["Store"])
        self.assertTrue(fine)
        self.assertIn("i Update ready for: Store", text)

    def test_what_is_wrong_is_said(self):
        for words, vm in [("DHT fails its checks", facts(ready=False)), ("DHT is off", facts(on=False)),
                          ("DHT is still starting", {**facts(ready=False), "inside": (timedelta(seconds=40), 80, 118, 0)}),
                          ("DHT is short of memory", facts(free=12)), ("DHT had to stop 1 program for", facts(killed=1)),
                          ("DHT is almost full", facts(usedBytes=95, capacityBytes=100)),
                          ("DHT doesn't answer", {**facts(), "health": None}),
                          ("DHT doesn't answer", {**facts(), "health": {"error": "no connection"}})]:
            text, fine = shown([("DHT", vm)])
            self.assertFalse(fine, words)
            self.assertIn("! " + words, text)
            self.assertIn("Result: 1 thing to look at", text)

    def test_a_past_event_is_a_warning_although_all_work_now(self):
        text, fine = shown(events=[(NOON, True, "DHT", "the VM started again by itself")])
        self.assertFalse(fine)
        self.assertIn("! 1 event", text)
        self.assertIn("Result: all work now, 1 thing to look at", text)

    def test_only_the_newest_events_are_shown(self):
        text, _ = shown(events=[(NOON + i * DAY, True, "DHT", f"event {i}") for i in range(7)])
        self.assertIn("event 6", text)
        self.assertNotIn("event 1", text)
        self.assertIn("and 2 more", text)

    def test_a_vm_that_is_not_there_is_missed(self):
        text, fine = shown([], missing=["Store"])
        self.assertFalse(fine)
        self.assertIn("Store should run here, but there is no VM", text)

    def test_nothing_is_fine_while_the_node_program_is_silent(self):
        for vms in ([], [("DHT", facts(ready=None))]):
            text, fine = shown(vms, agent_up=False)
            self.assertFalse(fine)
            self.assertIn("The node program doesn't answer", text)

    def test_a_node_without_system_vms(self):
        self.assertTrue(shown([])[1])


class Events(unittest.TestCase):
    def test_starts_with_a_cause_are_expected(self):
        made, host = NOON, NOON + DAY
        boots = [made + timedelta(seconds=20), host + timedelta(minutes=2)]
        self.assertEqual([], check.restarts(boots, [b + timedelta(seconds=5) for b in boots], made, [host]))

    def test_starts_without_a_cause_are_events(self):
        boot, program = NOON + DAY, NOON + 2 * DAY
        self.assertEqual([boot, program], [e[0] for e in check.restarts([boot], [boot, program], NOON, [])])

    def test_a_cause_explains_one_start(self):
        boots = [NOON + timedelta(seconds=20), NOON + timedelta(minutes=5)]
        crashing = [boots[1] + timedelta(seconds=s) for s in (5, 40)]
        self.assertEqual([boots[1], crashing[1]],
                         [e[0] for e in check.restarts(boots, [boots[0], *crashing], NOON, [])])

    def test_a_replacement_by_the_node_is_a_warning_with_its_reason(self):
        self.assertEqual((True, "replaced, because it was switched off"),
                         check.why_replaced("VM 646b0cd0 unhealthy (Stopped) — deleting for redeploy"))

    def test_the_log_of_a_vm(self):
        log = "\n".join(["2026/12/20 10:00:00 Starting DeCloud DHT", "udhcpc: started, v1.37",
                         "2026/12/30 12:00:05 Starting DeCloud DHT", "2026/12/30 13:00:00 join failed: timed out 12",
                         "2026/12/30 14:00:00 join failed: timed out 15"])
        boots, starts, errors = check.read_log(log, NOON)
        self.assertEqual(([NOON + timedelta(seconds=5)],) * 2, (boots, starts))
        self.assertEqual([2], [len(at) for at in errors.values()])

    def test_the_starts_of_the_host(self):
        line = "  0 26fd5b3fbcfe4bf8acadf5056f6a3901 Fri 2027-01-01 14:53:06 +03 Sat 2027-01-02 13:42:48 +03"
        self.assertEqual("2027-01-01 14:53:06", check.host_starts("IDX BOOT ID\n" + line)[0].strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    unittest.main()
