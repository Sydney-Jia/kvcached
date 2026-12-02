# SPDX-License-Identifier: Apache-2.0
"""Gate registration and scheduling decisions without vLLM or a device.

These pin three failure modes found in review of the elastic gate: a gate
registered before the owner table exists, cold prefixes evicted before any rank
reports pressure, and a busy heartbeat that stops probing once a sample came
back low.
"""

import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import time
import unittest

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


gate = load("native_gate_under_test", "kvcached/integration/vllm/native_gate.py")


class StubScheduler:
    def schedule(self, output):
        return output


namespace = dict(
    Scheduler=StubScheduler,
    get_group_id=lambda *args, **kwargs: 0,
    native_gate=gate,
    snapshot_ownership=lambda *args, **kwargs: None,
    os=os,
    time=time,
)
source = ROOT / "kvcached/integration/vllm/native_scheduler.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef)
             and node.name == "NativeResidencyScheduler")
exec(compile(ast.Module(body=[klass], type_ignores=[]), str(source), "exec"),
     namespace)
Scheduler = namespace["NativeResidencyScheduler"]


class FakeOwners:
    def __init__(self, pages):
        self.pages = pages

    def required_pages(self):
        return self.pages


class FakeArena:
    def __init__(self, budget=100, charged=100):
        self.budget, self.charged = budget, charged
        self.transitions = []
        self.operations = NS(
            physical_budget_state=lambda: dict(
                budget_bytes=self.budget, charged_bytes=self.charged))

    def transition(self, required):
        self.transitions.append(required)
        return dict(reclaimed_bytes=48, grown_bytes=0)


class Rpc:
    """Records actions; the same pressure answer for every rank."""

    def __init__(self, pressure, reclaimed=0):
        self.pressure, self.reclaimed = pressure, reclaimed
        self.actions = []

    def __call__(self, method, kwargs=None):
        action = (kwargs or {}).get('action')
        self.actions.append(action)
        pressure = self.pressure() if callable(self.pressure) else self.pressure
        return [dict(rank=rank, action=action, ok=True, pressure=pressure,
                     reclaimed=self.reclaimed if pressure else 0)
                for rank in range(2)]


class RegistrationTests(unittest.TestCase):
    def tearDown(self):
        gate.clear()

    def test_install_rejects_a_missing_owner_table(self):
        # The worker used to register before reshape published owners; a None
        # captured here made every idle reclaim return 0 while reporting ok.
        with self.assertRaises(ValueError):
            gate.install(FakeArena(), None)
        self.assertFalse(gate.installed())

    def test_reclaim_uses_the_installed_owner_table(self):
        arena = FakeArena()
        gate.install(arena, FakeOwners({"0": {0}}))
        self.assertTrue(gate.installed())
        self.assertEqual(gate.reclaim_idle(), 48)
        self.assertEqual(arena.transitions, [{"0": {0}}])

    def test_worker_registers_after_the_owner_table_exists(self):
        worker = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        module = ast.parse(worker.read_text(encoding="utf-8"))
        function = next(node for node in ast.walk(module)
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "initialize_from_config")
        install = [
            node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "install"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "native_gate"
        ]
        validation = [
            node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Raise) and node.exc is not None
            and "did not materialize a validated layout" in ast.dump(node.exc)
        ]
        self.assertEqual(len(install), 1)
        self.assertTrue(validation)
        self.assertGreater(min(install), max(validation))


class HandoffArena(FakeArena):
    def __init__(self, name):
        super().__init__()
        self.instance_name = name
        self.device = "npu:0"
        self.operations = NS(current_device_pci_bus_id=lambda: "dev-test")


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        os.environ["KVCACHED_NATIVE_HANDOFF_DIR"] = self.directory
        os.environ["KVCACHED_NATIVE_HANDOFF_TTL_S"] = "30"

    def tearDown(self):
        gate.clear()
        os.environ.pop("KVCACHED_NATIVE_HANDOFF_DIR", None)
        os.environ.pop("KVCACHED_NATIVE_HANDOFF_TTL_S", None)
        os.environ.pop("KVCACHED_NATIVE_ROLE", None)
        shutil.rmtree(self.directory, ignore_errors=True)

    def install(self, name):
        gate.install(HandoffArena(name), FakeOwners({}))

    def test_peer_sees_the_request_and_the_owner_clears_it(self):
        self.install("engine-a")
        self.assertTrue(gate.request_peer_release(1024, "test"))
        # The writer never reacts to its own request.
        self.assertFalse(gate.peer_release_pending())
        self.install("engine-b")
        self.assertTrue(gate.peer_release_pending())
        self.install("engine-a")
        gate.clear_peer_release()
        self.install("engine-b")
        self.assertFalse(gate.peer_release_pending())

    def test_shrink_request_targets_a_role_and_reports_an_ack(self):
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        self.assertTrue(gate.request_shrink("llm", 1024, 11))
        payload = gate.shrink_request()
        self.assertEqual(payload["generation"], 11)
        os.environ["KVCACHED_NATIVE_ROLE"] = "vlm"
        self.install("vlm")
        self.assertIsNone(gate.shrink_request())
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        gate.ack_shrink(11, 512)
        self.assertEqual(gate.shrink_ack(11), 512)
        self.assertIsNone(gate.shrink_ack(12))
        # An answered generation is not applied again on later steps.
        self.assertIsNone(gate.shrink_request())
        self.assertTrue(gate.request_shrink("llm", 1024, 12))
        self.assertEqual(gate.shrink_request()["generation"], 12)

    def test_shrink_hold_spans_the_ack_until_the_request_is_cleared(self):
        # The controller opens its wake window only after it reads the ACK, so
        # the pressure engine must hold the line in between.
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        self.assertFalse(gate.shrink_hold())
        self.assertTrue(gate.request_shrink("llm", 1024, 21))
        self.assertFalse(gate.shrink_hold())     # request not answered yet
        gate.ack_shrink(21, 512, free_bytes=1)
        self.assertTrue(gate.shrink_hold())
        os.unlink(gate.shrink_path())            # cleared after the wake
        self.assertFalse(gate.shrink_hold())

    def test_wake_window_marks_growth_pause_and_expires(self):
        self.install("engine-a")
        self.assertFalse(gate.wake_in_progress())
        self.assertTrue(gate.begin_wake_window(ttl_s=30))
        self.assertTrue(gate.wake_in_progress())
        self.assertTrue(gate.end_wake_window())
        self.assertFalse(gate.wake_in_progress())
        self.assertTrue(gate.begin_wake_window(ttl_s=0.01))
        time.sleep(0.02)
        self.assertFalse(gate.wake_in_progress())

    def test_reclaim_excluding_asks_the_owners_not_the_pages(self):
        class Layout:
            groups = [0]

            def pages_for(self, pairs):
                return {"0": {0}}

        class Owners:
            layout = Layout()
            asked = None

            def required_pages(self):
                raise AssertionError("page-level subtraction must not run")

            def required_pages_excluding(self, pairs):
                Owners.asked = tuple(pairs)
                # A live block shares page 0 with the evicted one.
                return {"0": frozenset({0})}

        arena = FakeArena()
        gate.install(arena, Owners())
        self.assertEqual(gate.reclaim_excluding([3]), 48)
        self.assertEqual(Owners.asked, ((0, 3),))
        self.assertEqual(arena.transitions[-1], {"0": {0}})

    def test_restore_failure_keeps_the_host_copy(self):
        class Residency:
            storages = {"a": NS(page_bytes=4), "b": NS(page_bytes=4)}

        class Arena:
            residency = Residency()

            def ensure(self, wanted):
                raise ValueError("A complete storage-page snapshot is required")

        arena = Arena()
        gate.install(arena, NS(layout=NS(groups=[0]),
                               required_pages=lambda: {"a": set(), "b": set()}))
        gate._offload_blocks[7] = {"hash": "h7", "pages": [("a", 0)]}
        gate._offload_pages[("a", 0)] = (b"host", 0, 4)
        gate._offload_bytes = 4
        self.assertEqual(gate.restore_offloaded({7: "h7"}), 0)
        self.assertIn(("a", 0), gate._offload_pages)
        self.assertIn(7, gate._offload_blocks)
        self.assertEqual(gate._restore_failures.get(7), 1)

    def test_restore_sends_every_storage_and_copies_the_chunk(self):
        copied = []

        class Slice:
            def __init__(self, span):
                self.span = span

            def copy_(self, source):
                copied.append((self.span, source))

        class Tensor:
            def __getitem__(self, span):
                return Slice(span)

        class Residency:
            storages = {"a": NS(page_bytes=4), "b": NS(page_bytes=4)}

        class Arena:
            residency = Residency()
            raw = {"a": Tensor()}
            seen = None

            def ensure(self, wanted):
                Arena.seen = {key: set(pages) for key, pages in wanted.items()}
                return 4

        arena = Arena()
        gate.install(arena, NS(layout=NS(groups=[0]),
                               required_pages=lambda: {"a": set(), "b": set()}))
        gate._offload_blocks[7] = {"hash": "h7", "pages": [("a", 4)]}
        gate._offload_pages[("a", 4)] = (b"hostchunk", 2, 3)
        gate._offload_bytes = 3
        self.assertEqual(gate.restore_offloaded({7: "h7"}), 3)
        self.assertEqual(Arena.seen, {"a": {4}, "b": set()})
        self.assertEqual(copied[0][0], slice(4, 7))
        self.assertEqual(copied[0][1], b"stc")
        self.assertNotIn(7, gate._offload_blocks)
        self.assertEqual(gate._offload_bytes, 0)

    def test_expired_request_is_ignored(self):
        self.install("engine-a")
        gate.request_peer_release()
        path = gate.handoff_path()
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["ts"] -= 3600
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.install("engine-b")
        self.assertFalse(gate.peer_release_pending())


class ScheduleTests(unittest.TestCase):
    def scheduler(self, rpc, epoch=1, pressure=False, probes=16):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_rpc = rpc
        value._gate_pressure = pressure
        value._kvcached_epoch = epoch
        value._gate_probe_epochs = probes
        value.kv_cache_manager = NS(coordinator=None)
        value.actions = []
        value._release_cold_prefix = lambda limit=None: value.actions.append("evict")
        return value

    def run_schedule(self, value, tokens):
        output = NS(total_num_scheduled_tokens=tokens)
        return value.schedule(output)

    def test_free_target_releases_only_the_deficit(self):
        # The controller names the room the peer needs; the engine converts it
        # to a mapped ceiling at the current device free.
        original_mapped = gate.mapped_bytes
        original_free = gate.device_free_bytes
        try:
            gate.mapped_bytes = lambda: 10_000
            gate.device_free_bytes = lambda: 2_000
            value = object.__new__(Scheduler)
            self.assertEqual(
                value._shrink_mapped_target({'bytes': 4, 'free_bytes': 5_000}),
                7_000)
            # Already enough room: nothing needs to be released.
            self.assertEqual(
                value._shrink_mapped_target({'bytes': 4, 'free_bytes': 1_000}),
                10_000)
            # Without a free target the mapped ceiling is used unchanged.
            self.assertEqual(value._shrink_mapped_target({'bytes': 4}), 4)
        finally:
            gate.mapped_bytes = original_mapped
            gate.device_free_bytes = original_free

    def test_idle_without_pressure_neither_evicts_nor_retires(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=3)
        self.run_schedule(value, 0)
        # Retiring on an empty step is cheap, but nothing is retired when no
        # rank reports pressure, and no prefix is sacrificed.
        self.assertEqual(rpc.actions, ["idle"])
        self.assertEqual(value.actions, [])

    def test_idle_evicts_only_after_a_rank_reports_pressure(self):
        rpc = Rpc(True, reclaimed=48)
        value = self.scheduler(rpc, epoch=3)
        self.run_schedule(value, 0)
        self.assertEqual(rpc.actions, ["idle"])
        self.assertEqual(value.actions, ["evict"])

    def test_busy_probe_surveys_pressure_even_after_a_low_sample(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc, epoch=16, pressure=False)
        self.run_schedule(value, 7)
        # The old heartbeat required _gate_pressure, so this call never ran.
        self.assertEqual(rpc.actions, ["status"])
        self.assertEqual(value.actions, ["evict"])

    def test_busy_probe_between_periods_is_silent(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc, epoch=5, pressure=False)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, [])
        self.assertEqual(value.actions, [])

    def test_busy_probe_reports_no_pressure_without_evicting(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=32, pressure=False)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, ["status"])
        self.assertEqual(value.actions, [])

    def test_in_process_gate_retires_before_evicting(self):
        arena = FakeArena(budget=100, charged=100)
        gate.install(arena, FakeOwners({"0": {0}}))
        try:
            value = self.scheduler(None, epoch=4)
            self.run_schedule(value, 0)
            self.assertEqual(len(arena.transitions), 1)
            self.assertEqual(value.actions, ["evict"])
        finally:
            gate.clear()


class OffloadSafetyTests(unittest.TestCase):
    """An unknown live-page map must refuse the offload, not ignore it."""

    def setUp(self):
        gate._offload_pages.clear()
        gate._offload_blocks.clear()
        gate._offload_bytes = 0

    def tearDown(self):
        self.setUp()
        gate.clear()

    def test_offload_refuses_when_the_protection_map_is_unknown(self):
        class Layout:
            groups = [0]

            def pages_for(self, pairs):
                return {"0": {0}}

        class Owners:
            layout = Layout()

            def required_pages(self):
                return {"0": frozenset({0})}

            def required_pages_excluding(self, pairs):
                raise RuntimeError("owner table unavailable")

        class Arena:
            def __init__(self):
                self.offloads = []

            def offload_pages(self, pages=None, budget_bytes=None):
                self.offloads.append((pages, budget_bytes))
                return {}

        arena = Arena()
        gate.install(arena, Owners())
        self.assertEqual(gate.offload_blocks({7: "h7"}), 0)
        # Nothing was copied or unmapped: fail closed on data correctness.
        self.assertEqual(arena.offloads, [])
        self.assertEqual(gate.offload_status(),
                         {"blocks": 0, "pages": 0, "bytes": 0})


if __name__ == "__main__":
    unittest.main()
