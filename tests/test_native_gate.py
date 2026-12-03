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
    json=json,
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

    def __init__(self, pressure, reclaimed=0, peer=False):
        self.pressure, self.reclaimed, self.peer = pressure, reclaimed, peer
        self.actions = []
        self.payloads = []

    def __call__(self, method, kwargs=None):
        action = (kwargs or {}).get('action')
        self.actions.append(action)
        self.payloads.append(kwargs)
        pressure = self.pressure() if callable(self.pressure) else self.pressure
        return [dict(rank=rank, action=action, ok=True, pressure=pressure,
                     peer_release_pending=self.peer and rank == 0,
                     reclaimed=self.reclaimed if pressure or self.peer else 0)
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

    def test_worker_reports_peer_release_even_without_local_pressure(self):
        source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
        module = ast.parse(source.read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(module)
                      if isinstance(node, ast.FunctionDef)
                      and node.name == 'kvcached_native_gate')
        fake_gate = NS(installed=lambda: True, pressure=lambda: False,
                       peer_release_pending=lambda: True,
                       non_kv_bytes=lambda: 0, mapped_bytes=lambda: 1024,
                       device_mem_info=lambda: (2048, 4096))
        scope = {'native_gate': fake_gate}
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     str(source), 'exec'), scope)
        row = scope['kvcached_native_gate'](
            NS(rank=0, native_arena=object()), action='status')
        self.assertTrue(row['ok'])
        self.assertFalse(row['pressure'])
        self.assertTrue(row.get('peer_release_pending'))

    def test_capacity_wait_renews_release_request_until_mapping_succeeds(self):
        source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
        module = ast.parse(source.read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(module)
                      if isinstance(node, ast.FunctionDef)
                      and node.name == '_elastic_residency')
        clock = NS(now=0.0)
        def sleep(_seconds):
            clock.now += 1.1
        calls = []
        attempts = []
        def ensure(required):
            attempts.append(required)
            if len(attempts) < 4:
                raise RuntimeError('capacity_exhausted: peer holds pages')
            return 48
        fake_gate = NS(installed=lambda: True, wake_in_progress=lambda: False,
                       shrink_hold=lambda: False,
                       request_peer_release=lambda **kw: calls.append(kw),
                       clear_peer_release=lambda: None)
        scope = dict(native_gate=fake_gate, os=os,
                     time=NS(monotonic=lambda: clock.now, sleep=sleep),
                     is_capacity_rejection=lambda error: 'capacity_exhausted' in str(error))
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     str(source), 'exec'), scope)
        old = os.environ.get('KVCACHED_NATIVE_TORCH_FLOOR_BYTES')
        os.environ['KVCACHED_NATIVE_TORCH_FLOOR_BYTES'] = '0'
        try:
            worker = NS(native_arena=NS(ensure=ensure, transition=lambda _: None))
            result = scope['_elastic_residency'](worker, {'kv': {0}}, NS(hashes={}))
            self.assertEqual(result, 48)
            self.assertGreaterEqual(len(calls), 2)
        finally:
            if old is None:
                os.environ.pop('KVCACHED_NATIVE_TORCH_FLOOR_BYTES', None)
            else:
                os.environ['KVCACHED_NATIVE_TORCH_FLOOR_BYTES'] = old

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

    def test_other_rank_of_same_role_does_not_treat_request_as_foreign(self):
        os.environ['KVCACHED_NATIVE_ROLE'] = 'vlm'
        self.install('vlm-rank-0')
        gate.request_peer_release(1024, 'capacity')
        self.install('vlm-rank-1')
        self.assertFalse(gate.peer_release_pending())
        os.environ['KVCACHED_NATIVE_ROLE'] = 'llm'
        self.install('llm-rank-1')
        self.assertTrue(gate.peer_release_pending())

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

    def test_busy_peer_request_evicts_and_physically_reclaims_on_all_ranks(self):
        rpc = Rpc(False, reclaimed=48, peer=True)
        value = self.scheduler(rpc, epoch=16)
        limits = []
        value._evict_cold_prefixes = lambda limit: limits.append(limit) or [8, 9]
        self.run_schedule(value, 7)
        self.assertEqual(limits, [64])
        self.assertEqual(rpc.actions, ['status', 'reclaim_excluding'])
        self.assertEqual(rpc.payloads[-1]['block_ids'], [8, 9])
        self.assertEqual(value.actions, [])

    def test_idle_peer_request_reclaims_without_local_pressure(self):
        rpc = Rpc(False, reclaimed=48, peer=True)
        value = self.scheduler(rpc, epoch=3)
        limits = []
        value._evict_cold_prefixes = lambda limit: limits.append(limit) or [8]
        self.run_schedule(value, 0)
        self.assertEqual(limits, [64])
        self.assertEqual(rpc.actions, ['idle', 'reclaim_excluding'])
        self.assertEqual(rpc.payloads[-1]['block_ids'], [8])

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


class MultiRankShrinkTests(unittest.TestCase):
    """TP>1 shrink handoff, explicit device key, and RPC-backed valve."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kvcached-tp-gate-")
        self.saved_env = {k: os.environ.get(k) for k in (
            "KVCACHED_NATIVE_HANDOFF_DIR",
            "KVCACHED_NATIVE_DEVICE_KEY",
            "KVCACHED_NATIVE_ROLE",
            "KVCACHED_NATIVE_ADMIT_VALVE",
            "KVCACHED_NATIVE_ADMIT_VALVE_RATIO",
            "KVCACHED_NATIVE_ADMIT_CAP",
        )}
        os.environ["KVCACHED_NATIVE_HANDOFF_DIR"] = self.tmpdir
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-0"
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"

    def tearDown(self):
        gate.clear()
        for key, value in self.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _scheduler(self, rpc, *, num_blocks=100, free_blocks=100, kv_bytes=10_000):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_rpc = rpc
        value._gate_pressure = False
        value._gate_total_bytes = 0
        value._gate_non_kv_bytes = 0
        value._gate_mapped_bytes = 0
        value._gate_free_bytes = None
        value._kvcached_epoch = 1
        value._gate_probe_epochs = 16
        value._configured_max_num_seqs = 32
        value._dynamic_seqs = False
        value._wake_reserve_bytes = 4_000
        value._seq_kv_bytes = 1_000
        value._budget_margin_bytes = 1_000
        value._dynamic_seq_logged = None
        value._dynamic_active_limit = None
        value.max_num_running_reqs = 32
        value.max_num_active_reqs = 32
        value.running = []
        pool = NS(num_gpu_blocks=num_blocks,
                  get_num_free_blocks=lambda: free_blocks)
        value.kv_cache_manager = NS(coordinator=NS(block_pool=pool))
        value.cache_config = NS(kv_cache_memory_bytes=kv_bytes)
        value._release_cold_prefix = lambda limit=None: None
        return value

    def test_explicit_device_key_aligns_paths_without_arena(self):
        gate.clear()
        expected = gate.shrink_path()
        wake = gate.wake_path()
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-0"
        self.assertEqual(gate.shrink_path(), expected)
        self.assertEqual(gate.wake_path(), wake)
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-1"
        self.assertNotEqual(gate.shrink_path(), expected)

    def test_tp_shrink_fans_out_and_acks_worst_case_ranks(self):
        calls = []

        def rpc(method, kwargs=None):
            action = (kwargs or {}).get("action")
            block_ids = (kwargs or {}).get("block_ids")
            calls.append((action, block_ids))
            if action == "status":
                return [
                    dict(rank=0, ok=True, mapped_bytes=20_000, free_bytes=12_000,
                         total_bytes=100_000, non_kv_bytes=40_000),
                    dict(rank=1, ok=True, mapped_bytes=22_000, free_bytes=10_000,
                         total_bytes=100_000, non_kv_bytes=40_000),
                ]
            if action == "reclaim_excluding" and not block_ids:
                return [
                    dict(rank=0, ok=True, reclaimed=2_000,
                         mapped_bytes=18_000, free_bytes=14_000),
                    dict(rank=1, ok=True, reclaimed=2_000,
                         mapped_bytes=20_000, free_bytes=12_000),
                ]
            if action == "reclaim_excluding" and block_ids:
                return [
                    dict(rank=0, ok=True, reclaimed=10_000,
                         mapped_bytes=8_000, free_bytes=24_000),
                    dict(rank=1, ok=True, reclaimed=10_000,
                         mapped_bytes=10_000, free_bytes=22_000),
                ]
            raise AssertionError(f"unexpected rpc: {action} {block_ids}")

        value = self._scheduler(rpc)
        evicted_batches = []
        value._evict_cold_prefixes = lambda limit=None: (
            evicted_batches.append(limit) or [10, 11])
        gate.request_shrink("llm", 12_000, generation=42)
        value.schedule(NS(total_num_scheduled_tokens=5))

        self.assertEqual(len(evicted_batches), 1)
        self.assertLess(evicted_batches[0], 100)
        self.assertEqual(calls, [
            ("status", None),
            ("reclaim_excluding", []),
            ("reclaim_excluding", [10, 11]),
        ])
        with open(gate.shrink_path() + ".ack", encoding="utf-8") as handle:
            ack = json.load(handle)
        self.assertEqual(ack["generation"], 42)
        self.assertEqual(ack["mapped_bytes"], 10_000)
        self.assertEqual(ack["free_bytes"], 22_000)
        # Already answered generation must not re-fire on the next step.
        calls.clear()
        value.schedule(NS(total_num_scheduled_tokens=5))
        self.assertEqual(calls, [])

    def test_tp_shrink_skips_eviction_when_free_target_already_met(self):
        calls = []

        def rpc(method, kwargs=None):
            action = (kwargs or {}).get("action")
            calls.append(action)
            return [
                dict(rank=0, ok=True, mapped_bytes=20_000, free_bytes=52_000,
                     total_bytes=100_000, non_kv_bytes=40_000),
                dict(rank=1, ok=True, mapped_bytes=21_000, free_bytes=50_000,
                     total_bytes=100_000, non_kv_bytes=40_000),
            ]

        value = self._scheduler(rpc)
        evicted = []
        value._evict_cold_prefixes = lambda limit=None: evicted.append(limit) or []
        gate._write_json(gate.shrink_path(), dict(
            ts=time.time(), target="llm", bytes=12_000,
            free_bytes=45_000, generation=7))
        value.schedule(NS(total_num_scheduled_tokens=1))

        self.assertEqual(calls, ["status"])
        self.assertEqual(evicted, [])
        with open(gate.shrink_path() + ".ack", encoding="utf-8") as handle:
            ack = json.load(handle)
        self.assertEqual(ack["generation"], 7)
        self.assertEqual(ack["mapped_bytes"], 21_000)
        self.assertEqual(ack["free_bytes"], 50_000)

    def test_tp_dynamic_admission_and_valve_use_rpc_telemetry(self):
        os.environ["KVCACHED_NATIVE_ADMIT_VALVE"] = "1"
        os.environ["KVCACHED_NATIVE_ADMIT_VALVE_RATIO"] = "0.85"
        os.environ["KVCACHED_NATIVE_ADMIT_CAP"] = "16"

        def rpc(method, kwargs=None):
            return [
                dict(rank=0, ok=True, mapped_bytes=5_000, free_bytes=50_000,
                     total_bytes=100_000, non_kv_bytes=75_000),
                dict(rank=1, ok=True, mapped_bytes=6_000, free_bytes=48_000,
                     total_bytes=100_000, non_kv_bytes=75_000),
            ]

        # ceiling = 100_000 - 75_000 - 4_000 - 1_000 = 20_000
        # 50% active (10_000 < 0.85 * 20_000 = 17_000) -> opens to CAP=16
        value = self._scheduler(rpc, num_blocks=100, free_blocks=50, kv_bytes=20_000)
        value._apply_dynamic_seq_limit()
        self.assertEqual(value._awake_budget_bytes(), 20_000)
        self.assertEqual(value.max_num_active_reqs, 16)

        # 90% active (18_000 >= 17_000) with 3 running -> throttles to 3
        value.running = ["r1", "r2", "r3"]
        value.kv_cache_manager.coordinator.block_pool.get_num_free_blocks = lambda: 10
        value._apply_dynamic_seq_limit()
        self.assertEqual(value.max_num_active_reqs, 3)

    def test_shrink_blocks_uses_free_deficit_target_not_million_blocks(self):
        gib = 1 << 30
        value = self._scheduler(None, num_blocks=1000, free_blocks=500,
                                kv_bytes=20 * gib)
        shrink = {'bytes': 20 * gib, 'free_bytes': 24 * gib}
        original_mapped = gate.mapped_bytes
        original_free = gate.device_free_bytes
        try:
            gate.mapped_bytes = lambda: 20 * gib
            gate.device_free_bytes = lambda: 23 * gib
            target = value._shrink_mapped_target(shrink)
            self.assertEqual(target, 19 * gib)
            limit = value._shrink_blocks(shrink)
            self.assertGreater(limit, 0)
            self.assertLess(limit, 100)
            self.assertNotEqual(limit, 1 << 20)
            # When already below target (23 >= 24 false -> say 25 free -> target=mapped),
            # no blocks should be evicted.
            gate.device_free_bytes = lambda: 25 * gib
            self.assertEqual(value._shrink_blocks(shrink), 0)
        finally:
            gate.mapped_bytes = original_mapped
            gate.device_free_bytes = original_free


class RestoreFailureHandlingTests(unittest.TestCase):
    """4 MiB backup / 2 MiB quota: restore failures propagate and fail closed."""

    MIB = 1 << 20

    def setUp(self):
        gate._offload_pages.clear()
        gate._offload_blocks.clear()
        gate._offload_bytes = 0
        gate._restore_failures.clear()
        gate.clear()

    def tearDown(self):
        self.setUp()

    def _make_quota_arena(self, quota_bytes=2 * MIB, page_bytes=2 * MIB):
        class QuotaResidency:
            def __init__(self):
                self.storages = {"0": NS(page_bytes=page_bytes)}
                self.mapped = {"0": set()}

        class FakeSlice:
            def copy_(self, _src):
                return None

        class FakeTensor:
            def __getitem__(self, _span):
                return FakeSlice()

        class QuotaArena:
            def __init__(self, limit):
                self.limit = limit
                self.residency = QuotaResidency()
                self.raw = {"0": FakeTensor()}
                self.operations = NS(
                    physical_budget_state=lambda: dict(
                        budget_bytes=self.limit,
                        charged_bytes=sum(
                            len(pages) * self.residency.storages[k].page_bytes
                            for k, pages in self.residency.mapped.items()
                        ),
                    )
                )

            def ensure(self, wanted):
                extra = sum(
                    len(set(offsets) - self.residency.mapped.get(k, set()))
                    * self.residency.storages[k].page_bytes
                    for k, offsets in wanted.items()
                )
                charged = self.operations.physical_budget_state()["charged_bytes"]
                if charged + extra > self.limit:
                    raise RuntimeError("capacity_exhausted: quota exceeded")
                for k, offsets in wanted.items():
                    self.residency.mapped[k].update(offsets)
                return extra

        class Layout:
            groups = [0]

            @staticmethod
            def pages_for(pairs):
                pages = set()
                for _group, block_id in pairs:
                    if block_id == 7:
                        pages.update({0, 2 * RestoreFailureHandlingTests.MIB})
                    else:
                        pages.add(block_id * page_bytes)
                return {"0": pages}

        owners = NS(layout=Layout())
        arena = QuotaArena(quota_bytes)
        gate.install(arena, owners)
        return arena

    def test_restore_failure_reports_result_and_keeps_host_copy(self):
        self._make_quota_arena(quota_bytes=2 * self.MIB)
        gate._offload_blocks[7] = {
            "hash": "h7",
            "pages": [("0", 0), ("0", 2 * self.MIB)],
        }
        gate._offload_pages[("0", 0)] = (b"a" * (2 * self.MIB), 0, 2 * self.MIB)
        gate._offload_pages[("0", 2 * self.MIB)] = (
            b"b" * (2 * self.MIB), 0, 2 * self.MIB
        )
        gate._offload_bytes = 4 * self.MIB

        result = gate.restore_offloaded_result({7: "h7"})
        self.assertEqual(result["restored_bytes"], 0)
        self.assertIn(7, result["failed_blocks"])
        self.assertIn(7, gate.offloaded_block_ids())
        self.assertEqual(gate.offload_status()["bytes"], 4 * self.MIB)
        stats = gate.restore_stats()
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["failed_bytes"], 4 * self.MIB)

    def test_admit_restore_refuses_hit_under_4mib_backup_2mib_quota(self):
        arena = self._make_quota_arena(quota_bytes=2 * self.MIB)
        gate._offload_blocks[7] = {
            "hash": "h7",
            "pages": [("0", 0), ("0", 2 * self.MIB)],
        }
        gate._offload_pages[("0", 0)] = (b"a" * (2 * self.MIB), 0, 2 * self.MIB)
        gate._offload_pages[("0", 2 * self.MIB)] = (
            b"b" * (2 * self.MIB), 0, 2 * self.MIB
        )
        gate._offload_bytes = 4 * self.MIB

        sched = object.__new__(Scheduler)
        sched._restore_reserve = 0
        sched._restore_credit = None
        sched._restore_skipped = 0
        sched._restore_skipped_bytes = 0
        sched._restore_rejected_total = 0
        sched._restore_rejected_bytes_total = 0
        sched._restore_deferred_total = 0
        sched._step_restore_rejected = False
        sched._restore_failed = 0
        sched._restore_deferred = 0

        block = NS(block_id=7, block_hash="h7")
        # 1) Rejected upfront by available_budget_bytes() (2 MiB < 4 MiB).
        self.assertIsNone(sched._admit_restore([block]))
        self.assertTrue(sched._step_restore_rejected)
        self.assertEqual(sched._restore_skipped, 1)
        self.assertIn(7, gate.offloaded_block_ids())

        # 2) Even if _restore_room() optimistically grants room, actual
        # restore_offloaded_result() failure still rejects the cache hit.
        sched._restore_credit = 8 * self.MIB
        sched._step_restore_rejected = False
        arena.limit = 2 * self.MIB
        self.assertIsNone(sched._admit_restore([block]))
        self.assertTrue(sched._step_restore_rejected)
        self.assertEqual(sched._restore_failed, 1)
        self.assertIn(7, gate.offloaded_block_ids())

    def test_recompute_deferral_lets_smaller_ready_request_proceed(self):
        self._make_quota_arena(quota_bytes=2 * self.MIB)
        sched = object.__new__(Scheduler)
        sched._restore_gate = True
        sched._step_restore_rejected = True
        sched._restore_deferred = 0
        sched._restore_deferred_total = 0
        sched.cache_config = NS(block_size=16, kv_cache_memory_bytes=16 * self.MIB)
        pool = NS(num_gpu_blocks=8, get_cached_block=lambda *a, **k: None)
        freed = []
        sched.kv_cache_manager = NS(
            coordinator=NS(block_pool=pool),
            free=lambda req: freed.append(req.request_id),
        )

        # Parent scheduler without _ec_transfer_pending falls back cleanly.
        req_large = NS(request_id="req-a", num_tokens=32, num_computed_tokens=0)
        req_small = NS(request_id="req-b", num_tokens=16, num_computed_tokens=0)
        self.assertTrue(sched._ec_transfer_pending(req_large, 0))
        self.assertFalse(sched._ec_transfer_pending(req_small, 0))
        self.assertEqual(sched._restore_deferred, 1)
        self.assertEqual(sched._restore_deferred_total, 1)

        # Guarded allocate_slots rolls back if an unbackable block (id=7, 4 MiB)
        # slips through, while allowing a 2 MiB block (id=1).
        def guarded_allocate(request, block_ids):
            new_blocks = NS(get_block_ids=lambda: [block_ids])
            if (sched._step_restore_rejected and gate.installed()):
                extracted = sched._extract_block_ids(new_blocks)
                if extracted and not gate.ensure_blocks(extracted):
                    if getattr(request, "num_computed_tokens", 0) == 0:
                        sched.kv_cache_manager.free(request)
                    sched._restore_deferred += 1
                    sched._restore_deferred_total += 1
                    return None
            return new_blocks

        self.assertIsNone(guarded_allocate(req_large, [7]))
        self.assertEqual(freed, ["req-a"])
        ok_blocks = guarded_allocate(req_small, [1])
        self.assertIsNotNone(ok_blocks)

    def test_worker_fails_closed_on_restore_failure(self):
        worker_src = (
            ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        ).read_text(encoding="utf-8")
        self.assertIn("restore_offloaded_result(hashes)", worker_src)
        self.assertIn("kvcached_restore_failed", worker_src)


if __name__ == "__main__":
    unittest.main()
