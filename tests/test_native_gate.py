# SPDX-License-Identifier: Apache-2.0
"""Gate registration and scheduling decisions without vLLM or a device.

These pin three failure modes found in review of the elastic gate: a gate
registered before the owner table exists, cold prefixes evicted before any rank
reports pressure, and a busy heartbeat that stops probing once a sample came
back low.
"""

import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


gate = load("native_gate_under_test", "kvcached/integration/vllm/native_gate.py")


class StubScheduler:
    def _free_blocks(self, request):
        self.released.append(self.requests.pop(request))

    def update_from_output(self, request):
        self._free_blocks(request)
        self.finished_req_ids.add(request)
        return request

    def finish_requests(self, request):
        self._free_blocks(request)
        self.finished_req_ids.add(request)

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

    def reclaim(self, required, target_bytes=None):
        self.transitions.append(required)
        return 48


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
                     epoch=kwargs["epoch"], poisoned=False,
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


class SchedulerFixture:

    def scheduler(self, rpc, epoch=1, probes=16):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_enabled = True
        value._drain_on_finish = False
        value._finished_gate_epoch = None
        value._wake_reserve = 0
        value.released = []
        value.finished_req_ids = set()
        value._gate_rpc = rpc
        value.vllm_config = NS(parallel_config=NS(world_size=2 if rpc else 1))
        value.requests = {}
        value._kvcached_epoch = epoch
        value._gate_probe_epochs = probes
        value.kv_cache_manager = NS(coordinator=None)
        value.actions = []
        value._release_cold_prefix = lambda: value.actions.append("evict")
        return value

    def run_schedule(self, value, tokens):
        output = NS(total_num_scheduled_tokens=tokens, finished_req_ids=set())
        return value.schedule(output)


class ScheduleTests(SchedulerFixture, unittest.TestCase):
    def test_native_release_hook_is_inherited_for_finish_and_cancel(self):
        self.assertIs(Scheduler._free_blocks, StubScheduler._free_blocks)
        s = self.scheduler(None)
        for batch in range(2):
            s.requests = {"complete": 2 * batch, "cancel": 2 * batch + 1}
            s.update_from_output("complete")
            s.finish_requests("cancel")
            self.assertFalse(s.requests)
        self.assertEqual(s.released, [0, 1, 2, 3])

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
        value = self.scheduler(rpc, epoch=16)
        self.run_schedule(value, 7)
        # The old heartbeat required _gate_pressure, so this call never ran.
        self.assertEqual(rpc.actions, ["status"])
        self.assertEqual(value.actions, ["evict"])

    def test_busy_probe_between_periods_is_silent(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc, epoch=5)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, [])
        self.assertEqual(value.actions, [])

    def test_busy_probe_reports_no_pressure_without_evicting(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=32)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, ["status"])
        self.assertEqual(value.actions, [])

    def test_failed_or_incomplete_rpc_does_not_authorize_eviction(self):
        first, second = Rpc(True)("gate", kwargs=dict(action="idle", epoch=1))
        for rows in ([], [first], [first, first], [first, None],
                     [first, dict(second, ok=False)], [first, dict(second, epoch=0)],
                     [first, dict(second, poisoned=True)], [first, dict(second, action="status")]):
            with self.subTest(rows=rows):
                value = self.scheduler(lambda *args, **kwargs: rows)
                with self.assertRaises(RuntimeError):
                    self.run_schedule(value, 0)
                self.assertEqual(value.actions, [])
                self.assertEqual(value._kvcached_epoch, 1)

    def test_rpc_timeout_is_not_low_pressure(self):
        def timeout(*args, **kwargs):
            raise TimeoutError("missing rank")
        with self.assertRaises(TimeoutError):
            self.run_schedule(self.scheduler(timeout), 0)

    def test_prefix_eviction_refreshes_ownership_in_same_step(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc)
        value._release_cold_prefix = lambda: 1
        seen = []

        def snapshot(*args, epoch, **kwargs):
            seen.append(epoch)
            return len(seen)

        with patch.dict(namespace, snapshot_ownership=snapshot):
            output = self.run_schedule(value, 0)
        self.assertEqual(rpc.actions, ["idle", "idle"])
        self.assertEqual(seen, [2, 2])
        self.assertEqual(output.kvcached_ownership, 2)

    def test_cold_prefix_stops_at_limit_without_visiting_rest_of_queue(self):
        value = self.scheduler(None)
        del value._release_cold_prefix
        selected = []
        first = NS(block_id=7, block_hash="cold", ref_cnt=0, is_null=False)
        # No next_free_block on first. Reading past the limit would fail.
        queue = NS(fake_free_list_head=NS(next_free_block=first), fake_free_list_tail=object())
        pool = NS(free_block_queue=queue, cached_block_hashes_by_block={},
                  _reuse_watchers={}, evict_blocks=selected.append)
        value.kv_cache_manager.coordinator = NS(block_pool=pool)
        with patch.dict(os.environ, KVCACHED_NATIVE_IDLE_PREFIX_EVICT="1"):
            self.assertEqual(value._release_cold_prefix(), 1)
        self.assertEqual(selected, [{7}])


class GateWorkerTests(SchedulerFixture, unittest.TestCase):
    """Actual scheduler and worker methods, with CPU-backed physical pages."""

    def setUp(self):
        from test_native_capacity_worker import WorkerTests, namespace as worker_ns
        self.fixture = WorkerTests()
        self.fixture.setUp()
        worker = self.fixture.worker
        worker.native_capacity_enabled = False
        arena = worker.native_arena
        arena.operations = FakeArena().operations
        arena.reclaim = arena.residency.reclaim
        self.worker = worker
        self.pages = arena.residency
        self.scheduler_instance = self.scheduler(None, epoch=0)
        self.current = self.fixture.snapshot()
        for context in (patch.dict(worker_ns, native_gate=gate, time=time),
                        patch.dict(namespace, snapshot_ownership=lambda *a, **kw: self.current),
                        patch.dict(os.environ, KVCACHED_NATIVE_IDLE_RECLAIM_UTILIZATION="0.75",
                                   KVCACHED_NATIVE_ENSURE_WAIT_S="1")):
            context.start()
            self.addCleanup(context.stop)
        gate.install(arena, worker.native_owners, worker)
        self.addCleanup(gate.clear)

    def step(self, snapshot, tokens=0, finished=()):
        self.current = snapshot
        output = self.scheduler_instance.schedule(
            NS(total_num_scheduled_tokens=tokens, finished_req_ids=set(finished)))
        self.worker._execute_with_residency(output)

    def test_single_final_step_retires_request_but_keeps_copy_endpoint(self):
        self.step(self.fixture.snapshot(((0, 1), (1, 2))), tokens=5)
        self.assertEqual(self.pages.mapped["0"], {0, 16, 32})
        self.step(self.fixture.snapshot(epoch=2, copies=((1, 2),)), finished=["a"])
        self.assertEqual(self.pages.mapped["0"], {0, 32})
        self.assertEqual(self.worker.native_epoch, 2)

    def test_new_idle_copy_target_is_backed_by_execution(self):
        self.step(self.fixture.snapshot(copies=((0, 3),)))
        self.assertEqual(self.pages.mapped["0"], {0, 48})

    def test_finish_drain_is_optional_and_only_applies_to_last_request(self):
        self.worker.native_arena.operations = FakeArena(charged=10).operations
        self.step(self.fixture.snapshot(((0, 1),)), tokens=1)
        self.step(self.fixture.snapshot(epoch=2), finished=["a"])
        self.assertEqual(self.pages.mapped["0"], {0, 16})
        self.scheduler_instance._drain_on_finish = True
        self.scheduler_instance.requests = {"active": object()}
        self.step(self.fixture.snapshot(epoch=3), finished=["b"])
        self.assertEqual(self.pages.mapped["0"], {0, 16})
        self.scheduler_instance.requests = {}
        self.step(self.fixture.snapshot(epoch=4), finished=["active"])
        self.assertEqual(self.pages.mapped["0"], {0})
        self.assertEqual(self.scheduler_instance.actions, [])

    def test_last_output_releases_without_extra_step_and_preserves_epoch(self):
        s = self.scheduler_instance
        s._drain_on_finish = True
        s.requests = {"a": 1, "b": 2}
        self.worker.native_arena.operations = FakeArena(charged=10).operations
        self.step(self.fixture.snapshot(((0, 1), (1, 2))), tokens=5)
        self.current = self.fixture.snapshot(epoch=2)
        s.update_from_output("a")
        self.assertEqual(self.pages.mapped["0"], {0, 16, 32})
        self.assertEqual(s.update_from_output("b"), "b")
        self.assertEqual(self.pages.mapped["0"], {0})
        self.assertEqual(s.finished_req_ids, {"a", "b"})
        self.assertEqual((s._kvcached_epoch, self.worker.native_epoch), (1, 1))
        self.step(self.fixture.snapshot(((0, 1),), epoch=2), tokens=1)
        self.assertEqual(self.pages.mapped["0"], {0, 16})

    def test_low_pressure_reserve_only_requests_driver_deficit(self):
        s = self.scheduler_instance
        s._wake_reserve = 143
        s.requests = {"a": 1}
        arena = self.worker.native_arena
        arena.operations = FakeArena(charged=10).operations
        self.step(self.fixture.snapshot(((0, 1),)), tokens=1)
        self.current = self.fixture.snapshot(epoch=2)
        with patch.object(arena, 'reclaim', return_value=0) as release:
            s.update_from_output("a")
            release.assert_called_once_with({"0": {0}}, 20)
            reply = self.worker.kvcached_native_gate(
                'idle', 1, self.current, reserve_bytes=122)
            self.assertFalse(reply['triggered'])
            self.assertEqual(reply['shortfall'], 0)
            reply = self.worker.kvcached_native_gate(
                'idle', 1, self.current, reserve_bytes=457)
            self.assertFalse(reply['ok'])
            self.assertEqual(release.call_count, 1)

    def test_cleanup_does_not_refill_consumed_wake_reserve(self):
        s = self.scheduler_instance
        s._wake_reserve = 143
        s.requests = {"a": 1}
        arena = self.worker.native_arena
        arena.operations = FakeArena(charged=10).operations
        self.step(self.fixture.snapshot(((0, 1),)), tokens=1)
        self.current = self.fixture.snapshot(epoch=2)
        with patch.object(arena, 'reclaim', return_value=16) as release:
            s.update_from_output("a")
            self.step(self.current, finished=["a"])
            self.step(self.fixture.snapshot(epoch=3))
            release.assert_called_once_with({"0": {0}}, 20)

    def test_deferred_free_waits_for_regular_cleanup(self):
        s = self.scheduler_instance
        s._drain_on_finish = True
        s.requests = {"a": 1}
        s.deferred_frees = [1]
        self.step(self.fixture.snapshot(((0, 1),)), tokens=1)
        s.update_from_output("a")
        self.assertEqual(self.pages.mapped["0"], {0, 16})

    def test_relieved_pressure_skips_cold_prefix_eviction(self):
        samples = iter([100, 40])
        self.worker.native_arena.operations.physical_budget_state = lambda: dict(
            budget_bytes=100, charged_bytes=next(samples))
        self.pages.ensure({"0": {0, 16}})
        self.step(self.fixture.snapshot())
        self.assertEqual(self.pages.mapped["0"], {0})
        self.assertEqual(self.scheduler_instance.actions, [])

    def test_held_mode_never_retires(self):
        self.worker.native_elastic = False
        self.pages.ensure(self.pages.full())
        self.step(self.fixture.snapshot())
        self.assertEqual(self.pages.mapped, self.pages.full())
        self.assertEqual(self.scheduler_instance.actions, [])

    def test_stale_snapshot_fails_before_unmap(self):
        self.pages.ensure({"0": {0, 16}})
        with self.assertRaisesRegex(RuntimeError, "epoch or layout"):
            self.step(self.fixture.snapshot(epoch=3))
        self.assertEqual(self.pages.mapped["0"], {0, 16})

    def test_busy_rejection_does_not_swallow_retirement_failures(self):
        def reject(required):
            raise RuntimeError("capacity_exhausted: test")
        self.pages.ensure({"0": {0, 16}})
        self.worker.native_arena.ensure = reject
        self.fixture.memory.fail_prepare = 0
        with self.assertRaisesRegex(RuntimeError, "retirement preparation failed"):
            self.step(self.fixture.snapshot(((0, 2),)), tokens=2)
        self.assertEqual(self.pages.mapped["0"], {0, 16})

    def test_disabled_scheduler_ignores_registered_gate(self):
        self.scheduler_instance._gate_enabled = False
        self.pages.ensure({"0": {0, 16}})
        self.run_schedule(self.scheduler_instance, 0)
        self.assertEqual(self.pages.mapped["0"], {0, 16})
        self.assertEqual(self.scheduler_instance.actions, [])

    def test_ledger_read_failure_cannot_evict_prefix(self):
        def fail():
            raise RuntimeError("ledger unavailable")
        self.worker.native_arena.operations.physical_budget_state = fail
        with self.assertRaisesRegex(RuntimeError, "ledger unavailable"):
            self.step(self.fixture.snapshot())
        self.assertEqual(self.scheduler_instance.actions, [])

    def test_fence_failure_poison_is_not_zero_reclaimed(self):
        self.pages.ensure({"0": {0, 16}})
        self.fixture.memory.fence_ok = False
        with self.assertRaisesRegex(RuntimeError, "device error"):
            self.step(self.fixture.snapshot())
        self.assertTrue(self.pages.poisoned)
        self.assertEqual(self.worker.executions, 0)


if __name__ == "__main__":
    unittest.main()
