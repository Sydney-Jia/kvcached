# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

spec = importlib.util.spec_from_file_location(
    "physical_residency_test_module", Path(__file__).parents[1] / "kvcached/physical_residency.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Memory:
    def __init__(self):
        self.data = {0: {}, 1: {}}
        self.pending = {}
        self.fail_map = None
        self.fail_prepare = None
        self.fail_commit = None
        self.fail_abort = None
        self.fence_ok = True
        self.log = []

    def synchronize(self):
        self.log.append('fence')
        if not self.fence_ok:
            raise RuntimeError('device error')

    def map_to_kv_tensors_with_result(self, pages, pool):
        if pool == self.fail_map:
            return False, []
        self.data[pool].update({page: 'uninitialized' for page in pages})
        return True, pages

    def initialize(self, key, pages):
        self.data[int(key)].update({page: 0 for page in pages})

    def unmap_from_kv_tensors(self, pages, pool):
        for page in pages:
            del self.data[pool][page]
        return True

    def prepare_unmap_from_kv_tensors(self, pages, transaction, pool):
        self.log.append(('prepare', pool))
        if pool == self.fail_prepare:
            return False
        self.pending[transaction, pool] = {p: self.data[pool].pop(p) for p in pages}
        return True

    def abort_unmap_from_kv_tensors(self, transaction, pool):
        if pool == self.fail_abort:
            return False
        self.data[pool].update(self.pending.pop((transaction, pool)))
        return True

    def commit_unmap_from_kv_tensors(self, transaction, pool):
        if pool == self.fail_commit:
            return False
        self.pending.pop((transaction, pool))
        return True


class PhysicalTest(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.pool = module.PhysicalResidency(self.memory, self.memory.synchronize,
                                             self.memory.initialize)
        for index in range(2):
            self.pool.register(NS(key=str(index), reservation_bytes=48,
                                  size_bytes=41, page_bytes=16), index)

    def test_driver_out_of_memory_is_a_capacity_rejection(self):
        def explode(pages, pool):
            raise RuntimeError(
                "physical page allocation failed in Ascend: AscendCL error 207001")

        self.memory.map_to_kv_tensors_with_result = explode
        with self.assertRaisesRegex(RuntimeError, "^capacity_exhausted:"):
            self.pool.ensure({"0": {0}, "1": set()})
        self.assertEqual(self.pool.status()["mapped_bytes"], 0)
        self.assertFalse(self.pool.poisoned)

    def test_prefetch_maps_without_initializing_until_consumed(self):
        self.pool.prefetch({'0': {0, 16}, '1': {32}})
        # Speculative pages are mapped but deliberately not zeroed.
        self.assertEqual(self.memory.data, {0: {0: 'uninitialized', 16: 'uninitialized'},
                                            1: {32: 'uninitialized'}})
        self.assertEqual(self.pool.status()['mapped_bytes'], 48)
        # A consumer zeroes exactly the pages it requires, once.
        self.pool.ensure({'0': {0}, '1': {32}})
        self.assertEqual(self.memory.data[0], {0: 0, 16: 'uninitialized'})
        self.assertEqual(self.memory.data[1], {32: 0})
        self.pool.ensure({'0': {0}, '1': {32}})
        self.assertEqual(self.memory.data[0][0], 0)

    def test_prefetched_pages_retire_with_their_uninitialized_mark(self):
        self.pool.prefetch({'0': {0, 16}, '1': set()})
        self.assertEqual(self.pool.reclaim({'0': {0}, '1': set()}), 16)
        self.assertEqual(self.pool.uninitialized['0'], {0})
        self.assertEqual(self.pool.mapped['0'], {0})
        self.assertNotIn(16, self.memory.data[0])

    def test_reclaim_eligible_retires_only_the_requested_pages(self):
        self.pool.ensure(self.pool.full())
        # The background reclaimer releases bounded chunks: only page 16 is
        # offered here, so pages 0/32 stay mapped even though they are unowned.
        self.assertEqual(self.pool.reclaim({'0': {0}, '1': set()},
                                           eligible={'0': {16}, '1': set()}), 16)
        self.assertEqual(self.pool.mapped['0'], {0, 32})
        self.assertNotIn(16, self.memory.data[0])
        # A later chunk can release the remaining unowned page.
        self.assertEqual(self.pool.reclaim({'0': {0}, '1': set()},
                                           eligible={'0': {32}, '1': set()}), 16)
        self.assertEqual(self.pool.mapped['0'], {0})

    def test_reclaim_and_regrow_do_not_overwrite_live_shared_page(self):
        self.pool.ensure(self.pool.full())
        self.memory.data[0][16] = 'live state'
        self.assertEqual(self.pool.reclaim({'0': {16}, '1': {0}}), 64)
        self.assertEqual(self.memory.log[0], 'fence')
        self.pool.ensure({'0': {0, 16}, '1': {0}})
        self.assertEqual(self.memory.data[0], {0: 0, 16: 'live state'})
        self.assertEqual(self.pool.status()['mapped_bytes'], 48)

    def test_transition_reuses_capacity_without_double_backing(self):
        self.pool.ensure({'0': {0, 16}, '1': set()})
        self.memory.data[0][0] = 'live'
        original_map = self.memory.map_to_kv_tensors_with_result

        def bounded_map(pages, pool):
            occupied = sum(len(p) for p in self.memory.data.values())
            if occupied + len(pages) > 2:
                raise RuntimeError('capacity_exhausted: two pages only')
            return original_map(pages, pool)

        self.memory.map_to_kv_tensors_with_result = bounded_map
        required = {'0': {0}, '1': {32}}
        with self.assertRaisesRegex(RuntimeError, 'capacity_exhausted'):
            self.pool.ensure(required)
        change = self.pool.transition(required)
        self.assertEqual(change, {'reclaimed_bytes': 16, 'grown_bytes': 16})
        self.assertEqual(self.memory.data, {0: {0: 'live'}, 1: {32: 0}})

    def test_transition_growth_miss_preserves_required_live_data(self):
        self.pool.ensure({'0': {0, 16}, '1': set()})
        self.memory.data[0][0] = 'live'
        self.memory.fail_map = 1
        with self.assertRaises(MemoryError):
            self.pool.transition({'0': {0}, '1': {32}})
        self.assertEqual(self.memory.data, {0: {0: 'live'}, 1: {}})
        self.assertFalse(self.pool.poisoned)
        self.memory.fail_map = None
        self.pool.transition({'0': {0}, '1': {32}})
        self.assertEqual(self.memory.data[0][0], 'live')

    def test_transition_invalid_target_cannot_retire_anything(self):
        self.pool.ensure(self.pool.full())
        before = {key: dict(pages) for key, pages in self.memory.data.items()}
        with self.assertRaises(ValueError):
            self.pool.transition({'0': {0}, '1': {17}})
        self.assertEqual(self.memory.data, before)
        self.assertEqual(self.memory.log, [])

    def test_partial_growth_failure_rolls_back_only_new_pages(self):
        self.pool.ensure({'0': {0}, '1': {0}})
        self.memory.data[0][0] = 'live'
        self.memory.fail_map = 1
        with self.assertRaises(MemoryError):
            self.pool.ensure(self.pool.full())
        self.assertEqual(self.memory.data, {0: {0: 'live'}, 1: {0: 0}})
        self.assertEqual(self.pool.mapped, {'0': {0}, '1': {0}})
        self.assertFalse(self.pool.poisoned)

    def test_retirement_rollback_preserves_data(self):
        self.pool.ensure(self.pool.full())
        self.memory.data[0][32] = 'survive failed transaction'
        self.memory.fail_prepare = 1
        with self.assertRaises(RuntimeError):
            self.pool.reclaim({'0': {0}, '1': {0}})
        self.assertEqual(self.memory.data[0][32], 'survive failed transaction')
        self.assertEqual(self.pool.mapped, self.pool.full())
        self.assertFalse(self.pool.poisoned)

    def test_completion_failure_prevents_unmapping(self):
        self.pool.ensure(self.pool.full())
        self.memory.fence_ok = False
        with self.assertRaises(RuntimeError):
            self.pool.reclaim({'0': {0}, '1': {0}})
        self.assertEqual(self.pool.mapped, self.pool.full())
        self.assertFalse(self.memory.pending)
        self.assertTrue(self.pool.poisoned)

    def test_backend_quarantine_is_not_treated_as_capacity_shortage(self):
        class QuarantinedError(RuntimeError):
            pass

        self.pool.fatal_errors = (QuarantinedError,)

        def broken_map(*args):
            raise QuarantinedError('backend mapping state is uncertain')

        self.memory.map_to_kv_tensors_with_result = broken_map
        with self.assertRaises(QuarantinedError):
            self.pool.ensure(self.pool.full())
        self.assertTrue(self.pool.poisoned)
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            self.pool.ensure(self.pool.full())

    def test_failed_initialization_fences_then_discards_only_new_pages(self):
        self.pool.ensure({'0': {0}, '1': {0}})
        self.memory.data[0][0] = 'existing prefix'

        def fail_initialization(key, pages):
            raise RuntimeError('kernel submission failed')

        self.pool.initialize = fail_initialization
        with self.assertRaisesRegex(RuntimeError, 'kernel submission failed'):
            self.pool.ensure(self.pool.full())
        self.assertIn('fence', self.memory.log)
        self.assertEqual(self.memory.data, {0: {0: 'existing prefix'}, 1: {0: 0}})
        self.assertFalse(self.pool.poisoned)

    def test_failed_retirement_rollback_poison_prevents_reuse(self):
        self.pool.ensure(self.pool.full())
        self.memory.fail_prepare = 1
        self.memory.fail_abort = 0
        with self.assertRaisesRegex(RuntimeError, 'rollback failed'):
            self.pool.reclaim({'0': {0}, '1': {0}})
        self.assertTrue(self.pool.poisoned)
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            self.pool.ensure(self.pool.full())

    def test_partial_commit_cannot_restore_released_contents(self):
        self.pool.ensure(self.pool.full())
        self.memory.fail_commit = 1
        with self.assertRaisesRegex(RuntimeError, 'commit failed'):
            self.pool.reclaim({'0': {0}, '1': {0}})
        self.assertTrue(self.pool.poisoned)
        self.assertEqual(self.pool.mapped['0'], {0})
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            self.pool.reclaim({'0': {0}, '1': {0}})

    def test_invalid_snapshot_is_rejected_before_any_mapping(self):
        for pages in ({'0': {0}}, {'0': {49}, '1': {0}}, {'0': {1}, '1': {0}}):
            with self.assertRaises(ValueError):
                self.pool.ensure(pages)
        self.assertEqual(self.memory.data, {0: {}, 1: {}})


if __name__ == '__main__':
    unittest.main()
