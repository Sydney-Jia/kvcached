# SPDX-License-Identifier: Apache-2.0
"""Value-density eviction ordering without vLLM or a device."""

import importlib.util
import math
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


value = load("native_value_under_test", "kvcached/integration/vllm/native_value.py")


class SelectTests(unittest.TestCase):
    def test_lowest_scores_are_evicted_first(self):
        scored = [(0.9, 1), (0.1, 2), (0.5, 3)]
        self.assertEqual(value.select_evictions(scored, 2, 0, 10), [2, 3])

    def test_highest_scores_are_preserved_first(self):
        # Offload picks the warm end of the cache; eviction picks the cold end.
        scored = [(0.9, 1), (0.1, 2), (0.5, 3)]
        self.assertEqual(value.select_preserved(scored, 2), [1, 3])
        self.assertEqual(value.select_preserved(scored, 0), [])

    def test_limit_is_respected(self):
        scored = [(index / 10, index) for index in range(5)]
        self.assertEqual(len(value.select_evictions(scored, 2, 0, 10)), 2)

    def test_floor_protects_blocks(self):
        scored = [(index / 10, index) for index in range(5)]
        # Five cached blocks, floor three: at most two may leave.
        self.assertEqual(value.select_evictions(scored, 5, 3, 5), [0, 1])

    def test_floor_above_cached_evicts_nothing(self):
        self.assertEqual(value.select_evictions([(0.1, 1)], 5, 10, 3), [])

    def test_zero_limit_or_floor_only(self):
        scored = [(0.1, 1)]
        self.assertEqual(value.select_evictions(scored, 0, 0, 3), [])
        self.assertEqual(value.select_evictions(scored, 3, 3, 3), [])


class NoteHitsTests(unittest.TestCase):
    class Block:
        def __init__(self, block_id):
            self.block_id = block_id

    def test_none_single_and_list(self):
        tracker = value.PrefixReuseTracker(tau_s=10)
        value.note_hits(tracker, None)
        value.note_hits(tracker, self.Block(1))
        now = time.monotonic()
        self.assertAlmostEqual(tracker.score(1, now=now), 1.0, places=3)
        # vLLM returns a list when several groups share the hash.
        value.note_hits(tracker, [self.Block(2), self.Block(3)])
        now = time.monotonic()
        self.assertGreater(tracker.score(2, now=now), 0)
        self.assertGreater(tracker.score(3, now=now), 0)


class TrackerTests(unittest.TestCase):
    def test_idle_score_decays_with_time(self):
        tracker = value.PrefixReuseTracker(tau_s=10)
        tracker.observe(7, now=100)
        self.assertAlmostEqual(tracker.score(7, now=100), 1.0)
        self.assertAlmostEqual(tracker.score(7, now=110), math.exp(-1), places=6)

    def test_hit_resets_clock_and_learns_interval(self):
        tracker = value.PrefixReuseTracker(tau_s=100)
        tracker.note_hit(1, now=0)
        tracker.note_hit(2, now=10)
        self.assertLess(tracker.tau_s, 100)
        self.assertAlmostEqual(tracker.score(2, now=10), 1.0)
        # A block that was used later outranks one idle for longer.
        self.assertGreater(tracker.score(2, now=20), tracker.score(1, now=20))

    def test_forget_drops_state(self):
        tracker = value.PrefixReuseTracker(tau_s=10)
        tracker.observe(1, now=0)
        tracker.forget([1])
        self.assertEqual(tracker.score(1, now=0), 0.0)

    def test_switch_and_knobs_default_off(self):
        os.environ.pop("KVCACHED_NATIVE_VALUE_EVICT", None)
        self.assertFalse(value.enabled())
        os.environ["KVCACHED_NATIVE_VALUE_EVICT"] = "1"
        try:
            self.assertTrue(value.enabled())
        finally:
            os.environ.pop("KVCACHED_NATIVE_VALUE_EVICT", None)


if __name__ == "__main__":
    unittest.main()
