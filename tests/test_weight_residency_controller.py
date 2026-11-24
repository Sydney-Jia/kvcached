# SPDX-License-Identifier: Apache-2.0
"""Sleep/wake decision rules for the weight residency controller."""

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "weight_residency_controller_under_test",
    ROOT / "tools/weight_residency_controller.py")
controller = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = controller
spec.loader.exec_module(controller)


def decide(**overrides):
    arguments = dict(now=1000.0, last_use=900.0, hold_until=950.0,
                     grace_s=30.0, hold_s=20.0, running=0,
                     kv_usage=0.8, kv_threshold=0.6, sleeping=False)
    arguments.update(overrides)
    return controller.should_sleep(**arguments)


class ShouldSleepTests(unittest.TestCase):
    def test_all_conditions_met(self):
        self.assertTrue(decide())

    def test_already_sleeping(self):
        self.assertFalse(decide(sleeping=True))

    def test_requests_running(self):
        self.assertFalse(decide(running=1))

    def test_inside_grace_period(self):
        self.assertFalse(decide(now=920.0, last_use=900.0, grace_s=30.0))

    def test_inside_hold_after_wake(self):
        self.assertFalse(decide(now=960.0, hold_until=980.0,
                                grace_s=30.0, hold_s=20.0))

    def test_hold_since_last_use(self):
        # last_use + hold_s is a second, independent hold window.
        self.assertFalse(decide(now=1000.0, last_use=995.0, hold_until=950.0,
                                grace_s=30.0, hold_s=20.0))

    def test_low_kv_usage(self):
        self.assertFalse(decide(kv_usage=0.2))

    def test_threshold_is_inclusive(self):
        self.assertTrue(decide(kv_usage=0.6, kv_threshold=0.6))


if __name__ == "__main__":
    unittest.main()
