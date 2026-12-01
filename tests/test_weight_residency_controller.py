# SPDX-License-Identifier: Apache-2.0
"""Sleep/wake decision rules for the weight residency controller."""

import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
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
                     kv_usage=0.8, kv_threshold=0.6, sleeping=False,
                     capacity_waiting=0, waiting=0)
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

    def test_capacity_waiting_alone_means_memory_is_wanted(self):
        # Cached prefix blocks report as free in kv_cache_usage_perc; a request
        # denied by elastic admission is the unambiguous pressure signal.
        self.assertTrue(decide(kv_usage=0.0, capacity_waiting=2))

    def test_queued_request_blocks_sleep(self):
        # A queued request is work the engine already accepted; sleeping would
        # strand it until the next hint.
        self.assertFalse(decide(waiting=1))


class ShrinkChannelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def acknowledge(self, channel, generation, mapped, free=None):
        payload = {"generation": generation, "mapped_bytes": mapped}
        if free is not None:
            payload["free_bytes"] = free
        with open(channel.path + ".ack", "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def test_request_wait_and_clear(self):
        channel = controller.ShrinkChannel(self.directory, "dev-test", "llm",
                                           1024, 1.0)
        channel.request(7)
        with open(channel.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["target"], "llm")
        self.assertEqual(payload["generation"], 7)
        self.acknowledge(channel, 7, 512, free=2048)
        self.assertEqual(channel.wait(7),
                         {"mapped_bytes": 512, "free_bytes": 2048})
        self.assertEqual(channel.poll(7)["free_bytes"], 2048)
        channel.clear(7)
        self.assertFalse(os.path.exists(channel.path))

    def test_free_target_is_sent_with_the_request(self):
        channel = controller.ShrinkChannel(self.directory, "dev-test", "llm",
                                           1024, 1.0, free_target_bytes=4096)
        channel.request(9)
        with open(channel.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["free_bytes"], 4096)

    def test_stale_generation_times_out(self):
        channel = controller.ShrinkChannel(self.directory, "dev-test", "llm",
                                           1024, 0.05)
        self.acknowledge(channel, 3, 256)
        self.assertIsNone(channel.wait(4))

    def test_wake_window_file_lifecycle(self):
        window = controller.WakeWindow(self.directory, "dev-test", 30)
        window.begin()
        self.assertTrue(os.path.exists(window.path))
        with open(window.path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["ttl_s"], 30)
        window.end()
        self.assertFalse(os.path.exists(window.path))
        window.end()  # idempotent when already gone


class StubEngine:
    def __init__(self, name, metrics):
        self.name = name
        self.payload = metrics
        self.sleepable = True
        self.posts = []
        self.pokes = 0
        self.sleeping = False
        self.post_delay = 0.0

    def metrics(self):
        return dict(self.payload)

    def post(self, path, timeout=300):
        self.posts.append(path)
        if self.post_delay:
            time.sleep(self.post_delay)
        return 0.1, "{}"

    def is_sleeping(self):
        return self.sleeping

    def poke(self):
        self.pokes += 1


class FakeWake:
    def __init__(self):
        self.begins = 0
        self.ends = 0

    def begin(self):
        self.begins += 1

    def end(self):
        self.ends += 1


class FakeShrink:
    target_bytes = 1024

    def __init__(self, ack=None, free=None):
        self.generations = []
        self.cleared = None
        self.answer = (ack if ack is not None
                       else {"mapped_bytes": 42, "free_bytes": free})

    def request(self, generation):
        self.generations.append(generation)

    def poll(self, generation):
        return self.answer

    def wait(self, generation):
        return self.answer

    def clear(self, generation):
        self.cleared = generation


class ControllerPressureTests(unittest.TestCase):
    def test_last_kv_sample_stands_when_the_engine_goes_idle(self):
        # vLLM stops exporting kv_cache_usage_perc once a step schedules
        # nothing, but the cached prefix blocks still hold the pool.
        llm = StubEngine("llm", {"kv_usage": 0.5, "running": 0.0})
        vlm = StubEngine("vlm", {"kv_usage": 0.0, "running": 2.0})
        subject = controller.Controller([llm, vlm], pressure_from="llm",
                                        grace_s=0.0, hold_s=0.0,
                                        kv_threshold=0.3)
        subject.tick()
        self.assertEqual(vlm.posts, [])
        vlm.payload["running"] = 0.0
        llm.payload = {"running": 0.0}
        subject.tick()
        self.assertEqual(vlm.posts, ["/sleep?level=1"])

    def test_engine_activity_refreshes_the_awake_window(self):
        llm = StubEngine("llm", {"kv_usage": 0.5})
        vlm = StubEngine("vlm", {"running": 1.0, "waiting": 0.0})
        subject = controller.Controller([llm, vlm], pressure_from="llm",
                                        grace_s=0.0, hold_s=10.0,
                                        kv_threshold=0.3)
        subject.last_use["vlm"] = -1e9  # pretend the last use is ancient
        subject.tick()                  # sees the running request
        vlm.payload["running"] = 0.0
        subject.tick()                  # idle, but inside the refreshed hold
        self.assertEqual(vlm.posts, [])

    def test_queued_work_wakes_a_sleeping_engine_without_a_hint(self):
        llm = StubEngine("llm", {"kv_usage": 0.5})
        vlm = StubEngine("vlm", {"running": 0.0, "waiting": 1.0})
        vlm.sleeping = True
        subject = controller.Controller([llm, vlm], pressure_from="llm",
                                        grace_s=0.0, hold_s=0.0,
                                        kv_threshold=0.3)
        subject.tick()
        self.assertEqual(vlm.posts, ["/wake_up"])
        self.assertFalse(subject.sleeping["vlm"])

    def test_hint_shrinks_then_wakes_and_nudges_the_pressure_engine(self):
        llm = StubEngine("llm", {"kv_usage": 0.9})
        vlm = StubEngine("vlm", {"kv_usage": 0.0})
        vlm.sleeping = True
        vlm.post_delay = 0.05
        shrink = FakeShrink()
        wake = FakeWake()
        subject = controller.Controller([llm, vlm], pressure_from="llm",
                                        grace_s=0.0, hold_s=0.2,
                                        kv_threshold=0.3, shrink=shrink,
                                        wake=wake)
        before = time.monotonic()
        self.assertTrue(subject.hint("vlm"))
        deadline = time.time() + 2.0
        while not llm.pokes and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(llm.pokes, 1)
        self.assertEqual(vlm.posts, ["/wake_up"])
        self.assertEqual(shrink.cleared, shrink.generations[0])
        self.assertEqual((wake.begins, wake.ends), (1, 1))
        # The hold starts when the engine is awake, not when the hint arrived.
        self.assertGreaterEqual(subject.hold_until["vlm"] - before,
                                0.05 + 0.2 - 0.01)


class WakeGateTests(unittest.TestCase):
    """A missing or insufficient ACK must keep the peer asleep."""

    def make(self, shrink, need=0):
        llm = StubEngine("llm", {"kv_usage": 0.9})
        vlm = StubEngine("vlm", {"kv_usage": 0.0})
        vlm.sleeping = True
        subject = controller.Controller([llm, vlm], pressure_from="llm",
                                        grace_s=0.0, hold_s=0.0,
                                        kv_threshold=0.3, shrink=shrink,
                                        wake=FakeWake(), wake_need_bytes=need,
                                        wake_wait_s=0.0)
        return llm, vlm, subject

    def test_missing_ack_does_not_wake(self):
        shrink = FakeShrink(ack=None)
        shrink.answer = None
        llm, vlm, subject = self.make(shrink)
        self.assertFalse(subject.hint("vlm"))
        self.assertEqual(vlm.posts, [])
        self.assertIn("vlm", subject.pending)
        # The request stays pending: a retry must reuse its generation.
        self.assertFalse(subject.hint("vlm"))
        self.assertEqual(len(shrink.generations), 1)

    def test_pending_hint_retries_once_the_ack_arrives(self):
        shrink = FakeShrink(ack=None)
        shrink.answer = None
        llm, vlm, subject = self.make(shrink)
        self.assertFalse(subject.hint("vlm"))
        shrink.answer = {"mapped_bytes": 42, "free_bytes": None}
        subject.tick()  # sees the ACK and finishes the wake
        self.assertEqual(vlm.posts, ["/wake_up"])
        self.assertEqual(subject.pending, {})

    def test_insufficient_free_bytes_does_not_wake(self):
        shrink = FakeShrink(free=1000)
        llm, vlm, subject = self.make(shrink, need=2000)
        subject.wake_defer_s = 60.0
        self.assertFalse(subject.hint("vlm"))
        self.assertEqual(vlm.posts, [])
        # The stale ACK is dropped so the next attempt asks for a fresh shrink.
        self.assertEqual(subject.pending, {})
        self.assertEqual(shrink.cleared, shrink.generations[0])
        # Inside the backoff no second shrink is requested.
        self.assertFalse(subject.hint("vlm"))
        self.assertEqual(len(shrink.generations), 1)

    def test_hint_blocks_until_a_late_ack_wakes_the_peer(self):
        # The client request is already in flight; a slow offload must delay
        # the hint, not turn it into a 400 that strands the request.
        shrink = FakeShrink(ack=None)
        shrink.answer = None
        llm, vlm, subject = self.make(shrink)
        subject.wake_wait_s = 2.0

        def acknowledge_later():
            time.sleep(0.3)
            shrink.answer = {"mapped_bytes": 42, "free_bytes": None}

        threading.Thread(target=acknowledge_later, daemon=True).start()
        started = time.monotonic()
        self.assertTrue(subject.hint("vlm"))
        self.assertGreaterEqual(time.monotonic() - started, 0.25)
        self.assertEqual(vlm.posts, ["/wake_up"])

    def test_enough_free_bytes_wakes(self):
        shrink = FakeShrink(free=4096)
        llm, vlm, subject = self.make(shrink, need=2000)
        self.assertTrue(subject.hint("vlm"))
        self.assertEqual(vlm.posts, ["/wake_up"])


class EngineHttpTests(unittest.TestCase):
    """The controller must send an empty POST body and parse vLLM metrics."""

    @classmethod
    def setUpClass(cls):
        cls.seen = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                cls.seen["path"] = self.path
                cls.seen["body"] = self.rfile.read(length)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            def do_GET(self):
                text = (
                    "# HELP vllm:kv_cache_usage_perc usage\n"
                    'vllm:kv_cache_usage_perc{engine="0"} 0.42\n'
                    'vllm:num_requests_running{engine="0"} 3.0\n'
                    'vllm:num_requests_waiting_by_reason{engine="0",'
                    'reason="capacity"} 2.0\n'
                    'vllm:num_requests_waiting_by_reason{engine="0",'
                    'reason="deferred"} 0.0\n'
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(text)

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.engine = controller.Engine(
            "test", "http://127.0.0.1:%d" % cls.server.server_port,
            sleepable=True)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_post_sends_an_empty_body(self):
        self.engine.post("/sleep?level=1")
        self.assertEqual(self.seen["path"], "/sleep?level=1")
        self.assertEqual(self.seen["body"], b"")

    def test_metrics_are_parsed(self):
        self.assertEqual(self.engine.metrics(),
                         {"kv_usage": 0.42, "running": 3.0,
                          "capacity_waiting": 2.0})


if __name__ == "__main__":
    unittest.main()
