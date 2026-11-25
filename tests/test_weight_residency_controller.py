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


class ShrinkChannelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def acknowledge(self, channel, generation, mapped):
        with open(channel.path + ".ack", "w", encoding="utf-8") as handle:
            json.dump({"generation": generation, "mapped_bytes": mapped}, handle)

    def test_request_wait_and_clear(self):
        channel = controller.ShrinkChannel(self.directory, "dev-test", "llm",
                                           1024, 1.0)
        channel.request(7)
        with open(channel.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["target"], "llm")
        self.assertEqual(payload["generation"], 7)
        self.acknowledge(channel, 7, 512)
        self.assertEqual(channel.wait(7), 512)
        channel.clear(7)
        self.assertFalse(os.path.exists(channel.path))

    def test_stale_generation_times_out(self):
        channel = controller.ShrinkChannel(self.directory, "dev-test", "llm",
                                           1024, 0.05)
        self.acknowledge(channel, 3, 256)
        self.assertIsNone(channel.wait(4))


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
                         {"kv_usage": 0.42, "running": 3.0})


if __name__ == "__main__":
    unittest.main()
