#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Decide when an elastic engine keeps or releases its weights.

The controller lives outside the engines. It only reads vLLM metrics, accepts
intent hints from the agent, and calls the engine's sleep API. It never touches
KV pages or the residency ledger, so plain vLLM and the kvcached worker can use
the same controller.

    python tools/weight_residency_controller.py \
        --engine llm=http://127.0.0.1:8031 \
        --engine vlm=http://127.0.0.1:8040 \
        --sleepable vlm --pressure-from llm \
        --grace-s 30 --hold-s 60 --kv-threshold 0.6

The agent calls ``POST /hint {"target": "vlm"}`` as soon as a tool call is
recognised; the controller wakes the engine before the call is dispatched.
"""

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ShrinkChannel:
    """Ask an engine to release pages before the peer is woken."""

    def __init__(self, directory, device_key, role, target_bytes, timeout_s):
        digest = hashlib.sha1(device_key.encode()).hexdigest()[:12]
        self.path = os.path.join(directory,
                                 "kvcached-native-shrink-%s.json" % digest)
        self.role = role
        self.target_bytes = int(target_bytes)
        self.timeout_s = float(timeout_s)

    def request(self, generation):
        payload = dict(ts=time.time(), target=self.role,
                       bytes=self.target_bytes, generation=int(generation))
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(temporary, self.path)

    def wait(self, generation):
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            try:
                with open(self.path + ".ack", encoding="utf-8") as handle:
                    ack = json.load(handle)
                if int(ack.get("generation", -1)) == int(generation):
                    return int(ack.get("mapped_bytes", 0))
            except Exception:
                pass
            time.sleep(0.1)
        return None

    def clear(self, generation):
        try:
            with open(self.path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if int(payload.get("generation", -1)) == int(generation):
                os.unlink(self.path)
        except Exception:
            pass


def should_sleep(*, now, last_use, hold_until, grace_s, hold_s,
                 running, kv_usage, kv_threshold, sleeping,
                 capacity_waiting=0):
    """Whether a sleepable engine may release its weights now."""
    if sleeping:
        return False
    if running > 0:
        return False
    if now < last_use + grace_s:
        return False
    if now < hold_until or now < last_use + hold_s:
        return False
    # Cached blocks count as free in vLLM's kv_cache_usage_perc, so a pool
    # held by prefix cache reports near zero while idle. Requests waiting on
    # kvcached capacity are the direct signal that the peer's memory is
    # wanted; keep the usage threshold for the cases where admission has not
    # started denying yet.
    return capacity_waiting > 0 or kv_usage >= kv_threshold


class Engine:
    def __init__(self, name, base, sleepable=False):
        self.name = name
        self.base = base.rstrip("/")
        self.sleepable = sleepable
        self._model = None

    def _open(self, path, timeout, method="GET", body=None):
        if body is None:
            data = None
        elif isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        else:
            data = json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data,
                                         method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        return urllib.request.urlopen(request, timeout=timeout)

    def post(self, path, timeout=300):
        start = time.monotonic()
        with self._open(path, timeout, method="POST", body=b"") as response:
            body = response.read().decode()
        return round(time.monotonic() - start, 3), body

    def metrics(self):
        with self._open("/metrics", 10) as response:
            text = response.read().decode()
        values = {}
        for line in text.splitlines():
            if line.startswith("#") or " " not in line:
                continue
            name, raw = line.rsplit(" ", 1)
            if name.startswith("vllm:kv_cache_usage_perc"):
                values["kv_usage"] = float(raw)
            elif name.startswith("vllm:num_requests_running"):
                values["running"] = float(raw)
            elif (name.startswith("vllm:num_requests_waiting_by_reason")
                  and "capacity" in name):
                values["capacity_waiting"] = float(raw)
        return values

    def is_sleeping(self):
        with self._open("/is_sleeping", 10) as response:
            return bool(json.loads(response.read()).get("is_sleeping"))

    def model_name(self):
        if self._model is None:
            with self._open("/v1/models", 10) as response:
                payload = json.loads(response.read().decode())
            self._model = payload["data"][0]["id"]
        return self._model

    def poke(self, timeout=120):
        """Run one trivial request so an idle engine takes a scheduling step.

        vLLM's core loop blocks on its input queue when it has no work, so a
        shrink request left in the handoff file is only read when the next
        step is scheduled. Sending a one-token request is the cheapest way to
        make the engine walk its idle branch and answer the handoff.
        """
        body = {"model": self.model_name(), "max_tokens": 1, "temperature": 0,
                "messages": [{"role": "user", "content": "handoff"}]}
        with self._open("/v1/chat/completions", timeout, method="POST",
                        body=body) as response:
            response.read()


class Controller:
    def __init__(self, engines, pressure_from, grace_s, hold_s, kv_threshold,
                 dry_run=False, shrink=None):
        self.engines = {engine.name: engine for engine in engines}
        self.pressure_from = pressure_from
        self.grace_s = grace_s
        self.hold_s = hold_s
        self.kv_threshold = kv_threshold
        self.dry_run = dry_run
        self.shrink = shrink
        self.lock = threading.Lock()
        self.last_use = {name: time.monotonic() for name in self.engines}
        self.hold_until = {name: 0.0 for name in self.engines}
        self.sleeping = {name: False for name in self.engines}
        # vLLM only exports kv_cache_usage_perc on steps that schedule work, so
        # an idle engine has no sample. Cached prefix blocks still occupy the
        # pool meanwhile, so keep the last observation rather than read zero
        # and wake a peer into memory the pressure engine still holds.
        self.kv_usage = 0.0

    def log(self, event, **fields):
        print(json.dumps(dict(ts=round(time.time(), 3), event=event,
                              **fields), ensure_ascii=False), flush=True)

    def _nudge(self, engine):
        try:
            engine.poke()
        except Exception as error:  # noqa: BLE001
            self.log("nudge-failed", engine=engine.name,
                     error=repr(error)[:160])

    def hint(self, target):
        engine = self.engines.get(target)
        if engine is None or not engine.sleepable:
            self.log("hint-ignored", target=target)
            return False
        with self.lock:
            now = time.monotonic()
            self.last_use[target] = now
            sleeping = self.sleeping[target]
            if not sleeping:
                # The engine may have been put to sleep by another client.
                try:
                    sleeping = engine.is_sleeping()
                except Exception:  # noqa: BLE001
                    sleeping = False
            if sleeping:
                generation = None
                if self.shrink is not None and not self.dry_run:
                    # The peer's weights need room; ask the pressure engine to
                    # release before waking it.
                    generation = int(time.time() * 1000)
                    try:
                        self.shrink.request(generation)
                        pressure = self.engines.get(self.pressure_from)
                        if pressure is not None:
                            # An idle vLLM blocks on its input queue, so the
                            # request file would sit unread until the next
                            # step; nudge it off the hot path.
                            threading.Thread(
                                target=self._nudge, args=(pressure,),
                                name="handoff-nudge", daemon=True).start()
                        mapped = self.shrink.wait(generation)
                    except Exception as error:  # noqa: BLE001
                        mapped = None
                        self.log("shrink-failed", error=repr(error)[:160])
                    self.log("shrink", target=target, generation=generation,
                             mapped_bytes=mapped,
                             target_bytes=self.shrink.target_bytes)
                if self.dry_run:
                    self.log("wake-dry-run", target=target)
                else:
                    try:
                        seconds, _ = engine.post("/wake_up")
                        self.log("wake", target=target, seconds=seconds)
                    except Exception as error:  # noqa: BLE001
                        self.log("wake-failed", target=target,
                                 error=repr(error)[:160])
                        return False
                if generation is not None:
                    self.shrink.clear(generation)
                self.sleeping[target] = False
            self.hold_until[target] = now + self.hold_s
        return True

    def tick(self):
        try:
            metrics = self.engines[self.pressure_from].metrics()
        except Exception as error:  # noqa: BLE001
            self.log("metrics-failed", error=repr(error)[:160])
            return
        if "kv_usage" in metrics:
            self.kv_usage = metrics["kv_usage"]
        kv_usage = self.kv_usage
        capacity_waiting = metrics.get("capacity_waiting", 0.0)
        for name, engine in self.engines.items():
            if not engine.sleepable:
                continue
            try:
                own = engine.metrics()
            except Exception:
                own = {}
            with self.lock:
                now = time.monotonic()
                sleeping = self.sleeping[name]
                last_use = self.last_use[name]
                hold_until = self.hold_until[name]
            if not should_sleep(now=now, last_use=last_use,
                                hold_until=hold_until, grace_s=self.grace_s,
                                hold_s=self.hold_s,
                                running=int(own.get("running", 0)),
                                kv_usage=kv_usage,
                                kv_threshold=self.kv_threshold,
                                sleeping=sleeping,
                                capacity_waiting=capacity_waiting):
                continue
            if self.dry_run:
                self.log("sleep-dry-run", target=name, kv_usage=kv_usage,
                         capacity_waiting=capacity_waiting)
                continue
            try:
                seconds, _ = engine.post("/sleep?level=1")
                self.log("sleep", target=name, seconds=seconds,
                         kv_usage=kv_usage,
                         capacity_waiting=capacity_waiting)
                with self.lock:
                    self.sleeping[name] = True
            except Exception as error:  # noqa: BLE001
                self.log("sleep-failed", target=name,
                         error=repr(error)[:160])


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _reply(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                with controller.lock:
                    self._reply(200, dict(
                        sleepable={name: controller.sleeping[name]
                                   for name, engine in
                                   controller.engines.items()
                                   if engine.sleepable},
                        last_use=controller.last_use,
                        hold_until=controller.hold_until))
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/hint":
                self._reply(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                payload = {}
            target = payload.get("target")
            if not isinstance(target, str):
                self._reply(400, {"error": "target required"})
                return
            ok = controller.hint(target)
            self._reply(200 if ok else 400, {"target": target, "ok": ok})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", action="append", required=True,
                        metavar="NAME=URL")
    parser.add_argument("--sleepable", action="append", default=[])
    parser.add_argument("--pressure-from", required=False)
    parser.add_argument("--listen", default="127.0.0.1:8070")
    parser.add_argument("--grace-s", type=float, default=30.0)
    parser.add_argument("--hold-s", type=float, default=60.0)
    parser.add_argument("--kv-threshold", type=float, default=0.6)
    parser.add_argument("--tick-s", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--handoff-dir", default="/dev/shm")
    parser.add_argument("--device-key", default=None,
                        help="physical device id from KVCACHED_GENERIC_LAYOUT")
    parser.add_argument("--shrink-role", default=None,
                        help="engine role asked to release before a wake")
    parser.add_argument("--shrink-target-bytes", type=int,
                        default=12 * 1024**3)
    parser.add_argument("--shrink-timeout-s", type=float, default=5.0)
    args = parser.parse_args()

    engines = []
    by_name = {}
    for item in args.engine:
        name, _, base = item.partition("=")
        if not name or not base:
            raise SystemExit("engine must be NAME=URL")
        engine = Engine(name, base, sleepable=name in args.sleepable)
        engines.append(engine)
        by_name[name] = engine
    if not by_name:
        raise SystemExit("at least one engine is required")
    pressure_from = args.pressure_from or engines[0].name
    if pressure_from not in by_name:
        raise SystemExit("pressure-from names an unknown engine")

    shrink = None
    if args.shrink_role and args.device_key:
        shrink = ShrinkChannel(args.handoff_dir, args.device_key,
                               args.shrink_role, args.shrink_target_bytes,
                               args.shrink_timeout_s)
    elif args.shrink_role and not args.device_key:
        raise SystemExit("shrink-role requires --device-key")
    controller = Controller(engines, pressure_from, args.grace_s, args.hold_s,
                            args.kv_threshold, dry_run=args.dry_run,
                            shrink=shrink)
    host, _, port = args.listen.partition(":")
    server = ThreadingHTTPServer((host or "127.0.0.1", int(port)),
                                 make_handler(controller))

    def loop():
        while True:
            controller.tick()
            time.sleep(max(0.2, args.tick_s))

    threading.Thread(target=loop, name="controller", daemon=True).start()
    print(json.dumps(dict(event="listen", address=args.listen,
                          sleepable=args.sleepable,
                          pressure_from=pressure_from)), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
