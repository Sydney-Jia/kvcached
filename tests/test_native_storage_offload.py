# SPDX-License-Identifier: Apache-2.0
"""KV page swap-out: copy mapped pages to host, release, restore."""

import importlib.util
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is required for the page copy test")
class OffloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location(
            "native_storage_under_test",
            ROOT / "kvcached/integration/vllm/native_storage.py")
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)
        cls.torch = __import__("torch")

    def make_arena(self, mapped):
        class Storage:
            page_bytes = 4

        class Residency:
            def __init__(self):
                self.storages = {"k": Storage()}
                self.mapped = {key: set(pages)
                               for key, pages in mapped.items()}
                self.calls = []

            def reclaim(self, required, eligible=None):
                self.calls.append((
                    "reclaim",
                    {k: set(v) for k, v in required.items()},
                    None if eligible is None
                    else {k: set(v) for k, v in eligible.items()}))
                if eligible is None:
                    self.mapped = {key: set(v)
                                   for key, v in required.items()}
                else:
                    for key in self.mapped:
                        self.mapped[key] -= set(eligible.get(key, set()))
                return 8

            def ensure(self, desired):
                self.calls.append(
                    ("ensure", {k: set(v) for k, v in desired.items()}))
                self.mapped = {key: set(v) for key, v in desired.items()}
                return 8

        arena = object.__new__(self.module.NativeStorageArena)
        arena._lock = threading.RLock()
        arena.raw = {"k": self.torch.arange(16, dtype=self.torch.uint8)}
        arena.residency = Residency()
        return arena

    def test_offload_copies_every_mapped_page_and_releases_it(self):
        arena = self.make_arena({"k": {0, 8}})
        saved = arena.offload_pages()
        records, host = saved["k"]
        self.assertEqual([offset for offset, _host_offset, _chunk in records],
                         [0, 8])
        self.assertEqual([chunk for _offset, _host_offset, chunk in records],
                         [4, 4])
        self.assertEqual(int(host.numel()), 8)
        self.assertEqual(arena.residency.mapped["k"], set())
        self.assertEqual(arena.residency.calls[0][0], "reclaim")

        # Remapping zeroes the pages; the restore must bring the bytes back.
        arena.raw["k"].zero_()
        self.assertEqual(arena.restore_pages(saved), 8)
        self.assertTrue(self.torch.equal(
            arena.raw["k"][0:4],
            self.torch.arange(0, 4, dtype=self.torch.uint8)))
        self.assertTrue(self.torch.equal(
            arena.raw["k"][8:12],
            self.torch.arange(8, 12, dtype=self.torch.uint8)))
        self.assertEqual(arena.residency.calls[-1][0], "ensure")

    def test_subset_offload_keeps_the_rest_resident(self):
        arena = self.make_arena({"k": {0, 8}})
        saved = arena.offload_pages(pages={"k": {0}})
        self.assertEqual([offset for offset, _host_offset, _chunk
                          in saved["k"][0]], [0])
        self.assertEqual(arena.residency.mapped["k"], {8})
        _name, required, eligible = arena.residency.calls[0]
        self.assertEqual(required["k"], {8})
        self.assertEqual(eligible["k"], {0})

    def test_budget_refuses_the_swap_instead_of_truncating(self):
        arena = self.make_arena({"k": {0, 8}})
        self.assertIsNone(arena.offload_pages(budget_bytes=4))
        self.assertEqual(arena.residency.mapped["k"], {0, 8})
        self.assertEqual(arena.residency.calls, [])

    def test_tail_page_copies_only_the_backed_bytes(self):
        arena = self.make_arena({"k": {0, 4, 8}})
        tail = self.torch.arange(10, dtype=self.torch.uint8)
        arena.raw["k"] = tail
        saved = arena.offload_pages()
        records, host = saved["k"]
        self.assertEqual([chunk for _offset, _host_offset, chunk in records],
                         [4, 4, 2])
        self.assertEqual(int(host.numel()), 10)
        arena.raw["k"].zero_()
        self.assertEqual(arena.restore_pages(saved), 10)
        self.assertTrue(self.torch.equal(
            arena.raw["k"][8:10],
            self.torch.tensor([8, 9], dtype=self.torch.uint8)))

    def make_two_storage_arena(self, mapped, lengths):
        torch = self.torch

        class Storage:
            page_bytes = 4

        class Residency:
            def __init__(self):
                self.storages = {"a": Storage(), "b": Storage()}
                self.mapped = {key: set(pages)
                               for key, pages in mapped.items()}
                self.calls = []

            def reclaim(self, required, eligible=None):
                self.calls.append((
                    "reclaim",
                    {k: set(v) for k, v in required.items()},
                    None if eligible is None
                    else {k: set(v) for k, v in eligible.items()}))
                for key in self.mapped:
                    self.mapped[key] -= set(eligible.get(key, set()))
                return 8

            def ensure(self, desired):
                self.calls.append(
                    ("ensure", {k: set(v) for k, v in desired.items()}))
                return 8

        arena = object.__new__(self.module.NativeStorageArena)
        arena._lock = threading.RLock()
        arena.raw = {key: torch.arange(length, dtype=torch.uint8)
                     for key, length in lengths.items()}
        arena.residency = Residency()
        return arena

    def test_partial_snapshot_restores_only_the_offloaded_storage(self):
        arena = self.make_two_storage_arena(
            {"a": {0, 4}, "b": set()}, {"a": 8, "b": 8})
        saved = arena.offload_pages()
        self.assertEqual(set(saved), {"a"})
        arena.raw["a"].zero_()
        self.assertEqual(arena.restore_pages(saved), 8)
        name, desired = arena.residency.calls[-1]
        self.assertEqual(name, "ensure")
        # Absent storages are sent empty, not omitted: the contract validates
        # the whole key set.
        self.assertEqual(desired, {"a": {0, 4}, "b": set()})
        self.assertTrue(self.torch.equal(
            arena.raw["a"][0:4],
            self.torch.arange(0, 4, dtype=self.torch.uint8)))

    def test_empty_offload_is_a_noop(self):
        arena = self.make_arena({"k": set()})
        self.assertEqual(arena.offload_pages(), {})
        self.assertEqual(arena.restore_pages({}), 0)
        self.assertEqual(arena.residency.calls, [])


if __name__ == "__main__":
    unittest.main()
