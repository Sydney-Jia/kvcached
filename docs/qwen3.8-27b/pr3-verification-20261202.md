# PR #3 verification on Ascend 950DT (2026-12-02)

Scope: shared-page retirement, partial-snapshot restore and tail-page chunks
(commit `f10224b` on `feature/a5-dual-sleep-20261201`).

## Unit tests

```
PYTHONPATH=. /opt/a5-python/bin/python -m pytest -q \
  tests/test_residency_contract.py tests/test_native_gate.py \
  tests/test_native_storage_offload.py
35 passed
```

## Hardware acceptance: `tests/ascend/pr3_pages_accept.py`

Run one case per process (the VMM session is process-global):

```
ASCEND_RT_VISIBLE_DEVICES=<n> /opt/a5-python/bin/python \
  tests/ascend/pr3_pages_accept.py {shared|partial|tail}
```

| case | setup | result |
|---|---|---|
| shared | 4 pages, eight 1 MiB blocks; live blocks 5-7, evicted 0-4; block 5 shares page 2 with evicted block 4 | kept pages `{4 MiB, 6 MiB}`, live readback still 93, 4 MiB actually freed |
| partial | two 4-page storages; only storage `0` offloaded | saved keys `["0"]`, restored 8,388,608 B, 77 and 88 both intact |
| tail | tensor of 9,437,200 B (4 pages + 1 MiB + 16) | chunks sum 9,437,200 B, restore byte-identical |

All three PASS; the shared case is the regression the page-level subtraction
used to fail (block 5's page would have been unmapped).

`offload_blocks()` also fails closed: if the live-page protection set cannot
be computed, it copies nothing this round (`KVCACHED_KV_OFFLOAD_SKIP
reason=protection-unknown`) instead of treating the pages as unprotected.

## Dual-engine deterministic run

Setup, with both engines and the controller pinned to one card (host chip 0):

- LLM `:8031`: Qwen3.8-27B-w8a8-mxfp8, `max-model-len 49152`, 8 seqs,
  34 GiB KV, native gate + dynamic admission.
- VLM `:8030`: same weights, `max-model-len 18432`, sleep mode, eager,
  2 GiB KV, stream wake.
- Controller `:8070`: hold 10 s, kv-threshold 0.10, shrink 12 GiB,
  wake-need 50 GB.

Driver: greedy baselines (LLM x3, VLM x2) -> 12 concurrent 400-token LLM
requests -> wait for the VLM to sleep -> same LLM request -> `POST /hint`
wake -> same VLM image request.

| field | value |
|---|---|
| llm_stable / vlm_stable | true / true |
| vlm slept after | 12.0 s (`sleep` took 1.17 s) |
| llm same after reclaim | true |
| shrink ACK | mapped 1.79 GiB, free 57.1 GiB |
| wake | 0.575 s |
| vlm same after sleep | true |
| verdict | **PASS** |

HBM on the shared chip (host `npu-smi`): both engines fed **78,185 MB**;
VLM asleep **43,805 MB** (34,380 MB = 33.6 GiB returned to the peer);
after wake **79,589 MB**.

## Operational notes

- Start both engines and the controller with the same `KVCACHED_CARD`.
  A manual LLM restart without it fell back to the default card 4, so the
  controller's `--device-key` (chip 0) hashed to a different
  `/dev/shm/kvcached-native-shrink-*.json` than the engine read; every shrink
  was silently ignored and every hint ended in `wake-timeout`.
- `logprobs` is unusable on this image: the Triton Ascend launcher stub fails
  to compile (`collect2: fatal error`), which kills the engine. Greedy text
  equality is the deterministic observable used here.
- One `KVCACHED_STREAM_COPY_FALLBACK` was observed waking the VLM while the
  LLM lived on another card; it did not reproduce in the co-located run.
