# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Hardware acceptance for the PR #3 page-level fixes.

Three cases, each isolated in its own process because init_kvcached() is a
process-global VMM session:

  shared   One page is shared by a live block and an evicted block.  After
           reclaim the live block must still read back its 93 pattern.
  partial  Two storages, only the first is offloaded.  Restore must accept the
           partial snapshot and bring the 77 pattern back byte-identically.
  tail     A storage whose length is not a page multiple.  Offload/restore
           must copy only the bytes the tensor backs and round-trip exactly.

Run on an idle device:  ASCEND_RT_VISIBLE_DEVICES=<n> python pr3_pages_accept.py <case>
"""

import json
import sys

PAGE = 2 * 1024 * 1024


def emit(case, **fields):
    print('PR3_ACCEPT ' + json.dumps(dict(case=case, **fields), default=str),
          flush=True)


def arena():
    import torch
    import torch_npu  # noqa: F401
    from kvcached import vmm_ops
    from kvcached.integration.vllm.native_storage import NativeStorageArena

    torch.npu.set_device(0)
    return NativeStorageArena('npu:0', vmm_ops,
                              lambda: torch.npu.synchronize(),
                              page_bytes=PAGE, lazy=True)


def free_bytes(torch):
    torch.npu.synchronize()
    return int(torch.npu.mem_get_info()[0])


def case_shared():
    import torch
    from kvcached.residency import BlockSpan, Layout, ResidencyOwners, Storage

    space = arena()
    raw = space.allocate(4 * PAGE)
    space.ensure(space.residency.full())
    raw.fill_(93)
    torch.npu.synchronize()

    # Eight 1 MiB blocks, two per page.  Block 5 (live) shares page 2 with
    # block 4 (evicted); block 6 and 7 are live on page 3.
    page = PAGE
    layout = Layout([Storage('0', 4 * page, page)],
                    [BlockSpan('0', 0, 0, page // 2, page // 2, 8)])
    owners = ResidencyOwners(layout)
    cold = {(0, index) for index in range(5)}
    live = {(0, 5), (0, 6), (0, 7)}
    owners.replace({'requests': live, 'prefix-cache': cold})
    required = owners.required_pages_excluding(cold)

    before = free_bytes(torch)
    space.residency.reclaim(required)
    torch.npu.synchronize()
    after = free_bytes(torch)

    mapped = sorted(space.residency.mapped['0'])
    try:
        window = raw[5 * page // 2: 4 * page]
        live_ok = bool((window == 93).all().item())
        live_error = None
    except Exception as error:  # noqa: BLE001
        live_ok = False
        live_error = repr(error)
    emit('shared', required_pages=required['0'], mapped_pages=mapped,
         live_ok=live_ok, live_error=live_error,
         freed_mib=round((after - before) / 2**20, 1))
    return live_ok and mapped == [2 * page, 3 * page]


def case_partial():
    import torch

    space = arena()
    first = space.allocate(4 * PAGE)
    second = space.allocate(4 * PAGE)
    space.ensure(space.residency.full())
    first.fill_(77)
    second.fill_(88)
    torch.npu.synchronize()

    chosen = {'0': set(space.residency.mapped['0'])}
    saved = space.offload_pages(pages=chosen)
    keys = sorted(saved or {})
    peer_ok = bool((second == 88).all().item())
    restored = space.restore_pages(saved) if saved else 0
    torch.npu.synchronize()
    first_ok = bool((first == 77).all().item())
    second_still = bool((second == 88).all().item())
    emit('partial', saved_keys=keys, restored_bytes=restored,
         first_ok=first_ok, peer_ok=peer_ok, peer_after_restore=second_still)
    return keys == ['0'] and restored == 4 * PAGE and first_ok and peer_ok and second_still


def case_tail():
    import torch

    size = 4 * PAGE + (1 << 20) + 16
    space = arena()
    raw = space.allocate(size)
    space.ensure(space.residency.full())
    raw.fill_(0x5A)
    torch.npu.synchronize()
    backup = raw.clone().cpu()

    saved = space.offload_pages()
    chunk_bytes = (sum(chunk for records, _host in saved.values()
                       for _offset, _host_offset, chunk in records)
                   if saved else 0)
    restored = space.restore_pages(saved) if saved else 0
    torch.npu.synchronize()
    same = bool((raw.cpu() == backup).all().item())
    emit('tail', size=size, chunk_bytes=chunk_bytes, restored_bytes=restored,
         identical=same)
    return chunk_bytes == size and restored == size and same


def case_quota_reject():
    """4 MiB backup under 2 MiB quota: fail closed on hit, then restore 77."""
    import torch
    from kvcached.integration.vllm import native_gate
    from kvcached.residency import BlockSpan, Layout, ResidencyOwners, Storage

    space = arena()
    raw = space.allocate(2 * PAGE)
    space.ensure(space.residency.full())
    raw.fill_(77)
    torch.npu.synchronize()

    layout = Layout([Storage('0', 2 * PAGE, PAGE)],
                    [BlockSpan('0', 0, 0, 2 * PAGE, 2 * PAGE, 1)])
    owners = ResidencyOwners(layout)
    owners.replace({'requests': (), 'prefix': ((0, 0),)})
    native_gate.install(space, owners)
    try:
        moved = native_gate.offload_blocks({0: 'h0'})
        assert moved == 2 * PAGE, f'expected 4 MiB offload, got {moved}'

        quota_bytes = PAGE
        orig_ensure = space.residency.ensure

        def capped_ensure(desired):
            extra = sum(
                len(set(offsets) - set(space.residency.mapped.get(k, ())))
                * space.residency.storages[k].page_bytes
                for k, offsets in desired.items()
            )
            mapped_now = space.residency.status()['mapped_bytes']
            if mapped_now + extra > quota_bytes:
                raise RuntimeError(
                    f'capacity_exhausted: quota={quota_bytes} need={mapped_now + extra}')
            return orig_ensure(desired)

        space.residency.ensure = capped_ensure
        rejected = native_gate.restore_offloaded_result({0: 'h0'})
        rejected_ok = (
            rejected['restored_bytes'] == 0
            and 0 in rejected['failed_blocks']
            and 0 in native_gate.offloaded_block_ids()
            and space.residency.status()['mapped_bytes'] == 0
        )

        # Recompute/mapping within the 2 MiB quota still fits on a single page.
        page0_ok = bool(native_gate.ensure_blocks([]))
        orig_ensure({'0': {0}})
        torch.npu.synchronize()
        space.residency.reclaim({'0': set()})

        # Once the quota relaxes to 4 MiB, the preserved host copy restores 77.
        space.residency.ensure = orig_ensure
        restored = native_gate.restore_offloaded_result({0: 'h0'})
        torch.npu.synchronize()
        data_ok = bool((raw == 77).all().item())
        emit('quota_reject', rejected=rejected, restored=restored,
             rejected_ok=rejected_ok, page0_ok=page0_ok, data_ok=data_ok)
        return (rejected_ok and page0_ok and restored['restored_bytes'] == 2 * PAGE
                and not restored['failed_blocks'] and data_ok)
    finally:
        native_gate.drop_offloaded([0])
        native_gate.clear()


CASES = {
    'shared': case_shared,
    'partial': case_partial,
    'tail': case_tail,
    'quota_reject': case_quota_reject,
}


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else 'shared'
    ok = CASES[case]()
    emit(case, verdict='PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
