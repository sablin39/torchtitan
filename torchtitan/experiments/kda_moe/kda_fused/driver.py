# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Direct TVM-FFI host driver for model-local zero-SFU GQA Blackwell KDA kernels.

Replaces attn_gym's KDA Python driver and eliminates expanded (v_h, g_h, b_h),
redundant backward split-K work-table scans, and Triton group_sum calls:
  - Forward takes unexpanded BF16 (k_hat, v, raw_beta) and unexpanded FP32
    g_eff_c [T, G, K], runs GQA split-scan over G KV heads when split=True,
    and returns (o, work_items, work_count) so backward reuses the work table.
  - Backward reuses (work_items, work_count) directly (zero split_plan/scan/walk
    in backward!), reads raw grad_out (RaggedTma clips tail rows), fuses drb_h, and
    supports skip_dgate_rev_cumsum=True for causal_chunk_budget.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import torch

from attn_gym._backends.cute.utils import get_device_properties, requires_int64_abi
from attn_gym.linear._delta_rule.warpdrive import work_tables
from attn_gym.linear._delta_rule.warpdrive.bundles.tvm_ffi import (
    make_compact_signature_tensor,
    make_dynamic_signature_tensor,
)
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import split_scratch
from attn_gym.linear._delta_rule.warpdrive.kda_common import B_T, WORK_ITEM_FIELDS
from attn_gym.linear._delta_rule.warpdrive.ragged import new_tma_slots, tma_slot_rows
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache
from cutlass import cute

from . import (
    bprop as fused_bprop,
    prefill as fused_prefill,
    recompute as fused_recompute,
    work_tables_gqa as wt_gqa,
)

_DV_SPLIT_TILES = 2


def _source_tag() -> str:
    """Short hash of model-local kernel sources so edits auto-invalidate TVM-FFI disk cache."""
    h = hashlib.sha256()
    pkg_dir = Path(__file__).parent
    for fname in (
        "gate_math.py",
        "prefill.py",
        "recompute.py",
        "bprop.py",
        "work_tables_gqa.py",
    ):
        h.update((pkg_dir / fname).read_bytes())
    return h.hexdigest()[:8]


_SRC_TAG = _source_tag()


@cute.jit
def _fused_forward_host(
    split: cutlass.Constexpr,
    prefill_op: cutlass.Constexpr,
    tiles_per_head: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    log2_thresh: cutlass.Float32,
    n_scan_ctas: cutlass.Int32,
    n_scan_blocks: cutlass.Int32,
    n_walk_ctas: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g_eff_c: cute.Tensor,
    raw_beta: cute.Tensor,
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    item_scratch: cute.Tensor | None,
    chunk_scratch: cute.Tensor | None,
    scheduler: cute.Tensor,
    tma_slots: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    if cutlass.const_expr(split is not None):
        wt_gqa.launch_split_table_gqa(
            split,
            n_heads_out,
            n_tiles,
            ideal_chunks,
            batch_size,
            log2_thresh,
            n_scan_ctas,
            n_scan_blocks,
            n_walk_ctas,
            g_eff_c,
            cu_seqlens,
            chunk_scratch,
            item_scratch,
            work_count,
            stream,
        )
    # Sort work_items when tiles_per_head == 1 so backward can reuse work_items
    # directly without re-running split_plan/scan/walk or work_table_kernel.
    work_tables.launch_work_table(
        B_T,
        cutlass.Int32(o.shape[1]) * cutlass.Int32(tiles_per_head),
        cutlass.Int32(o.shape[0]),
        cu_seqlens,
        item_scratch,
        work_count,
        work_items,
        scheduler,
        stream,
        num_ctas=0 if cutlass.const_expr(tiles_per_head == 1) else num_sms,
    )
    prefill_op.launch(
        q,
        k,
        v,
        g_eff_c,
        raw_beta,
        None,
        o,
        None,
        None,
        None,
        work_items,
        work_count,
        scheduler,
        tma_slots,
        scale,
        stream,
    )


@jit_cache
def _compile_fused_forward(
    split_static,
    tiles_per_head: int,
    num_sms: int,
    d_k: int,
    d_v: int,
    use_int64_offsets: bool,
    src_tag: str,
):
    sym_int = cute.sym_int

    def strided(dtype, rank, align):
        return make_dynamic_signature_tensor(
            dtype, rank, assumed_align=align, use_int64_offsets=use_int64_offsets
        )

    def table():
        return make_compact_signature_tensor(
            cutlass.Int32, (sym_int(), WORK_ITEM_FIELDS), assumed_align=16
        )

    prefill_op = fused_prefill.KdaPrefill(
        io="bf16",
        gate="fp32",
        d_k=d_k,
        d_v=d_v // tiles_per_head,
        tiles_per_head=tiles_per_head,
        use_initial_state=False,
        store_final_state=False,
        paged_state=0,
        num_ctas=num_sms,
        fastmath=True,
    )
    sp = (
        f"sp_{split_static.scan_rows}_{split_static.overhead_chunks}_{split_static.warmup_cap}"
        if split_static is not None
        else "uncut"
    )
    name = (
        f"kda_moe_gqa_fwd_{src_tag}_{sp}_t{tiles_per_head}_sm{num_sms}"
        f"_k{d_k}_v{d_v}_i64_{int(use_int64_offsets)}"
    )
    return compile_tvm_ffi(
        _fused_forward_host,
        split_static,
        prefill_op,
        tiles_per_head,
        num_sms,
        cutlass.Int32(0),  # n_heads_out
        cutlass.Int32(0),  # n_tiles
        cutlass.Int32(0),  # ideal_chunks
        cutlass.Int32(0),  # batch_size
        cutlass.Float32(0.0),  # log2_thresh
        cutlass.Int32(0),  # n_scan_ctas
        cutlass.Int32(0),  # n_scan_blocks
        cutlass.Int32(0),  # n_walk_ctas
        cutlass.Float32(0.0),  # scale
        strided(cutlass.BFloat16, 3, 16),  # q
        strided(cutlass.BFloat16, 3, 16),  # k
        strided(cutlass.BFloat16, 3, 16),  # v
        strided(cutlass.Float32, 3, 16),  # g_eff_c (unexpanded [T, G, K])
        strided(cutlass.BFloat16, 2, 2),  # raw_beta (unexpanded [T, G])
        strided(cutlass.BFloat16, 3, 16),  # o
        strided(cutlass.Int32, 1, 4),  # cu_seqlens
        table(),  # work_items
        strided(cutlass.Int32, 1, 4),  # work_count
        table() if split_static is not None else None,  # item_scratch
        strided(cutlass.Float32, 2, 4)
        if split_static is not None
        else None,  # chunk_scratch
        strided(cutlass.Int32, 1, 4),  # scheduler
        make_compact_signature_tensor(
            cutlass.Int64, (sym_int(), 16), assumed_align=128
        ),
        name=name,
        opt_level=2,
    )


@cute.jit
def _fused_backward_host(
    reuse_work: cutlass.Constexpr[bool],
    split: cutlass.Constexpr,
    recompute_op: cutlass.Constexpr,
    bprop_op: cutlass.Constexpr,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    log2_thresh: cutlass.Float32,
    n_scan_ctas: cutlass.Int32,
    n_scan_blocks: cutlass.Int32,
    n_walk_ctas: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    g_eff_c: cute.Tensor,
    raw_beta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    checkpoints: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dg_h: cute.Tensor,
    drb_h: cute.Tensor,
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    item_scratch: cute.Tensor | None,
    chunk_scratch: cute.Tensor | None,
    scheduler_all: cute.Tensor,
    scheduler_recompute: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    tma_slots: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    if cutlass.const_expr(reuse_work):
        wt_gqa.zero_scheduler_kernel(scheduler_all).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True
        )
    else:
        heads_out = cutlass.Int32(do.shape[1])
        if cutlass.const_expr(split is not None):
            wt_gqa.launch_split_table_gqa(
                split,
                n_heads_out,
                n_tiles,
                ideal_chunks,
                batch_size,
                log2_thresh,
                n_scan_ctas,
                n_scan_blocks,
                n_walk_ctas,
                g_eff_c,
                cu_seqlens,
                chunk_scratch,
                item_scratch,
                work_count,
                stream,
            )
        work_tables.launch_work_table(
            B_T,
            heads_out,
            cutlass.Int32(do.shape[0]),
            cu_seqlens,
            item_scratch,
            work_count,
            work_items,
            scheduler_all,
            stream,
            tail_rows=None,
        )
    recompute_op.launch(
        k,
        v,
        g_eff_c,
        raw_beta,
        None,
        checkpoints,
        work_items,
        work_count,
        scheduler_recompute,
        tma_slots,
        stream,
    )
    bprop_op.launch(
        q,
        k,
        v,
        do,
        g_eff_c,
        raw_beta,
        checkpoints,
        dq,
        dk,
        dv,
        dg_h,
        drb_h,
        None,
        None,
        work_items,
        work_count,
        scheduler_bwd,
        tma_slots,
        scale,
        stream,
    )


@jit_cache
def _compile_fused_backward(
    reuse_work: bool,
    split_static,
    skip_dgate_rev_cumsum: bool,
    num_sms: int,
    d_k: int,
    d_v: int,
    use_int64_offsets: bool,
    src_tag: str,
):
    sym_int = cute.sym_int

    def strided(dtype, rank, align):
        return make_dynamic_signature_tensor(
            dtype, rank, assumed_align=align, use_int64_offsets=use_int64_offsets
        )

    def table():
        return make_compact_signature_tensor(
            cutlass.Int32, (sym_int(), WORK_ITEM_FIELDS), assumed_align=16
        )

    recompute_op = fused_recompute.KdaRecompute(
        io="bf16",
        gate="fp32",
        d_k=d_k,
        d_v=d_v,
        use_initial_state=False,
        num_ctas=num_sms,
        fastmath=True,
    )
    bprop_op = fused_bprop.KdaBprop(
        io="bf16",
        gate="fp32",
        d_k=d_k,
        d_v=d_v,
        use_initial_state=False,
        use_dstate_in=False,
        use_dstate0=False,
        num_ctas=num_sms,
        fastmath=True,
        skip_dgate_rev_cumsum=skip_dgate_rev_cumsum,
    )
    rc = "norevcs" if skip_dgate_rev_cumsum else "revcs"
    mode = (
        "reuse"
        if reuse_work
        else (
            f"sp_{split_static.scan_rows}_{split_static.overhead_chunks}_{split_static.warmup_cap}"
            if split_static is not None
            else "uncut"
        )
    )
    name = f"kda_moe_gqa_bwd_{src_tag}_{mode}_{rc}_sm{num_sms}_k{d_k}_v{d_v}_i64_{int(use_int64_offsets)}"
    return compile_tvm_ffi(
        _fused_backward_host,
        reuse_work,
        None if reuse_work else split_static,
        recompute_op,
        bprop_op,
        cutlass.Int32(0),  # n_heads_out
        cutlass.Int32(0),  # n_tiles
        cutlass.Int32(0),  # ideal_chunks
        cutlass.Int32(0),  # batch_size
        cutlass.Float32(0.0),  # log2_thresh
        cutlass.Int32(0),  # n_scan_ctas
        cutlass.Int32(0),  # n_scan_blocks
        cutlass.Int32(0),  # n_walk_ctas
        cutlass.Float32(0.0),  # scale
        strided(cutlass.BFloat16, 3, 16),  # q
        strided(cutlass.BFloat16, 3, 16),  # k
        strided(cutlass.BFloat16, 3, 16),  # v
        strided(cutlass.BFloat16, 3, 16),  # do
        strided(cutlass.Float32, 3, 16),  # g_eff_c (unexpanded [T, G, K])
        strided(cutlass.BFloat16, 2, 2),  # raw_beta (unexpanded [T, G])
        strided(cutlass.Int32, 1, 4),  # cu_seqlens
        strided(cutlass.BFloat16, 4, 16),  # checkpoints
        strided(cutlass.BFloat16, 3, 16),  # dq
        strided(cutlass.BFloat16, 3, 16),  # dk
        strided(cutlass.BFloat16, 3, 16),  # dv
        strided(cutlass.Float32, 3, 16),  # dg_h (fp32 [T, H_q, K])
        strided(cutlass.BFloat16, 2, 2),  # drb_h (bf16 [T, H_q])
        table(),  # work_items
        strided(cutlass.Int32, 1, 4),  # work_count
        table()
        if (not reuse_work and split_static is not None)
        else None,  # item_scratch
        strided(cutlass.Float32, 2, 4)
        if (not reuse_work and split_static is not None)
        else None,  # chunk_scratch
        strided(cutlass.Int32, 1, 4),  # scheduler_all
        strided(cutlass.Int32, 1, 4),  # scheduler_recompute
        strided(cutlass.Int32, 1, 4),  # scheduler_bwd
        make_compact_signature_tensor(
            cutlass.Int64, (sym_int(), 16), assumed_align=128
        ),
        name=name,
        opt_level=2,
    )


def _aligned16(t: torch.Tensor) -> torch.Tensor:
    return t if t.data_ptr() % 16 == 0 else t.clone()


def fused_kda_forward(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    g_eff_c: torch.Tensor,
    raw_beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    split: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch zero-SFU GQA Blackwell tcgen05+TMEM KDA forward.

    Returns (out, work_items, work_count). When tiles_per_head == 1 (always true
    for split=True and all 16K S/M/L configs), work_items and work_count can be
    passed straight into fused_kda_backward to skip split_plan/scan/walk in bwd.
    """
    q_hat = _aligned16(q_hat.detach())
    k_hat = _aligned16(k_hat.detach())
    v = _aligned16(v.detach())
    g_eff_c = _aligned16(g_eff_c.detach())
    raw_beta = raw_beta.detach()
    cu_seqlens = cu_seqlens.detach()

    tokens, heads_q, d_k = q_hat.shape
    d_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q_hat.device
    num_sm = get_device_properties(device).multi_processor_count

    if split:
        tiles_per_head = 1
    else:
        tiles_per_head = (
            _DV_SPLIT_TILES
            if d_v == 128 and num_sm // max(num_seqs * heads_q, 1) >= _DV_SPLIT_TILES
            else 1
        )

    o = torch.empty((tokens, heads_q, d_v), dtype=v.dtype, device=device)
    n_tiles = max(num_seqs * heads_q * tiles_per_head, 1)
    ideal, rows, item_scratch, chunk_scratch = split_scratch(
        split, tokens, num_seqs, heads_q, num_sm, n_tiles, B_T, device
    )
    facts = (
        wt_gqa.split_table_facts_gqa(
            g_eff_c,
            heads_q,
            cu_seqlens,
            n_tiles=n_tiles,
            ideal_chunks=ideal,
            num_sms=num_sm,
            b_t=B_T,
        )
        if split
        else None
    )

    work_items = torch.empty((rows, WORK_ITEM_FIELDS), dtype=torch.int32, device=device)
    work_count = torch.empty((1,), dtype=torch.int32, device=device)
    scheduler = torch.empty((2,), dtype=torch.int32, device=device)
    slots = new_tma_slots(tma_slot_rows(5, B_T, heads_q * tiles_per_head), device)

    tensors = (q_hat, k_hat, v, g_eff_c, o, work_items, item_scratch, chunk_scratch)
    use_i64 = requires_int64_abi(*(t for t in tensors if t is not None))
    compiled = _compile_fused_forward(
        None if facts is None else facts.static,
        tiles_per_head,
        num_sm,
        d_k,
        d_v,
        use_i64,
        _SRC_TAG,
    )
    compiled(
        *(facts.scalars() if facts is not None else (0, 0, 0, 0, 0.0, 0, 0, 0)),
        float(scale),
        q_hat,
        k_hat,
        v,
        g_eff_c,
        raw_beta,
        o,
        cu_seqlens,
        work_items,
        work_count,
        item_scratch if split else None,
        chunk_scratch if split else None,
        scheduler,
        slots,
    )
    if tiles_per_head == 1:
        return o, work_items, work_count
    return o, None, None


def fused_kda_backward(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
    g_eff_c: torch.Tensor,
    raw_beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    skip_dgate_rev_cumsum: bool,
    split: bool = True,
    saved_work_items: torch.Tensor | None = None,
    saved_work_count: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,]:
    """Launch zero-SFU GQA Blackwell tcgen05+TMEM KDA recompute + bprop.

    When saved_work_items and saved_work_count are provided from forward, skips
    split_plan/scan/walk and work_table_kernel completely in backward.
    """
    q_hat = _aligned16(q_hat.detach())
    k_hat = _aligned16(k_hat.detach())
    v = _aligned16(v.detach())
    grad_out = _aligned16(grad_out.detach())
    g_eff_c = _aligned16(g_eff_c.detach())
    raw_beta = raw_beta.detach()
    cu_seqlens = cu_seqlens.detach()

    tokens, heads_q, d_k = q_hat.shape
    d_v = v.shape[-1]
    num_seqs = cu_seqlens.shape[0] - 1
    device = q_hat.device
    num_sm = get_device_properties(device).multi_processor_count

    dq_hat = torch.empty((tokens, heads_q, d_k), dtype=q_hat.dtype, device=device)
    dk_hat_h = torch.empty((tokens, heads_q, d_k), dtype=k_hat.dtype, device=device)
    dv_h = torch.empty((tokens, heads_q, d_v), dtype=v.dtype, device=device)
    dg_h = torch.empty((tokens, heads_q, d_k), dtype=torch.float32, device=device)
    drb_h = torch.empty((tokens, heads_q), dtype=raw_beta.dtype, device=device)

    ckpt_rows = max(tokens // B_T + num_seqs, 1)
    checkpoints = torch.empty(
        (ckpt_rows, heads_q, d_v, d_k), dtype=q_hat.dtype, device=device
    )
    schedulers = torch.empty((4,), dtype=torch.int32, device=device)
    slots = new_tma_slots(tma_slot_rows(9, B_T, heads_q), device)

    reuse_work = saved_work_items is not None and saved_work_count is not None
    if reuse_work:
        work_items = saved_work_items
        work_count = saved_work_count
        item_scratch = None
        chunk_scratch = None
        facts = None
    else:
        n_tiles = max(num_seqs * heads_q, 1)
        ideal, rows, item_scratch, chunk_scratch = split_scratch(
            split, tokens, num_seqs, heads_q, num_sm, n_tiles, B_T, device
        )
        facts = (
            wt_gqa.split_table_facts_gqa(
                g_eff_c,
                heads_q,
                cu_seqlens,
                n_tiles=n_tiles,
                ideal_chunks=ideal,
                num_sms=num_sm,
                b_t=B_T,
            )
            if split
            else None
        )
        work_items = torch.empty(
            (rows, WORK_ITEM_FIELDS), dtype=torch.int32, device=device
        )
        work_count = torch.empty((1,), dtype=torch.int32, device=device)

    tensors = (
        q_hat,
        k_hat,
        v,
        grad_out,
        g_eff_c,
        checkpoints,
        dq_hat,
        dk_hat_h,
        dv_h,
        dg_h,
        work_items,
        item_scratch,
        chunk_scratch,
    )
    use_i64 = requires_int64_abi(*(t for t in tensors if t is not None))
    compiled = _compile_fused_backward(
        reuse_work,
        None if facts is None else facts.static,
        skip_dgate_rev_cumsum,
        num_sm,
        d_k,
        d_v,
        use_i64,
        _SRC_TAG,
    )
    compiled(
        *(facts.scalars() if facts is not None else (0, 0, 0, 0, 0.0, 0, 0, 0)),
        float(scale),
        q_hat,
        k_hat,
        v,
        grad_out,
        g_eff_c,
        raw_beta,
        cu_seqlens,
        checkpoints,
        dq_hat,
        dk_hat_h,
        dv_h,
        dg_h,
        drb_h,
        work_items,
        work_count,
        item_scratch,
        chunk_scratch,
        schedulers,
        schedulers[0:2],
        schedulers[2:4],
        slots,
    )
    return dq_hat, dk_hat_h, dv_h, dg_h, drb_h
