# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GQA-aware split-K work-table helpers for model-local fused KDA kernels.

Scans unexpanded KV-head gates g_eff_c [T, G, K] once per KV head (2x fewer
CTAs and 2x less HBM traffic than scanning expanded [T, H_q, K]) and replicates
each chunk's scalar worst-channel log2 sum across the group_size query heads in
chunk_scratch. Also provides a tiny PDL scheduler-reset kernel so backward can
reuse forward's (work_items, work_count) without re-running split_plan/scan/walk.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass

from attn_gym.linear._delta_rule.warpdrive import work_tables as wt
from cutlass import cute, Float32, Int32, Int64


@cute.kernel
def zero_scheduler_kernel(scheduler: cute.Tensor):
    """Zero a tiny (<= 4 element) ticket scheduler before PDL-dependent consumers."""
    tidx = Int32(cute.arch.thread_idx()[0])
    if tidx < Int32(scheduler.shape[0]):
        scheduler[tidx] = Int32(0)
    cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def split_scan_gqa_kernel(
    b_t: cutlass.Constexpr[int],
    scan_rows: cutlass.Constexpr[int],
    warmup_cap: cutlass.Constexpr[int],
    gate_channels: cutlass.Constexpr[int],
    overhead_chunks: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
    n_heads_out: Int32,
    n_tiles: Int32,
    ideal_chunks: Int32,
    batch_size: Int32,
    n_scan_blocks: Int32,
    mGate: cute.Tensor,  # (T, G, K) unexpanded KV-head FP32 gate
    mCuSeqlens: cute.Tensor,
    mChunkVals: cute.Tensor,  # (rows, H_q)
):
    """Windowed chunk scan over unexpanded GQA gates [T, G, K].

    CTA (x, g) scans chunk-scratch rows for KV head g and broadcasts the scalar
    chunk max across query heads [g * g_ratio, (g + 1) * g_ratio) in mChunkVals.
    """
    cute.arch.griddepcontrol_wait()
    tidx = Int32(cute.arch.thread_idx()[0])
    bidx = cute.arch.block_idx()
    g_head = Int32(bidx[1])
    g_ratio = n_heads_out // Int32(mGate.shape[1])
    lane_idx = tidx % Int32(wt.WARP_SIZE)
    widx = tidx // Int32(wt.WARP_SIZE)
    cpl = cutlass.const_expr(gate_channels // wt.WARP_SIZE)
    gate_elem_bytes = cutlass.const_expr(mGate.element_type.width // 8)
    common = wt.read_plan(mChunkVals)
    if common >= Int32(0):
        blk = Int32(bidx[0])
        while blk < n_scan_blocks:
            row0 = (blk * Int32(wt.SCAN_WARPS) + widx) * Int32(scan_rows)
            batch_idx = wt.locate_row(b_t, batch_size, mCuSeqlens, row0)
            (
                batch_start,
                batch_end,
                batch_num_chunks,
                chunk_value_base,
                span,
                num_blocks,
            ) = wt.scan_row_sequence(
                b_t,
                overhead_chunks,
                num_sms,
                n_tiles,
                ideal_chunks,
                common,
                mCuSeqlens,
                batch_idx,
            )
            for rr in cutlass.range_constexpr(scan_rows):
                row = row0 + Int32(rr)
                while (batch_idx + Int32(1) < batch_size) and (
                    wt.cu_at(mCuSeqlens, batch_idx + 1) // Int32(b_t)
                    + batch_idx
                    + Int32(1)
                    <= row
                ):
                    batch_idx = batch_idx + Int32(1)
                    (
                        batch_start,
                        batch_end,
                        batch_num_chunks,
                        chunk_value_base,
                        span,
                        num_blocks,
                    ) = wt.scan_row_sequence(
                        b_t,
                        overhead_chunks,
                        num_sms,
                        n_tiles,
                        ideal_chunks,
                        common,
                        mCuSeqlens,
                        batch_idx,
                    )
                c = row - chunk_value_base
                if (c >= 0) and (c < batch_num_chunks) and (num_blocks > 1):
                    if wt.near_boundary(
                        warmup_cap + wt.SNAP_CHUNKS,
                        c,
                        span if span > 0 else Int32(1),
                        num_blocks,
                    ):
                        row_elements = Int32(mGate.stride[0])
                        lane_base = Int64(
                            g_head * Int32(mGate.stride[1]) + lane_idx * Int32(cpl)
                        )
                        gate_addr = mGate.iterator.toint() + lane_base * Int64(
                            gate_elem_bytes
                        )
                        gate_ptr = mGate.iterator + lane_base
                        ch_acc = cute.make_rmem_tensor((cpl,), Float32)
                        for q in cutlass.range_constexpr(cpl):
                            ch_acc[q] = Float32(0.0)
                        for tt in cutlass.range(0, b_t, 1, unroll_full=True):
                            pos = batch_start + c * Int32(b_t) + Int32(tt)
                            inb = pos < batch_end
                            pos_r = pos if inb else batch_start
                            grow = Int64(pos_r) * Int64(row_elements)
                            if cutlass.const_expr(cpl % 4 == 0):
                                for q4 in cutlass.range_constexpr(cpl // 4):
                                    addr = gate_addr + (grow + Int64(4 * q4)) * Int64(
                                        gate_elem_bytes
                                    )
                                    if cutlass.const_expr(
                                        mGate.element_type is Float32
                                    ):
                                        quad = wt.ld_global_v(addr, Float32, 4)
                                    else:
                                        w0, w1 = wt.ld_global_v(addr, Int32, 2)
                                        frag = (
                                            cutlass.Vector.from_elements(
                                                (w0, w1), Int32
                                            )
                                            .bitcast(mGate.element_type)
                                            .to(Float32)
                                        )
                                        quad = (frag[0], frag[1], frag[2], frag[3])
                                    for qq, gvq in enumerate(quad):
                                        q = 4 * q4 + qq
                                        gvq = gvq if inb else Float32(0.0)
                                        ch_acc[q] = ch_acc[q] + wt.clamped_log2(gvq)
                            else:
                                for q in cutlass.range_constexpr(cpl):
                                    gv = (gate_ptr + grow + Int32(q)).load().to(Float32)
                                    gv = gv if inb else Float32(0.0)
                                    ch_acc[q] = ch_acc[q] + wt.clamped_log2(gv)

                        m = ch_acc[0]
                        for q in cutlass.range_constexpr(1, cpl):
                            m = m if m > ch_acc[q] else ch_acc[q]
                        for off in [1, 2, 4, 8, 16]:
                            other = Float32(cute.arch.shuffle_sync_bfly(m, off))
                            m = m if m > other else other
                        if lane_idx == 0:
                            base_h = g_head * g_ratio
                            for r in cutlass.range(g_ratio):
                                mChunkVals[chunk_value_base + c, base_h + r] = m
            blk = blk + Int32(cute.arch.grid_dim()[0])
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def launch_split_table_gqa(
    static: cutlass.Constexpr,
    n_heads_out: Int32,
    n_tiles: Int32,
    ideal_chunks: Int32,
    batch_size: Int32,
    log2_thresh: Float32,
    n_scan_ctas: Int32,
    n_scan_blocks: Int32,
    n_walk_ctas: Int32,
    gate_g: cute.Tensor,  # (T, G, K) unexpanded KV-head gate
    cu_seqlens: cute.Tensor,
    chunk_scratch: cute.Tensor,
    staging: cute.Tensor,
    work_count: cute.Tensor,
    stream: cuda.CUstream,
) -> None:
    """Plan, GQA-scan (G heads), and walk (H_q heads) into staging/work_count."""
    b_t, scan_rows, gate_channels, overhead_chunks, warmup_cap, num_sms = static
    wt.split_plan_kernel(
        b_t,
        overhead_chunks,
        num_sms,
        n_heads_out,
        n_tiles,
        ideal_chunks,
        batch_size,
        Int32(gate_g.shape[0]),
        cu_seqlens,
        chunk_scratch,
        work_count,
    ).launch(grid=(1, 1, 1), block=(wt.PLAN_THREADS, 1, 1), stream=stream, use_pdl=True)
    split_scan_gqa_kernel(
        b_t,
        scan_rows,
        warmup_cap,
        gate_channels,
        overhead_chunks,
        num_sms,
        n_heads_out,
        n_tiles,
        ideal_chunks,
        batch_size,
        n_scan_blocks,
        gate_g,
        cu_seqlens,
        chunk_scratch,
    ).launch(
        grid=(n_scan_ctas, Int32(gate_g.shape[1]), 1),
        block=(wt.SCAN_THREADS, 1, 1),
        stream=stream,
        use_pdl=True,
    )
    wt.split_walk_kernel(
        b_t,
        overhead_chunks,
        warmup_cap,
        gate_channels == 0,
        num_sms,
        n_heads_out,
        n_tiles,
        ideal_chunks,
        log2_thresh,
        cu_seqlens,
        chunk_scratch,
        staging,
        work_count,
    ).launch(
        grid=(n_walk_ctas, 1, 1),
        block=(wt.WALK_THREADS, 1, 1),
        stream=stream,
        use_pdl=True,
    )


def split_table_facts_gqa(
    gate_g,
    heads_out: int,
    cu_seqlens,
    *,
    n_tiles: int,
    ideal_chunks: int,
    num_sms: int,
    b_t: int,
) -> wt.SplitTableFacts:
    """Compute SplitTableFacts using logical heads_out (H_q) over unexpanded gate_g (T, G, K)."""
    tokens = int(gate_g.shape[0])
    d_k = int(gate_g.shape[2])
    batch_size = int(cu_seqlens.shape[0]) - 1
    return wt._split_table_facts(
        (tokens, int(heads_out), d_k),
        batch_size,
        int(n_tiles),
        int(ideal_chunks),
        int(num_sms),
        int(b_t),
    )
