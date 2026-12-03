# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BF16 kernels for the single-rank MoE dispatcher and four-GPU KDA recipes.

T = tokens, K = selected experts, R = routed rows, E = experts, D = model
width, F = expert hidden width. Each token contributes K routed rows.
"""

from dataclasses import dataclass

import torch
import torch_remat as remat
import triton
import triton.language as tl

from torchtitan.models.common.moe.token_dispatcher import (
    LocalDispatchMetadata,
    LocalTokenDispatcher,
)


@triton.jit
def _combine(
    rows,
    scores,
    order,
    output,
    T: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    WEIGHT: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    mask = (token < T)[:, None] & (col < D)[None, :]
    result = tl.full((BT, BD), 0, tl.float32)
    for slot in tl.static_range(K):
        routed = tl.load(order + token * K + slot, token < T, 0)
        if R * D >= 2147483648:
            routed = routed.to(tl.int64)
        value = tl.load(rows + routed[:, None] * D + col[None, :], mask, 0).to(
            tl.float32
        )
        if WEIGHT:
            s = tl.load(scores + routed, token < T, 0)
            value = (value * s[:, None]).to(tl.bfloat16).to(tl.float32)
        result += value
        result = result.to(tl.bfloat16).to(tl.float32)
    if T * D >= 2147483648:
        token = token.to(tl.int64)
    tl.store(output + token[:, None] * D + col[None, :], result, mask)


@triton.jit
def _combine_backward(
    rows,
    scores,
    route_to_token,
    grad,
    grad_rows,
    grad_scores,
    N: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, BD)
    token = tl.load(route_to_token + row, row < N, 0)
    if N * D >= 2147483648:
        row = row.to(tl.int64)
        token = token.to(tl.int64)
    mask = (row < N)[:, None] & (col < D)[None, :]
    offs = row[:, None] * D + col[None, :]
    live = mask & (token >= 0)[:, None]
    dy = tl.load(grad + token[:, None] * D + col[None, :], live, 0).to(tl.float32)
    y = tl.load(rows + offs, live, 0).to(tl.float32)
    s = tl.load(scores + row, row < N, 0)
    tl.store(grad_rows + offs, dy * s[:, None], mask)
    tl.store(grad_scores + row, tl.sum(dy * y, axis=1), row < N)


def _reduce_rows(rows, scores, order, weighted):
    tokens, top_k = order.shape
    width = rows.shape[1]
    output = torch.empty((tokens, width), dtype=rows.dtype, device=rows.device)
    _combine[(triton.cdiv(tokens, 8), triton.cdiv(width, 256))](
        rows,
        scores,
        order,
        output,
        tokens,
        width,
        top_k,
        rows.shape[0],
        weighted,
        8,
        256,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _gather_padded(x, token, out, R: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    src = tl.load(token + row)
    if R * D >= 2147483648:
        row = row.to(tl.int64)
        src = src.to(tl.int64)
    value = tl.load(x + src * D + col, (src >= 0) & (col < D), 0)
    tl.store(out + row * D + col, value, col < D)


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, token, order):
        ctx.save_for_backward(order)
        if token.numel() != order.numel():
            rows, width = token.numel(), x.shape[-1]
            padded = x.new_empty((rows, width))
            _gather_padded[(rows, triton.cdiv(width, 512))](
                x.contiguous(), token, padded, rows, width, 512
            )
            return padded
        return torch.index_select(x, 0, token)

    @staticmethod
    def backward(ctx, grad):
        (order,) = ctx.saved_tensors
        return _reduce_rows(grad.contiguous(), order, order, False), None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, scores, token, order):
        ctx.save_for_backward(rows, scores, token)
        return _reduce_rows(rows, scores, order, True)

    @staticmethod
    def backward(ctx, grad):
        rows, scores, token = ctx.saved_tensors
        n, d = rows.shape
        dr = torch.empty_like(rows)
        ds = torch.empty_like(scores)
        _combine_backward[(triton.cdiv(n, 4),)](
            rows,
            scores,
            token,
            grad.contiguous(),
            dr,
            ds,
            n,
            d,
            4,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return dr, ds, None, None


@dataclass(frozen=True, kw_only=True)
class _OrderedDispatchMetadata(LocalDispatchMetadata):
    sorted_rows_TK: torch.Tensor  # noqa: N815


class OrderedLocalTokenDispatcher(LocalTokenDispatcher):
    """Reuse expert-row order for deterministic BF16 sums in forward and backward."""

    @dataclass(kw_only=True, slots=True)
    class Config(LocalTokenDispatcher.Config):
        pad_multiple: int = 1

        def __post_init__(self):
            if self.pad_multiple < 1:
                raise ValueError("Expert group alignment must be positive.")

    def __init__(self, config: Config):
        super().__init__(config)
        self.pad_multiple = config.pad_multiple

    def dispatch(self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE):
        if x_TD.dtype != torch.bfloat16 or topk_scores_TK.dtype != torch.float32:
            raise ValueError(
                "Ordered KDA dispatch requires BF16 features and FP32 scores."
            )
        num_tokens, top_k = topk_expert_ids_TK.shape
        permutation_R = torch.argsort(
            topk_expert_ids_TK.reshape(-1).to(self._expert_ids_sort_dtype), stable=True
        )
        counts_E = routing_map_TE.sum(dim=0)
        rows_R = torch.arange(permutation_R.numel(), device=x_TD.device)
        tokens_R = (permutation_R // top_k).int()
        scores_R = topk_scores_TK.reshape(-1)[permutation_R]
        if self.pad_multiple > 1:
            align = self.pad_multiple
            padded_counts_E = (counts_E + align - 1) // align * align
            padding_E = padded_counts_E - counts_E
            before_E = padding_E.cumsum(0) - padding_E
            rows_R = rows_R + before_E[topk_expert_ids_TK.reshape(-1)[permutation_R]]
            # A static capacity avoids a host read of the last dynamic expert offset.
            capacity = (
                triton.cdiv(rows_R.numel() + counts_E.numel() * (align - 1), align)
                * align
            )
            tokens_R = tokens_R.new_full((capacity,), -1).scatter_(0, rows_R, tokens_R)
            scores_R = scores_R.new_zeros((capacity,)).scatter_(0, rows_R, scores_R)
            counts_E = padded_counts_E
        inverse_R = torch.empty_like(permutation_R, dtype=torch.int32)
        inverse_R.scatter_(0, permutation_R, rows_R.int())
        # Native scatter_add accumulates the routed rows in expert order.
        sorted_rows_TK = inverse_R.reshape(num_tokens, top_k).sort(dim=1).values
        metadata = _OrderedDispatchMetadata(
            topk_scores_experts_sorted_N=scores_R,
            token_indices_experts_sorted_N=tokens_R,
            sorted_rows_TK=sorted_rows_TK,
        )
        return (
            _Dispatch.apply(x_TD, tokens_R, sorted_rows_TK),
            counts_E,
            metadata,
        )

    def combine(self, routed_output_RD, metadata, x_TD):
        if not routed_output_RD.is_contiguous():
            raise ValueError("Ordered KDA combine requires contiguous expert outputs.")
        remat.recompute_needs_tensor(routed_output_RD)
        return _Combine.apply(
            routed_output_RD,
            metadata.topk_scores_experts_sorted_N,
            metadata.token_indices_experts_sorted_N,
            metadata.sorted_rows_TK,
        )


@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _situ(
    x,
    dy,
    out,
    N: tl.constexpr,
    F: tl.constexpr,
    BETA: tl.constexpr,
    UP: tl.constexpr,
    BWD: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    if N * 2 >= 2147483648:
        tile = tile.to(tl.int64)
    idx = tile * B + tl.arange(0, B)
    off = idx // F * (2 * F) + idx % F
    g = tl.load(x + off, idx < N, 0).to(tl.float32)
    u = tl.load(x + off + F, idx < N, 0).to(tl.float32)
    tg = _tanh(g / BETA)
    tu = _tanh(u / UP)
    sg = tl.sigmoid(g)
    gate = BETA * tg * sg
    up = UP * tu
    if BWD:
        grad = tl.load(dy + idx, idx < N, 0).to(tl.float32)
        dg = (grad * up) * ((1 - tg * tg) * sg + BETA * tg * sg * (1 - sg))
        du = (grad * gate) * (1 - tu * tu)
        tl.store(out + off, dg, idx < N)
        tl.store(out + off + F, du, idx < N)
    else:
        tl.store(out + idx, gate * up, idx < N)


def clipped_situ(
    gate_up_R2F: torch.Tensor,
    *,
    beta: float,
    up: float,
    grad_RF: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate the BF16 SiTU activation or its gate/up derivative."""
    if (
        not gate_up_R2F.is_contiguous()
        or gate_up_R2F.shape[-2] != 2
        or gate_up_R2F.dtype != torch.bfloat16
    ):
        raise ValueError("Expected contiguous BF16 gate/up pairs")
    width = gate_up_R2F.shape[-1]
    count = gate_up_R2F.numel() // 2
    if grad_RF is None:
        result = gate_up_R2F.new_empty((*gate_up_R2F.shape[:-2], width))
        grad = None
    else:
        result = torch.empty_like(gate_up_R2F)
        grad = grad_RF.contiguous()
    _situ[(triton.cdiv(count, 1024),)](
        gate_up_R2F,
        grad,
        result,
        count,
        width,
        beta,
        up,
        grad is not None,
        1024,
        enable_fp_fusion=False,
    )
    return result
