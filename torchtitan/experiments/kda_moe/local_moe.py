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

from torchtitan.models.common.activation import SiTUGLU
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
        if T * K * D >= 2147483648:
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
    dy = tl.load(grad + token[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    y = tl.load(rows + offs, mask, 0).to(tl.float32)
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
        weighted,
        8,
        256,
        enable_fp_fusion=False,
    )
    return output


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, token, order):
        ctx.save_for_backward(order)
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
        pass

    def dispatch(self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE):
        if x_TD.dtype != torch.bfloat16 or topk_scores_TK.dtype != torch.float32:
            raise ValueError(
                "Ordered KDA dispatch requires BF16 features and FP32 scores."
            )
        num_tokens, top_k = topk_expert_ids_TK.shape
        permutation_R = torch.argsort(
            topk_expert_ids_TK.reshape(-1).to(self._expert_ids_sort_dtype), stable=True
        )
        inverse_R = torch.empty_like(permutation_R, dtype=torch.int32)
        inverse_R.scatter_(
            0,
            permutation_R,
            torch.arange(permutation_R.numel(), device=x_TD.device, dtype=torch.int32),
        )
        # Native scatter_add accumulates the routed rows in expert order.
        sorted_rows_TK = inverse_R.reshape(num_tokens, top_k).sort(dim=1).values
        tokens_R = (permutation_R // top_k).int()
        metadata = _OrderedDispatchMetadata(
            topk_scores_experts_sorted_N=topk_scores_TK.reshape(-1)[permutation_R],
            token_indices_experts_sorted_N=tokens_R,
            sorted_rows_TK=sorted_rows_TK,
        )
        return (
            _Dispatch.apply(x_TD, tokens_R, sorted_rows_TK),
            routing_map_TE.sum(dim=0),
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


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta, up):
        if not x.is_contiguous() or x.shape[-2] != 2 or x.dtype != torch.bfloat16:
            raise ValueError("Expected contiguous BF16 gate/up pairs")
        y = torch.empty((*x.shape[:-2], x.shape[-1]), device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x)
        ctx.constants = (y.numel(), x.shape[-1], beta, up)
        _situ[(triton.cdiv(y.numel(), 1024),)](
            x, y, y, *ctx.constants, False, 1024, enable_fp_fusion=False
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _situ[(triton.cdiv(dy.numel(), 1024),)](
            x, dy.contiguous(), dx, *ctx.constants, True, 1024, enable_fp_fusion=False
        )
        return dx, None, None


class FusedSiTUGLU(SiTUGLU):
    """Read the packed BF16 gate and up projections once in each direction."""

    @dataclass(kw_only=True, slots=True)
    class Config(SiTUGLU.Config):
        pass

    def __call__(self, gate_up, *, offsets=None):
        if self.linear_beta is None:
            raise ValueError("The fused KDA activation requires a tanh bound for up.")
        return _SiTU.apply(gate_up, self.beta, self.linear_beta)
