# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import spmd_types as spmd
import torch

_REPLICATED = {"dp": spmd.R, "cp": spmd.R, "tp": spmd.R}
_TOKENS_REPLICATED = {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.R}
_TOKENS_HEAD_SHARDED = {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(1)}
_RECURRENT_HEAD_SHARDED = {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(2)}
_HEADS_SHARDED = {"dp": spmd.R, "cp": spmd.R, "tp": spmd.S(0)}


def _prologue_threads(dim: int) -> int:
    # The upstream forward uses 512 threads by default, which fails TileLang
    # layout inference for the 768-wide model. Match its backward thread selection.
    # TODO: Upstream this selection to sablin39/rwkv-ops and use its autograd wrapper.
    threads = min(512, dim)
    while threads > 1 and dim % threads:
        threads //= 2
    return threads


@torch.library.custom_op("torchtitan::rwkv7_fused_prologue", mutates_args=())
def _fused_prologue_op(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    bias_D: torch.Tensor,
    mix_6D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    from rwkv7_kernels.rwkv7.fused_proj_prologue import fused_forward

    return fused_forward(
        x_TD,
        weight_D,
        bias_D,
        mix_6D,
        cu_seqlens=cu_seqlens,
        threads=_prologue_threads(x_TD.shape[-1]),
    )


@_fused_prologue_op.register_fake
def _fused_prologue_fake(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    bias_D: torch.Tensor,
    mix_6D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return tuple(x_TD.new_empty(x_TD.shape) for _ in range(6))


def _fused_prologue_setup_context(ctx, inputs, output) -> None:
    x_TD, weight_D, bias_D, mix_6D, cu_seqlens = inputs
    ctx.save_for_backward(x_TD, weight_D, bias_D, mix_6D, cu_seqlens)


@torch.library.custom_op("torchtitan::rwkv7_fused_prologue_backward", mutates_args=())
def _fused_prologue_backward_op(
    grad_r: torch.Tensor,
    grad_w: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    grad_a: torch.Tensor,
    grad_g: torch.Tensor,
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    bias_D: torch.Tensor,
    mix_6D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from rwkv7_kernels.rwkv7.proj_prologue_bwd import backward

    grad_x, grad_weight, grad_bias, grad_mix = backward(
        x_TD,
        weight_D,
        bias_D,
        mix_6D,
        (grad_r, grad_w, grad_k, grad_v, grad_a, grad_g),
        cu_seqlens=cu_seqlens,
        threads=_prologue_threads(x_TD.shape[-1]),
    )
    return (
        grad_x,
        grad_weight.to(weight_D.dtype),
        grad_bias.to(bias_D.dtype),
        grad_mix.to(mix_6D.dtype),
    )


@_fused_prologue_backward_op.register_fake
def _fused_prologue_backward_fake(
    grad_r: torch.Tensor,
    grad_w: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    grad_a: torch.Tensor,
    grad_g: torch.Tensor,
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    bias_D: torch.Tensor,
    mix_6D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x_TD),
        torch.empty_like(weight_D),
        torch.empty_like(bias_D),
        torch.empty_like(mix_6D),
    )


def _fused_prologue_backward(ctx, *grad_outputs) -> tuple:
    x_TD, weight_D, bias_D, mix_6D, cu_seqlens = ctx.saved_tensors
    grads = tuple(
        torch.zeros_like(x_TD) if grad is None else grad for grad in grad_outputs
    )
    return (
        *_fused_prologue_backward_op(
            *grads, x_TD, weight_D, bias_D, mix_6D, cu_seqlens
        ),
        None,
    )


_fused_prologue_op.register_autograd(
    _fused_prologue_backward, setup_context=_fused_prologue_setup_context
)


def fused_prologue(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    bias_D: torch.Tensor,
    mix_6D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    if spmd.is_type_checking():
        spmd.assert_type(x_TD, _TOKENS_REPLICATED)
        spmd.assert_type(weight_D, _REPLICATED)
        spmd.assert_type(bias_D, _REPLICATED)
        spmd.assert_type(mix_6D, _REPLICATED)
    # The external custom ops have no SPMD propagation rules. Their layouts are
    # explicitly checked at this boundary instead.
    with spmd.no_typecheck():
        outputs = _fused_prologue_op(x_TD, weight_D, bias_D, mix_6D, cu_seqlens)
    if spmd.is_type_checking():
        spmd.assert_type(outputs, _TOKENS_REPLICATED)
    return outputs


def ffn_prologue(
    x_TD: torch.Tensor,
    x_k_D: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    from rwkv7_kernels.rwkv7 import ffn_prologue as kernel

    if spmd.is_type_checking():
        spmd.assert_type(x_TD, _TOKENS_REPLICATED)
        spmd.assert_type(x_k_D, _REPLICATED)
    with spmd.no_typecheck():
        output_TD = kernel(x_TD, x_k_D, cu_seqlens=cu_seqlens)
    if spmd.is_type_checking():
        spmd.assert_type(output_TD, _TOKENS_REPLICATED)
    return output_TD


def kk_pre(
    k_TD: torch.Tensor,
    a_TD: torch.Tensor,
    k_k_HK: torch.Tensor,
    k_a_HK: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from rwkv7_kernels.rwkv7 import kk_pre_rwkv7

    if spmd.is_type_checking():
        spmd.assert_type(k_TD, _TOKENS_HEAD_SHARDED)
        spmd.assert_type(a_TD, _TOKENS_HEAD_SHARDED)
        spmd.assert_type(k_k_HK, _HEADS_SHARDED)
        spmd.assert_type(k_a_HK, _HEADS_SHARDED)
    with spmd.no_typecheck():
        outputs = kk_pre_rwkv7(k_TD, a_TD, k_k_HK, k_a_HK, head_dim)
    if spmd.is_type_checking():
        spmd.assert_type(outputs, _TOKENS_HEAD_SHARDED)
    return outputs


def chunk_rwkv7(
    r_BTHK: torch.Tensor,
    w_BTHK: torch.Tensor,
    k_BTHK: torch.Tensor,
    v_BTHV: torch.Tensor,
    a_BTHK: torch.Tensor,
    b_BTHK: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int,
    decay_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from rwkv7_kernels.dplr import chunk_rwkv7 as kernel

    if spmd.is_type_checking():
        spmd.assert_type(
            (r_BTHK, w_BTHK, k_BTHK, v_BTHV, a_BTHK, b_BTHK),
            _RECURRENT_HEAD_SHARDED,
        )
    with spmd.no_typecheck():
        output_BTHV, final_state = kernel(
            r=r_BTHK,
            w=w_BTHK,
            k=k_BTHK,
            v=v_BTHV,
            a=a_BTHK,
            b=b_BTHK,
            scale=1.0,
            initial_state=None,
            output_final_state=False,
            # Upstream's LongTensor annotation is narrower than its int32 API.
            cu_seqlens=cu_seqlens,  # pyrefly: ignore [bad-argument-type]
            chunk_size=chunk_size,
            disable_recompute=False,
            cp_context=None,
            lower_bound=-decay_scale,
        )
    if spmd.is_type_checking():
        spmd.assert_type(output_BTHV, _RECURRENT_HEAD_SHARDED)
    return output_BTHV, final_state


def gn_corr(
    output_THV: torch.Tensor,
    r_THK: torch.Tensor,
    k_THK: torch.Tensor,
    r_k_HK: torch.Tensor,
    v_THV: torch.Tensor,
    g_THV: torch.Tensor,
    weight_HV: torch.Tensor,
    bias_HV: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    from rwkv7_kernels.rwkv7 import gn_corr_standalone

    if spmd.is_type_checking():
        spmd.assert_type((output_THV, r_THK, k_THK, v_THV, g_THV), _TOKENS_HEAD_SHARDED)
        spmd.assert_type((r_k_HK, weight_HV, bias_HV), _HEADS_SHARDED)
    with spmd.no_typecheck():
        corrected_THV = gn_corr_standalone(
            output_THV,
            r_THK,
            k_THK,
            r_k_HK,
            v_THV,
            g_THV,
            weight_HV,
            bias_HV,
            eps,
        )
    if spmd.is_type_checking():
        spmd.assert_type(corrected_THV, _TOKENS_HEAD_SHARDED)
    return corrected_THV


__all__ = ["chunk_rwkv7", "ffn_prologue", "fused_prologue", "gn_corr", "kk_pre"]
