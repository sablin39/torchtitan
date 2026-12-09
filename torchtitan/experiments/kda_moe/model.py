# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text-only KDA and mixture-of-experts decoder."""

from dataclasses import dataclass, field

import spmd_types as spmd

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import MoE
from torchtitan.models.qwen3_5.model import Qwen35TransformerBlock


class QuantileBalancedMoE(MoE):
    """Common MoE with a persistent bias for quantile-only load balancing."""

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        pass

    def __init__(self, config: Config):
        if config.load_balance_coeff is not None:
            raise ValueError(
                "QuantileBalancedMoE cannot combine sign-based and quantile balancing."
            )
        super().__init__(config)
        del self.expert_bias_E
        self.register_buffer(
            "expert_bias_E",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=True,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.router.tokens_per_expert_E.device
        super()._init_self_buffers(buffer_device=buffer_device)
        with torch.device(buffer_device):
            self.expert_bias_E = torch.zeros(
                self.router.num_experts,
                dtype=torch.float32,
            )


class KDAMoEModel(Decoder):
    """Text-only decoder with KDA and quantile-balanced MoE on every layer."""

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.moe import register_moe_quantile_balancing_hook

        register_moe_quantile_balancing_hook(
            optimizers, model_parts, parallelism_context
        )

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        layers: list[Qwen35TransformerBlock.Config]  # pyrefly: ignore [bad-override]
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "gated_rmsnorm",
                    "fused_binary_activation",
                    "fp32_to_bf16_split",
                ]
            )
        )

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        from torch.distributed.tensor import DTensor

        from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
        from torchtitan.experiments.kda_moe.mxfp8 import FusedResidualKDAMoEBlock

        layers = list(self.layers.values())
        can_fuse_cross_layer = (
            len(layers) > 0
            and self.norm is not None
            and isinstance(h, torch.Tensor)
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and not isinstance(h, DTensor)
            and not spmd.is_type_checking()
            and not is_in_batch_invariant_mode()
            and all(isinstance(layer, FusedResidualKDAMoEBlock) for layer in layers)
        )
        if not can_fuse_cross_layer:
            return super().forward_embeddings(
                h,
                positions,
                attention_metadata,
                padding_mask=padding_mask,
                aux_loss_denominators=aux_loss_denominators,
            )

        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )

        res: torch.Tensor | None = None
        for layer in layers:
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            h, res = layer(
                h,
                layer_attention_metadata,
                positions,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
                prev_residual_TD=res,
                return_residual_pair=True,
            )

        assert res is not None
        # Use standard pre-LM-head norm here so FSDPKDAMoEModel returns a
        # non-view tensor (avoiding FSDP2 view-output warnings in chunked loss).
        h = self._pre_lm_head_norm_and_gather(res + h)

        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h
