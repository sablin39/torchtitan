# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert rwkv7-ops RWKV7 Hugging Face checkpoints to native layouts."""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import RWKV7Model


class RWKV7StateDictAdapter(StateDictAdapter):
    """Map RWKV7 projections, low-rank branches, norms, and mixing weights."""

    model_config: RWKV7Model.Config  # pyrefly: ignore [bad-override]

    def __init__(self, model_config: RWKV7Model.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.model_config = model_config
        self.from_hf_map = {
            "model.embeddings.weight": "tok_embeddings.weight",
            "model.norm.weight": "norm.weight",
            "model.norm.bias": "norm.bias",
            "lm_head.weight": "lm_head.weight",
        }
        hf_fields = {
            "attn.x_r": "x_r",
            "attn.x_w": "x_w",
            "attn.x_k": "x_k",
            "attn.x_v": "x_v",
            "attn.x_a": "x_a",
            "attn.x_g": "x_g",
            "attn.k_k": "attention.k_k",
            "attn.k_a": "attention.k_a",
            "attn.r_k": "attention.r_k",
            "attn.r_proj.weight": "attention.r_proj.weight",
            "attn.k_proj.weight": "attention.k_proj.weight",
            "attn.v_proj.weight": "attention.v_proj.weight",
            "attn.o_proj.weight": "attention.o_proj.weight",
            "attn.g_norm.weight": "attention.g_weight",
            "attn.g_norm.bias": "attention.g_bias",
            "attn_norm.weight": "attention_norm.weight",
            "attn_norm.bias": "attention_norm.bias",
            "ffn.x_k": "feed_forward.x_k",
            "ffn.key.weight": "feed_forward.key.weight",
            "ffn.value.weight": "feed_forward.value.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "ffn_norm.bias": "ffn_norm.bias",
        }
        for name in ("w", "a", "g", "v"):
            hf_fields[
                f"attn.{name}_lora.lora.0.weight"
            ] = f"attention.{name}_lora.down.weight"
            hf_fields[
                f"attn.{name}_lora.lora.2.weight"
            ] = f"attention.{name}_lora.up.weight"
            if name != "g":
                hf_fields[
                    f"attn.{name}_lora.lora.2.bias"
                ] = f"attention.{name}_lora.up.bias"
        hf_fields["pre_norm.weight"] = "pre_norm.weight"
        hf_fields["pre_norm.bias"] = "pre_norm.bias"
        for hf_name, tt_name in hf_fields.items():
            self.from_hf_map[f"model.layers.{{}}.{hf_name}"] = f"layers.{{}}.{tt_name}"

    def _reshape(self, hf_key: str, value: Any) -> Any:
        if hf_key.endswith(tuple(f"attn.x_{name}" for name in "rwkvag")):
            return value.reshape(-1)
        if "attn.k_k" in hf_key or "attn.k_a" in hf_key:
            return value.reshape(self.model_config.dim // 64, 64)
        if hf_key.endswith(("attn.g_norm.weight", "attn.g_norm.bias")):
            return value.reshape(self.model_config.dim // 64, 64)
        return value

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("RWKV7 does not support quantized HF checkpoint layouts")
        to_hf_map = {v: k for k, v in self.from_hf_map.items()}
        hf_state_dict = {}
        for tt_key, value in state_dict.items():
            abstract_key = re.sub(r"^layers\.\d+\.", "layers.{}.", tt_key)
            if abstract_key not in to_hf_map:
                continue
            hf_key = to_hf_map[abstract_key]
            if "attn.x_" in hf_key:
                value = value.reshape(1, 1, -1)
            elif hf_key.endswith(("attn.k_k", "attn.k_a")):
                value = value.reshape(-1)
            elif hf_key.endswith(("attn.g_norm.weight", "attn.g_norm.bias")):
                value = value.reshape(-1)
            if "{}" in hf_key:
                layer_num = tt_key.split(".")[1]
                hf_key = hf_key.replace("{}", layer_num, 1)
            hf_state_dict[hf_key] = value
        return hf_state_dict

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("RWKV7 does not support quantized HF checkpoint layouts")
        tt_state_dict = {}
        for hf_key, value in hf_state_dict.items():
            abstract_key = re.sub(r"^model\.layers\.\d+\.", "model.layers.{}.", hf_key)
            if abstract_key not in self.from_hf_map:
                continue
            tt_key = self.from_hf_map[abstract_key]
            if "{}" in tt_key:
                layer_num = hf_key.split(".")[2]
                tt_key = tt_key.replace("{}", layer_num, 1)
            tt_state_dict[tt_key] = self._reshape(hf_key, value)
        return tt_state_dict
