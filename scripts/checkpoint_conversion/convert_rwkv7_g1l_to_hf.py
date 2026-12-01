# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert official RWKV7 G1l PyTorch checkpoints to rwkv7-ops HF models."""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download, split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

REFERENCE_REPO = "ZoomFly/rwkv-vl-1.5v100m-finevisionmax"
ASSET_FILES = (
    "tokenizer.py",
    "tokenizer_core.py",
    "wr_vocab_v20230424.txt",
    "tokenizer_config.json",
)
CONFIGURATION_SOURCE = """from transformers import PreTrainedConfig


class RWKV7Config(PreTrainedConfig):
    model_type = "rwkv7_g1l"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size=2048,
        intermediate_size=None,
        num_hidden_layers=24,
        head_dim=64,
        num_heads=None,
        decay_low_rank_dim=64,
        gate_low_rank_dim=128,
        a_low_rank_dim=64,
        v_low_rank_dim=16,
        max_position_embeddings=2048,
        norm_eps=1e-5,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=10060,
        tie_word_embeddings=False,
        vocab_size=65536,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size or 4 * hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.num_heads = num_heads or hidden_size // head_dim
        self.decay_low_rank_dim = decay_low_rank_dim
        self.gate_low_rank_dim = gate_low_rank_dim
        self.a_low_rank_dim = a_low_rank_dim
        self.v_low_rank_dim = v_low_rank_dim
        self.max_position_embeddings = max_position_embeddings
        self.norm_eps = norm_eps
        self.use_cache = use_cache
        self.vocab_size = vocab_size
        self.layer_types = ["linear_attention"] * num_hidden_layers
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["RWKV7Config"]
"""
MODELING_SOURCE = '''from functools import partial

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.cache_utils import Cache, LinearAttentionLayer
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from rwkv7_kernels.dplr import chunk_rwkv7
from rwkv7_kernels.rwkv7 import (
    fused_recurrent_rwkv7_e2e,
    gn_corr_standalone,
    kk_pre_rwkv7,
    token_shift_tilelang,
)
from rwkv7_kernels.rwkv7.layernorm import TileLangLayerNorm

from .configuration_rwkv7 import RWKV7Config

DECAY_BOUND = -0.6065306597126334


class RWKV7Cache(Cache):
    """Transformers linear-attention storage for RWKV7's three token histories."""

    def __init__(self):
        super().__init__(
            layer_class_to_replicate=partial(LinearAttentionLayer, number_of_states=3)
        )
        self._seen_tokens = 0

    @property
    def is_compileable(self):
        return False

    def update(self, *, recurrent_state, conv_state, ffn_state, v_first, layer_idx):
        while len(self.layers) <= layer_idx:
            self.layers.append(self.layer_class_to_replicate())
        for state_idx, value in enumerate((conv_state, ffn_state, v_first)):
            self.update_conv_state(value.unsqueeze(-1), layer_idx, state_idx=state_idx)
        self.update_recurrent_state(recurrent_state, layer_idx)

    def get_seq_length(self, layer_idx=0):
        return self._seen_tokens

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self._seen_tokens + query_length, 0

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)

    def reset(self):
        super().reset()
        self._seen_tokens = 0


class RWKV7LoRA(nn.Module):
    def __init__(self, input_dim, output_dim, low_rank_dim, activation=None, bias=True):
        super().__init__()
        activations = {None: nn.Identity, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
        self.activation = activations[activation]()
        self.lora = nn.Sequential(
            nn.Linear(input_dim, low_rank_dim, bias=False),
            self.activation,
            nn.Linear(low_rank_dim, output_dim, bias=bias),
        )

    def forward(self, x):
        return self.lora(x)


class RWKV7FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.x_k = nn.Parameter(torch.zeros(config.hidden_size))
        self.key = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.value = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = lambda x: torch.nn.functional.relu(x).square()


class RWKV7Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        if config.hidden_size != config.num_heads * config.head_dim:
            raise ValueError("RWKV7 requires hidden_size = num_heads * head_dim")
        self.hidden_size = config.hidden_size
        self.key_dim = config.hidden_size
        self.value_dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.head_v_dim = config.head_dim
        self.layer_idx = layer_idx
        for name in ("r", "w", "k", "v", "a", "g"):
            setattr(self, "x_" + name, nn.Parameter(torch.zeros(1, 1, config.hidden_size)))
        self.k_k = nn.Parameter(torch.zeros(config.hidden_size))
        self.k_a = nn.Parameter(torch.zeros(config.hidden_size))
        self.r_k = nn.Parameter(torch.zeros(config.num_heads, config.head_dim))
        self.r_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.w_lora = RWKV7LoRA(
            config.hidden_size, config.hidden_size, config.decay_low_rank_dim, "tanh"
        )
        self.a_lora = RWKV7LoRA(
            config.hidden_size, config.hidden_size, config.a_low_rank_dim
        )
        self.g_lora = RWKV7LoRA(
            config.hidden_size,
            config.hidden_size,
            config.gate_low_rank_dim,
            "sigmoid",
            bias=False,
        )
        if layer_idx != 0:
            self.v_lora = RWKV7LoRA(
                config.hidden_size, config.hidden_size, config.v_low_rank_dim
            )
        self.g_norm = nn.GroupNorm(
            config.num_heads,
            config.hidden_size,
            eps=config.head_dim * config.norm_eps,
            affine=True,
        )

    def forward(self, hidden_states, past_key_values=None, v_first=None, cu_seqlens=None):
        previous_state = None
        if past_key_values is not None and len(past_key_values.layers) > self.layer_idx:
            previous_state = past_key_values.layers[self.layer_idx]
        previous = None
        recurrent_state = None
        if previous_state is not None:
            previous = previous_state.conv_states[0].squeeze(-1)
            recurrent_state = previous_state.recurrent_states[0]
            if self.layer_idx != 0:
                v_first = previous_state.conv_states[2].squeeze(-1).unsqueeze(1)
        delta, conv_state = token_shift_tilelang(
            hidden_states, cu_seqlens, cache=previous, output_cache=True
        )
        mixed = [
            hidden_states.addcmul(delta, getattr(self, "x_" + name))
            for name in ("r", "w", "k", "v", "a", "g")
        ]
        xr, xw, xk, xv, xa, xg = mixed
        r = self.r_proj(xr)
        w = DECAY_BOUND * self.w_lora(xw).sigmoid()
        k = self.k_proj(xk)
        v = self.v_proj(xv)
        if self.layer_idx == 0:
            v_first = v
        else:
            v = torch.lerp(v, v_first, self.v_lora(xv).sigmoid())
        a = self.a_lora(xa).sigmoid()
        # Official RWKV7 applies sigmoid between the two gate projections.
        g = self.g_lora(xg)
        shape = (*hidden_states.shape[:-1], self.num_heads, self.head_dim)
        k, neg_kk, kka = kk_pre_rwkv7(
            k.reshape(-1, self.key_dim),
            a.reshape(-1, self.key_dim),
            self.k_k,
            self.k_a,
            self.head_dim,
        )
        r = r.view(shape)
        w = w.view(shape)
        k = k.view(shape)
        v = v.view(shape)
        a = a.view(shape)
        if cu_seqlens is not None:
            output, recurrent_state = chunk_rwkv7(
                r=r,
                w=w,
                k=k,
                v=v,
                a=neg_kk,
                b=kka,
                scale=1.0,
                initial_state=recurrent_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_size=64,
                lower_bound=DECAY_BOUND,
            )
        else:
            output, recurrent_state = fused_recurrent_rwkv7_e2e(
                r=r,
                w=w,
                k=k,
                v=v,
                a=neg_kk,
                b=kka,
                scale=1.0,
                initial_state=recurrent_state,
                output_final_state=True,
            )
        output = gn_corr_standalone(
            output.reshape(-1, self.num_heads, self.head_v_dim),
            r.reshape(-1, self.num_heads, self.head_dim),
            k.reshape(-1, self.num_heads, self.head_dim),
            self.r_k,
            v.reshape(-1, self.num_heads, self.head_v_dim),
            g.reshape(-1, self.num_heads, self.head_v_dim),
            self.g_norm.weight.view(self.num_heads, self.head_v_dim),
            self.g_norm.bias.view(self.num_heads, self.head_v_dim),
            self.g_norm.eps,
        ).view_as(hidden_states)
        if cu_seqlens is None:
            terminal_v_first = v_first[:, -1]
        else:
            terminal_v_first = v_first[0, (cu_seqlens[1:] - 1).long()]
        return self.o_proj(output), conv_state, recurrent_state, v_first, terminal_v_first


class RWKV7Block(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        if layer_idx == 0:
            self.pre_norm = TileLangLayerNorm(
                config.hidden_size, elementwise_affine=True, bias=True, eps=config.norm_eps
            )
        self.attn_norm = TileLangLayerNorm(
                config.hidden_size, elementwise_affine=True, bias=True, eps=config.norm_eps
            )
        self.attn = RWKV7Attention(config, layer_idx)
        self.ffn_norm = TileLangLayerNorm(
                config.hidden_size, elementwise_affine=True, bias=True, eps=config.norm_eps
            )
        self.ffn = RWKV7FeedForward(config)

    def forward(
        self,
        hidden_states,
        past_key_values=None,
        cache=None,
        v_first=None,
        cu_seqlens=None,
        **kwargs,
    ):
        residual = self.pre_norm(hidden_states) if self.layer_idx == 0 else hidden_states
        x = self.attn_norm(residual)
        x, conv_state, recurrent_state, v_first, terminal_v_first = self.attn(
            x,
            past_key_values=past_key_values,
            v_first=v_first,
            cu_seqlens=cu_seqlens,
        )
        x, residual = self.ffn_norm(x, residual, True)
        previous = None
        if past_key_values is not None and len(past_key_values.layers) > self.layer_idx:
            previous = past_key_values.layers[self.layer_idx].conv_states[1].squeeze(-1)
        delta, ffn_state = token_shift_tilelang(
            x, cu_seqlens, cache=previous, output_cache=True
        )
        x = x.addcmul(delta, self.ffn.x_k)
        x = self.ffn.value(self.ffn.act_fn(self.ffn.key(x)))
        if cache is not None:
            cache.update(
                recurrent_state=recurrent_state,
                conv_state=conv_state,
                ffn_state=ffn_state,
                v_first=terminal_v_first,
                layer_idx=self.layer_idx,
            )
        return residual + x, v_first


class RWKV7PreTrainedModel(PreTrainedModel):
    config_class = RWKV7Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["RWKV7Block"]
    _supports_cache_class = True


class RWKV7Model(RWKV7PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            RWKV7Block(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = TileLangLayerNorm(
                config.hidden_size, elementwise_affine=True, bias=True, eps=config.norm_eps
            )
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cu_seqlens=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if output_attentions:
            raise ValueError("RWKV7 does not expose attention matrices")
        if past_key_values is not None and not isinstance(past_key_values, RWKV7Cache):
            raise ValueError("past_key_values must be an RWKV7Cache")
        if past_key_values is not None and cu_seqlens is not None:
            raise ValueError("Packed continuation is not supported; decode rectangular batches")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        return_dict = self.config.return_dict if return_dict is None else return_dict
        hidden_states = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        batch_size, query_length, hidden_size = hidden_states.shape
        if attention_mask is not None:
            attention_mask = attention_mask[:, -query_length:]
            if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, query_length):
                raise ValueError("attention_mask must be a [batch, sequence] padding mask")
            if (attention_mask.sum(-1) == 0).any():
                raise ValueError("RWKV7 requires at least one token per sequence")
            hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        previous_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        indices = None
        if past_key_values is None and cu_seqlens is None:
            if attention_mask is None:
                lengths = torch.full(
                    (batch_size,), query_length, dtype=torch.int32, device=hidden_states.device
                )
                indices = torch.arange(
                    batch_size * query_length, device=hidden_states.device
                )
            else:
                lengths = attention_mask.sum(-1, dtype=torch.int32)
                indices = attention_mask.reshape(-1).nonzero(as_tuple=False).flatten()
            hidden_states = hidden_states.reshape(-1, hidden_size)[indices].unsqueeze(0)
            cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
        cache = past_key_values
        if use_cache and cache is None:
            cache = RWKV7Cache()
        v_first = None
        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states, v_first = layer(
                hidden_states,
                past_key_values=past_key_values,
                cache=cache,
                v_first=v_first,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        if indices is not None:
            def repad(x):
                padded = x.new_zeros(batch_size, query_length, hidden_size)
                padded.view(-1, hidden_size)[indices] = x[0]
                return padded

            hidden_states = repad(hidden_states)
            if output_hidden_states:
                all_hidden_states = tuple(repad(x) for x in all_hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        if cache is not None:
            cache._seen_tokens = previous_length + query_length
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=cache,
            hidden_states=all_hidden_states,
            attentions=() if output_attentions else None,
        )
        return output if return_dict else output.to_tuple()


class RWKV7ForCausalLM(RWKV7PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = RWKV7Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def prepare_inputs_for_generation(
        self, input_ids, cache=None, next_sequence_length=None, **kwargs
    ):
        if cache is None:
            cache = RWKV7Cache()
        return super().prepare_inputs_for_generation(
            input_ids=input_ids,
            cache=cache,
            next_sequence_length=next_sequence_length,
            **kwargs,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        past_key_values=None,
        cache=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if past_key_values is not None and cache is not None:
            raise ValueError("Specify only one of past_key_values and cache")
        past_key_values = cache if cache is not None else past_key_values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            hidden_states = hidden_states[:, -logits_to_keep:] if logits_to_keep > 0 else hidden_states
        else:
            hidden_states = hidden_states[:, logits_to_keep]
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )
        if return_dict is None:
            return_dict = self.config.return_dict
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )
        return output if return_dict else output.to_tuple()


__all__ = ["RWKV7Config", "RWKV7ForCausalLM", "RWKV7Model"]
'''
FLAVORS = {
    (12, 768): ("0.1B", 64, 128, 64, 32),
    (24, 1024): ("0.4B", 64, 128, 64, 32),
    (24, 2048): ("1.5B", 96, 256, 96, 64),
    (32, 2560): ("2.9B", 96, 320, 96, 64),
    (32, 4096): ("7.2B", 128, 480, 128, 96),
    (61, 4096): ("13.3B", 192, 384, 192, 128),
}


def download_reference_assets(reference: str) -> Path:
    path = Path(reference).expanduser()
    if path.is_dir():
        return path.resolve()
    return Path(snapshot_download(reference, allow_patterns=list(ASSET_FILES)))


def package_assets(reference_dir: Path, output_dir: Path, context_length: int) -> None:
    for name in ASSET_FILES:
        source = reference_dir / name
        if not source.is_file():
            raise ValueError(f"Reference asset is missing: {source}")
        shutil.copyfile(source, output_dir / name)
    (output_dir / "tokenizer.json").unlink(missing_ok=True)

    tokenizer_config_path = output_dir / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text())
    tokenizer_config.pop("auto_map", None)
    tokenizer_config.pop("processor_class", None)
    tokenizer_config["auto_map"] = {"AutoTokenizer": ["tokenizer.RwkvTokenizer", None]}
    tokenizer_config["model_max_length"] = context_length
    tokenizer_config_path.write_text(json.dumps(tokenizer_config, indent=2) + "\n")


def source_key_to_hf(source_key: str) -> str | None:
    replacements = {
        "emb.weight": "model.embeddings.weight",
        "head.weight": "lm_head.weight",
        "ln_out.weight": "model.norm.weight",
        "ln_out.bias": "model.norm.bias",
    }
    if source_key in replacements:
        return replacements[source_key]
    match = re.fullmatch(r"blocks\.(\d+)\.(.*)", source_key)
    if match is None:
        raise ValueError(f"Unrecognized RWKV7 checkpoint key: {source_key}")
    layer_id, name = match.groups()
    if name in ("ln0.weight", "ln0.bias"):
        if layer_id != "0":
            raise ValueError(f"Unexpected pre-norm in layer {layer_id}: {source_key}")
        return f"model.layers.0.pre_norm.{name.rsplit('.', 1)[-1]}"
    if name.startswith("ln1.") or name.startswith("ln2."):
        prefix = "attn_norm" if name.startswith("ln1.") else "ffn_norm"
        return f"model.layers.{layer_id}.{prefix}.{name.rsplit('.', 1)[-1]}"

    block, parameter = name.split(".", 1)
    if block == "ffn" and parameter in ("x_k", "key.weight", "value.weight"):
        return f"model.layers.{layer_id}.ffn.{parameter}"
    if block == "att":
        if parameter in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "k_k", "k_a", "r_k"):
            return f"model.layers.{layer_id}.attn.{parameter}"
        projection_names = {
            "receptance.weight": "r_proj.weight",
            "key.weight": "k_proj.weight",
            "value.weight": "v_proj.weight",
            "output.weight": "o_proj.weight",
            "ln_x.weight": "g_norm.weight",
            "ln_x.bias": "g_norm.bias",
        }
        if parameter in projection_names:
            return f"model.layers.{layer_id}.attn.{projection_names[parameter]}"
        if match := re.fullmatch(r"([wavg])([012])", parameter):
            branch, part = match.groups()
            if layer_id == "0" and branch == "v":
                # The first layer defines v_first and has no residual branch.
                return None
            if part == "0" and branch == "g":
                raise ValueError(f"Unexpected gate bias in {source_key}")
            suffix = {"0": "lora.2.bias", "1": "lora.0.weight", "2": "lora.2.weight"}[
                part
            ]
            return f"model.layers.{layer_id}.attn.{branch}_lora.{suffix}"
    raise ValueError(f"Unrecognized RWKV7 checkpoint key: {source_key}")


def write_modeling_wrapper(output_dir: Path) -> None:
    (output_dir / "configuration_rwkv7.py").write_text(CONFIGURATION_SOURCE)
    (output_dir / "modeling_rwkv7.py").write_text(MODELING_SOURCE)


def expected_hf_shapes(config) -> dict[str, tuple[int, ...]]:
    namespace = {}
    exec(CONFIGURATION_SOURCE, namespace)
    exec(
        MODELING_SOURCE.replace("from .configuration_rwkv7 import RWKV7Config", ""),
        namespace,
    )
    with torch.device("meta"):
        model = namespace["RWKV7ForCausalLM"](config)
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


def make_config(state: dict[str, torch.Tensor], checkpoint: Path):
    namespace = {}
    exec(CONFIGURATION_SOURCE, namespace)
    RWKV7Config = namespace["RWKV7Config"]

    num_layers = 1 + max(
        int(match.group(1))
        for key in state
        if (match := re.fullmatch(r"blocks\.(\d+)\.ln1\.weight", key))
    )
    vocab_size, hidden_size = state["emb.weight"].shape
    try:
        flavor, decay_rank, gate_rank, a_rank, v_rank = FLAVORS[num_layers, hidden_size]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported RWKV7 architecture: {num_layers} layers, width {hidden_size}"
        ) from exc
    context_match = re.search(r"-ctx(\d+)$", checkpoint.stem)
    if context_match is None:
        raise ValueError(
            f"Checkpoint filename does not declare a context length: {checkpoint.name}"
        )
    context_length = int(context_match.group(1))
    config = RWKV7Config(
        model_type="rwkv7_g1l",
        architectures=["RWKV7ForCausalLM"],
        norm_first=True,
        norm_bias=True,
        hidden_act="sqrelu",
        hidden_ratio=4,
        attn_mode="chunk",
        fuse_norm=True,
        fuse_cross_entropy=True,
        use_l2warp=True,
        hidden_size=hidden_size,
        num_heads=hidden_size // 64,
        num_hidden_layers=num_layers,
        intermediate_size=state["blocks.0.ffn.key.weight"].shape[0],
        head_dim=64,
        decay_low_rank_dim=decay_rank,
        gate_low_rank_dim=gate_rank,
        a_low_rank_dim=a_rank,
        v_low_rank_dim=v_rank,
        max_position_embeddings=context_length,
        vocab_size=vocab_size,
        dtype=next(iter(state.values())).dtype,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=[10060, 0],
        tie_word_embeddings=False,
    )
    config.auto_map = {
        "AutoConfig": "configuration_rwkv7.RWKV7Config",
        "AutoModel": "modeling_rwkv7.RWKV7Model",
        "AutoModelForCausalLM": "modeling_rwkv7.RWKV7ForCausalLM",
    }
    return config, flavor, context_length


def convert_checkpoint(checkpoint: Path, output_dir: Path, reference_dir: Path) -> None:
    if list(output_dir.glob("model*.safetensors")):
        raise ValueError(f"Output already contains model weights: {output_dir}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(v, torch.Tensor) for v in state.values()
    ):
        raise ValueError(f"Expected a tensor state dict in {checkpoint}")
    config, flavor, context_length = make_config(state, checkpoint)
    expected_shapes = expected_hf_shapes(config)
    converted = {}
    for source_key, value in state.items():
        hf_key = source_key_to_hf(source_key)
        if hf_key is None:
            continue
        if hf_key not in expected_shapes:
            raise ValueError(f"No HF tensor expected for {source_key} -> {hf_key}")
        if hf_key in converted:
            raise ValueError(f"Multiple source tensors map to {hf_key}")
        expected_shape = expected_shapes[hf_key]
        if value.numel() != torch.Size(expected_shape).numel():
            raise ValueError(
                f"Size mismatch for {hf_key}: got {tuple(value.shape)}, expected {expected_shape}"
            )
        if value.ndim == 2 and "lora" in hf_key and hf_key.endswith("weight"):
            value = value.T
        converted[hf_key] = value.detach().reshape(expected_shape).contiguous()
    if converted.keys() != expected_shapes.keys():
        missing = sorted(expected_shapes.keys() - converted.keys())
        unexpected = sorted(converted.keys() - expected_shapes.keys())
        raise ValueError(
            f"Conversion mismatch: missing={missing}, unexpected={unexpected}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)
    package_assets(reference_dir, output_dir, context_length)
    write_modeling_wrapper(output_dir)
    shards = split_torch_state_dict_into_shards(converted, max_shard_size="5GB")
    for shard_name, tensor_names in shards.filename_to_tensors.items():
        shard_path = output_dir / shard_name
        save_file(
            {name: converted[name] for name in tensor_names},
            shard_path,
            metadata={"format": "pt"},
        )
        loaded = load_file(shard_path)
        for name, value in loaded.items():
            torch.testing.assert_close(value, converted[name], rtol=0, atol=0)
        del loaded
    if shards.is_sharded:
        index = {
            "metadata": shards.metadata,
            "weight_map": shards.tensor_to_filename,
        }
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )
    generation_config = {
        "bos_token_id": 0,
        "pad_token_id": 0,
        "eos_token_id": [10060, 0],
        "do_sample": False,
        "use_cache": True,
    }
    (output_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2) + "\n"
    )
    print(
        f"Converted {checkpoint.name}: {len(converted)} tensors, flavor {flavor}, "
        f"context {context_length} -> {output_dir}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="A G1l .pth checkpoint or a directory of them"
    )
    parser.add_argument(
        "output_dir", type=Path, help="HF output directory, or root for several models"
    )
    parser.add_argument(
        "--reference",
        default=REFERENCE_REPO,
        help=f"Tokenizer/modeling reference repo or local directory (default: {REFERENCE_REPO})",
    )
    args = parser.parse_args()
    checkpoints = (
        sorted(args.input.glob("rwkv7-g1l-*.pth"))
        if args.input.is_dir()
        else [args.input]
    )
    if not checkpoints or any(not path.is_file() for path in checkpoints):
        raise ValueError(f"No complete RWKV7 G1l checkpoints found at {args.input}")
    reference_dir = download_reference_assets(args.reference)
    for checkpoint in checkpoints:
        output_dir = (
            args.output_dir
            if args.input.is_file()
            else args.output_dir / checkpoint.stem
        )
        convert_checkpoint(checkpoint, output_dir, reference_dir)


if __name__ == "__main__":
    main()
