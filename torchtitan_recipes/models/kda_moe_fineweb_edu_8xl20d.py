# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measured eight-L20D KDA MoE recipes for local FineWeb-Edu Parquet files."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    HuggingFaceStreamingSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.optim import AdamW
from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.experiments.kda_moe.mxfp8 import (
    apply_kda_moe_mxfp8,
    KDAGateMode,
    LMHeadMXFP8Mode,
)
from torchtitan.experiments.kda_moe.stability import (
    apply_kda_moe_bf16_fused,
    KDAGateClipConfig,
    KDAMoEStabilityTrainer,
)
from torchtitan.observability.metrics import (
    BaseLogger,
    SwanLabLogger,
    TensorBoardLogger,
)
from torchtitan.trainer import Trainer

from torchtitan_recipes.models import kda_moe


FINEWEB_EDU_PATH = Path("/open_data/valeria/text_datasets/fineweb-edu/sample/350BT")
FINEWEB_EDU_HELDOUT_SHARD = "016_00001.parquet"


def _is_not_none(sample) -> bool:
    return sample is not None


def _fineweb_edu_train_files(*, exclude_heldout: bool = False) -> str | list[str]:
    if not FINEWEB_EDU_PATH.is_dir():
        raise ValueError(f"FineWeb-Edu directory does not exist: {FINEWEB_EDU_PATH}")
    if not exclude_heldout:
        return str(FINEWEB_EDU_PATH / "*.parquet")
    files = sorted(
        str(p)
        for p in FINEWEB_EDU_PATH.glob("*.parquet")
        if p.name != FINEWEB_EDU_HELDOUT_SHARD
    )
    if not files:
        raise ValueError(f"No training Parquet shards found in {FINEWEB_EDU_PATH}")
    return files


def _fineweb_edu(
    *,
    optimizer: str = "adamw",
    seq_len: int = 2048,
    tokens_per_rank: int = 163_840,
    grad_accum: int = 1,
    loss_num_chunks: int = 8,
    recompute: bool | str = False,
    log_freq: int = 25,
    num_prefetch_microbatches: int = 16,
    fsdp_reshard_after_forward: Literal["default", "always", "never"] = "never",
    fsdp_defer_gradient_reduction: bool = False,
    steps: int = 10_000,
    checkpoint_interval: int = 100,
    keep_latest_k: int = 2,
    exclude_heldout_shard: bool = False,
    swanlab: bool = False,
) -> Trainer.Config:
    if optimizer not in {"adamw", "dmuon"}:
        raise ValueError(f"Unsupported optimizer: {optimizer}")
    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    suffix = "_dmuon" if optimizer == "dmuon" else ""
    recipe = getattr(kda_moe, f"kda_moe_s{suffix}")
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=8,
        fsdp_reshard_after_forward=fsdp_reshard_after_forward,
        fsdp_defer_gradient_reduction=fsdp_defer_gradient_reduction,
    )
    config = recipe(
        seq_len=seq_len,
        parallelism=parallelism,
        num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
        loss_num_chunks=loss_num_chunks,
        steps=steps,
    )
    config.training.num_tokens_per_train_step = tokens_per_rank * 8 * grad_accum
    dataset = SingleDatasetConfig(
        source=HuggingFaceStreamingSource.Config(
            path="parquet",
            split="train",
            load_dataset_kwargs={
                "data_files": _fineweb_edu_train_files(
                    exclude_heldout=exclude_heldout_shard
                ),
                "columns": ["text"],
            },
        ),
        processor=TextProcessor.Config(),
        post_filters=(_is_not_none,),
    )
    config.dataloader = replace(
        config.dataloader,
        dataset=ConcatThenSplitPackingConfig(dataset=dataset),
        shuffle=True,
        streaming_shuffle_buffer_size=1_000,
        num_prefetch_microbatches=num_prefetch_microbatches,
        use_multiprocess_prefetch=True,
    )
    config.metrics.log_freq = log_freq
    loggers: list[BaseLogger.Config] = [TensorBoardLogger.Config()]
    if swanlab:
        loggers.append(SwanLabLogger.Config())
    config.metrics.loggers = loggers
    config.debug.save_config_file = "resolved_config.json"
    if recompute == "selective":
        config.activation_remat = ActivationRematConfig(
            save_regions=["*"],
            recompute_regions=["*routed_experts.w13.*"],
        )
    elif not recompute:
        config.activation_remat = None
    if optimizer == "adamw":
        config.training.disable_accelerator_graphs = False
        config.optim.enable_accelerator_graph = True
        config.checkpointer = CheckpointManager.Config(
            interval=checkpoint_interval,
            keep_latest_k=keep_latest_k,
            initial_load_model_only=False,
            async_mode="async_with_pinned_mem",
        )
    return config


# Default 8xL20D AdamW recipe: 1.31M global batch, ~199.8K tok/s/GPU (~1.60M total).
kda_moe_s = partial(_fineweb_edu)
kda_moe_s_swanlab = partial(_fineweb_edu, swanlab=True)

# 1.05M global batch variant: ~192.6K tok/s/GPU (~1.54M total) with ~56 GiB headroom.
kda_moe_s_1m = partial(
    _fineweb_edu,
    tokens_per_rank=131_072,
    loss_num_chunks=4,
)
kda_moe_s_1m_swanlab = partial(
    _fineweb_edu,
    tokens_per_rank=131_072,
    loss_num_chunks=4,
    swanlab=True,
)

# Peak throughput 2.62M global batch variant: ~201.8K tok/s/GPU (~1.61M total).
kda_moe_s_max_tps = partial(
    _fineweb_edu,
    tokens_per_rank=163_840,
    grad_accum=2,
    loss_num_chunks=8,
    fsdp_defer_gradient_reduction=True,
)
kda_moe_s_max_tps_swanlab = partial(
    _fineweb_edu,
    tokens_per_rank=163_840,
    grad_accum=2,
    loss_num_chunks=8,
    fsdp_defer_gradient_reduction=True,
    swanlab=True,
)

kda_moe_s_dmuon = partial(
    _fineweb_edu,
    optimizer="dmuon",
    tokens_per_rank=65_536,
    loss_num_chunks=16,
    log_freq=1,
    num_prefetch_microbatches=4,
    fsdp_reshard_after_forward="default",
)
kda_moe_s_dmuon_swanlab = partial(
    _fineweb_edu,
    optimizer="dmuon",
    tokens_per_rank=65_536,
    loss_num_chunks=16,
    log_freq=1,
    num_prefetch_microbatches=4,
    fsdp_reshard_after_forward="default",
    swanlab=True,
)


kda_moe_s_adamw_160k_noremat = partial(
    _fineweb_edu,
    steps=50,
    checkpoint_interval=100,
)
kda_moe_s_adamw_128k_noremat = partial(
    _fineweb_edu,
    tokens_per_rank=131_072,
    loss_num_chunks=4,
    steps=50,
    checkpoint_interval=100,
)
kda_moe_s_adamw_160k_ga2 = partial(
    _fineweb_edu,
    tokens_per_rank=163_840,
    grad_accum=2,
    loss_num_chunks=8,
    fsdp_defer_gradient_reduction=True,
    steps=50,
    checkpoint_interval=100,
)


def kda_moe_s_checkpoint_validation() -> Trainer.Config:
    return _fineweb_edu(
        tokens_per_rank=163_840,
        loss_num_chunks=8,
        log_freq=10,
        steps=20,
        checkpoint_interval=10,
    )


def _fineweb_edu_mxfp8(
    *,
    lm_head_mode: LMHeadMXFP8Mode = "wgrad_only",
    use_warpdrive_kda: bool = True,
    fp32_master_weights: bool = True,
    routed_moe_mxfp8: bool = False,
    **kwargs,
) -> Trainer.Config:
    config = _fineweb_edu(**kwargs)
    return apply_kda_moe_mxfp8(
        config,
        lm_head_mode=lm_head_mode,
        use_warpdrive_kda=use_warpdrive_kda,
        fp32_master_weights=fp32_master_weights,
        routed_moe_mxfp8=routed_moe_mxfp8,
    )


# Dense CuTeDSL MXFP8 + tcgen05 Warpdrive KDA + FP32 master weights / BF16 moments
# + wgrad_only LM head (BF16 fwd + BF16 DGRAD + fused online CE -> MXFP8 WGRAD)
# + algorithmic-preserving fusions (packed QKV, fused Shared-FFN SiTU-GLU->2D MXFP8,
# Quack prenorm residual, native MoE dispatcher).
kda_moe_s_mxfp8 = partial(_fineweb_edu_mxfp8)
kda_moe_s_mxfp8_swanlab = partial(_fineweb_edu_mxfp8, swanlab=True)

# Adds static-shape 128-padded fused MXFP8 Routed MoE (inherits wgrad_only LM head).
kda_moe_s_mxfp8_routed_moe = partial(_fineweb_edu_mxfp8, routed_moe_mxfp8=True)
kda_moe_s_mxfp8_routed_moe_swanlab = partial(
    _fineweb_edu_mxfp8, routed_moe_mxfp8=True, swanlab=True
)


def _fineweb_edu_16k_wsd_baseline(
    *,
    precision_mode: Literal["bf16_fused", "mxfp8", "mxfp8_routed_moe"] = "bf16_fused",
    gate_mode: KDAGateMode = "safe_gate",
    gate_clip: KDAGateClipConfig | None = None,
    seq_len: int = 16_384,
    tokens_per_rank: int = 163_840,
    steps: int = 40_000,
    lr: float = 1.5e-3,
    warmup_steps: int = 1_000,
    decay_ratio: float = 0.15,
    checkpoint_interval: int = 2_000,
    stability_diag_freq: int = 200,
    swanlab: bool = False,
) -> KDAMoEStabilityTrainer.Config:
    """Long-context (16K) WSD pretraining baseline for BF16 vs MXFP8 A/B.

    40,000 steps x 1,310,720 tokens/step = 52.43B tokens (~8.2h on 8x L20D for
    fused BF16 at ~222K tok/s/GPU, ~7.3h for MXFP8 at ~250K tok/s/GPU).
    Excludes 016_00001.parquet so held-out validation is strictly leak-free.
    Uses FP32 master weights + BF16 moments and logs low-precision / MoE / KDA
    stability diagnostics via KDAMoEStabilityTrainer outside CUDA graphs.
    """
    config = _fineweb_edu(
        seq_len=seq_len,
        tokens_per_rank=tokens_per_rank,
        grad_accum=1,
        loss_num_chunks=8,
        recompute=False,
        log_freq=25,
        num_prefetch_microbatches=16,
        fsdp_reshard_after_forward="never",
        steps=steps,
        checkpoint_interval=checkpoint_interval,
        keep_latest_k=3,
        exclude_heldout_shard=True,
        swanlab=swanlab,
    )
    opt_list = [
        replace(opt_cfg, lr=lr) if isinstance(opt_cfg, AdamW.Config) else opt_cfg
        for opt_cfg in config.optim.optimizer.optimizers
    ]
    config.optim = replace(
        config.optim,
        optimizer=replace(config.optim.optimizer, optimizers=opt_list),
        lr_scheduler=replace(
            config.optim.lr_scheduler,
            warmup_steps=warmup_steps,
            decay_ratio=decay_ratio,
            decay_type="sqrt",
            min_lr_factor=0.0,
        ),
    )
    gate_sat_thresh = gate_clip.trigger_thresh if gate_clip is not None else None
    if precision_mode == "bf16_fused":
        config = apply_kda_moe_bf16_fused(
            config,
            fp32_master_weights=True,
            gate_mode=gate_mode,
            gate_sat_thresh=gate_sat_thresh,
        )
    elif precision_mode == "mxfp8":
        config = apply_kda_moe_mxfp8(
            config,
            fp32_master_weights=True,
            gate_mode=gate_mode,
            gate_sat_thresh=gate_sat_thresh,
        )
    elif precision_mode == "mxfp8_routed_moe":
        config = apply_kda_moe_mxfp8(
            config,
            routed_moe_mxfp8=True,
            fp32_master_weights=True,
            gate_mode=gate_mode,
            gate_sat_thresh=gate_sat_thresh,
        )
    else:
        raise ValueError(f"Unsupported precision_mode: {precision_mode}")

    return derive(
        config,
        KDAMoEStabilityTrainer.Config,
        stability_diag_freq=stability_diag_freq,
        gate_clip=gate_clip,
    )


# 52.43B-token 16K-context WSD baselines (matched FP32 master weights / BF16 moments).
kda_moe_s_bf16_16k_baseline = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="bf16_fused"
)
kda_moe_s_bf16_16k_baseline_swanlab = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="bf16_fused", swanlab=True
)
kda_moe_s_mxfp8_16k_baseline = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="mxfp8"
)
kda_moe_s_mxfp8_16k_baseline_swanlab = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="mxfp8", swanlab=True
)
kda_moe_s_mxfp8_routed_moe_16k_baseline = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="mxfp8_routed_moe"
)
kda_moe_s_mxfp8_routed_moe_16k_baseline_swanlab = partial(
    _fineweb_edu_16k_wsd_baseline, precision_mode="mxfp8_routed_moe", swanlab=True
)

# Stabilized 16K MXFP8 dense + BF16 routed-MoE recipes with anchored KDA gate clipping.
kda_moe_s_mxfp8_16k_gate_clip = partial(
    _fineweb_edu_16k_wsd_baseline,
    precision_mode="mxfp8",
    gate_mode="safe_gate",
    gate_clip=KDAGateClipConfig(
        trigger_thresh=5.0, anchor_pivot=-4.0, a_log_split=0.5, min_gamma=0.25
    ),
)
kda_moe_s_mxfp8_16k_chunk_budget_clip = partial(
    _fineweb_edu_16k_wsd_baseline,
    precision_mode="mxfp8",
    gate_mode="causal_chunk_budget",
    gate_clip=KDAGateClipConfig(
        trigger_thresh=64.0, anchor_pivot=-4.0, a_log_split=0.5, min_gamma=0.25
    ),
)
