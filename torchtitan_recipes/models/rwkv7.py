# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RWKV7 supervised-training recipes."""

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.rwkv7 import build_model_config
from torchtitan.models.rwkv7.tokenizer import RWKVTokenizer
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import c4_document_capacity


def rwkv7_0_1b(seq_len: int | None = None) -> Trainer.Config:
    parallelism = ParallelismConfig()
    model_config = build_model_config("0.1B", seq_len=seq_len, parallelism=parallelism)
    num_tokens = 4 * model_config.max_context_length
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./assets/hf/rwkv7-0.1B-g1",
        model=model_config,
        metrics=MetricsProcessor.Config(log_freq=1),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=600),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=num_tokens,
            steps=3000,
            disable_accelerator_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(num_tokens),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        parallelism=parallelism,
        precision=PrecisionConfig(dtype="float32", param_dtype="bfloat16"),
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )


def rwkv7_1_5b(seq_len: int | None = None) -> Trainer.Config:
    config = rwkv7_0_1b(seq_len)
    config.model = build_model_config(
        "1.5B", seq_len=seq_len, parallelism=config.parallelism
    )
    config.hf_assets_path = "/work/models/rwkv7-g1l/hf/rwkv7-g1l-1.5b-20261031-ctx34304"
    config.checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True,
        load_only=True,
    )
    config.tokenizer = RWKVTokenizer.Config()
    config.training.steps = 2
    return config
