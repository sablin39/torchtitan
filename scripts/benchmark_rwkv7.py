# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure fixed-shape RWKV7 training with real converted HF checkpoints.

Run with two GPUs, for example:
CUDA_VISIBLE_DEVICES=0,1 RWKV_BENCH_MODEL=1.5B RWKV_BENCH_TOKENS=65536 \
RWKV_BENCH_CHUNK=32 RWKV_BENCH_MODE=fsdp2 RWKV_BENCH_GRAPHS=1 \
torchrun --standalone --nproc_per_node=2 scripts/benchmark_rwkv7.py

The checkpoint root can be overridden with RWKV_BENCH_CHECKPOINT_ROOT. Results
are written below outputs/ unless RWKV_BENCH_OUTPUT specifies another JSON path.
The same packed C4 batch is deliberately reused for every measured optimizer
step; this is a fixed-shape throughput baseline, not a convergence benchmark.
"""

import json
import logging
import os
import statistics
import time
from pathlib import Path

import torch

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.rwkv7 import build_model_config
from torchtitan.trainer import Trainer
from torchtitan_recipes.models.rwkv7 import rwkv7_1_5b


class CompileCounter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if "begins to compile" in record.getMessage():
            self.count += 1


def benchmark() -> Trainer.Config:
    flavor = os.environ["RWKV_BENCH_MODEL"]
    tokens = int(os.environ["RWKV_BENCH_TOKENS"])
    chunk_size = int(os.environ.get("RWKV_BENCH_CHUNK", "32"))
    mode = os.environ.get("RWKV_BENCH_MODE", "fsdp2")
    dp_shard, dp_replicate = {
        "fsdp2": (2, 1),
        "fsdp2-resident": (2, 1),
        "ddp": (1, 2),
    }[mode]
    config = rwkv7_1_5b(seq_len=tokens)
    config.parallelism.data_parallel_shard_degree = dp_shard
    config.parallelism.data_parallel_replicate_degree = dp_replicate
    config.parallelism.fsdp_reshard_after_forward = (
        "never" if mode == "fsdp2-resident" else "default"
    )
    config.model = build_model_config(
        flavor, seq_len=tokens, parallelism=config.parallelism
    )
    for layer in config.model.layers:
        layer.attention.chunk_size = chunk_size
    config.model.local_compile.regions = []
    config.loss.loss_fn.global_vocab_size = (  # pyrefly: ignore [missing-attribute]
        decoder_vocab_size(config.model)
    )
    checkpoint_root = Path(
        os.environ.get("RWKV_BENCH_CHECKPOINT_ROOT", "/work/models/rwkv7-g1l/hf")
    )
    config.hf_assets_path = str(
        checkpoint_root / f"rwkv7-g1l-{flavor.lower()}-20261031-ctx34304"
    )
    config.checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True, load_only=True
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    config.training.num_tokens_per_train_step = tokens * dp_shard * dp_replicate
    config.training.disable_accelerator_graphs = (
        os.environ.get("RWKV_BENCH_GRAPHS", "1") != "1"
    )
    config.optim.lr_scheduler.warmup_steps = 1
    config.training.steps = int(os.environ.get("RWKV_BENCH_WARMUP", "3")) + int(
        os.environ.get("RWKV_BENCH_STEPS", "10")
    )
    config.metrics.log_freq = 1000
    config.metrics.disable_color_printing = True
    config.debug.spmd_typechecking = False
    config.dataloader.max_num_documents = 16
    default_output = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "rwkv7-two-gpu-baseline"
        / f"{flavor.lower()}-{mode}-t{tokens}-c{chunk_size}.json"
    )
    output = Path(os.environ.get("RWKV_BENCH_OUTPUT", default_output))
    config.dump_folder = str(output.with_suffix(""))
    return config


def benchmark_main() -> None:
    config = benchmark()
    trainer = config.build()
    if not trainer.engine.load_checkpoint():
        raise RuntimeError("The real HF checkpoint was not loaded")
    rank = int(os.environ.get("RANK", "0"))
    batch = next(iter(trainer.dataloader))
    boundaries = batch.positions == 0
    document_lengths = (
        torch.diff(
            boundaries.nonzero().flatten(),
            append=batch.positions.new_tensor([batch.positions.numel()]),
        )
        .cpu()
        .tolist()
    )
    counter = CompileCounter()
    logging.getLogger("tilelang.jit.kernel").addHandler(counter)
    warmup = int(os.environ.get("RWKV_BENCH_WARMUP", "3"))
    steps = int(os.environ.get("RWKV_BENCH_STEPS", "10"))
    try:
        for _ in range(warmup):
            iterator = trainer.microbatch_generator(iter([batch]))
            trainer.train_step(iterator)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        warmup_peak = torch.cuda.max_memory_reserved() / 2**30
        counter.count = 0
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(steps):
            iterator = trainer.microbatch_generator(iter([batch]))
            torch.cuda.synchronize()
            start = time.perf_counter()
            trainer.train_step(iterator)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
        median = statistics.median(timings)
        result = {
            "model": os.environ["RWKV_BENCH_MODEL"],
            "checkpoint": config.hf_assets_path,
            "mode": os.environ.get("RWKV_BENCH_MODE", "fsdp2"),
            "chunk_size": int(os.environ.get("RWKV_BENCH_CHUNK", "32")),
            "tokens_per_rank": config.training.num_tokens_per_microbatch_per_dp_rank,
            "global_tokens_per_step": config.training.num_tokens_per_train_step,
            "max_context_length": config.model.max_context_length,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "parameters": trainer.engine.model_param_count,
            "warmup_steps": warmup,
            "measured_steps": steps,
            "seconds": timings,
            "median_seconds": median,
            "min_seconds": min(timings),
            "max_seconds": max(timings),
            "tokens_per_second_per_gpu": (
                config.training.num_tokens_per_microbatch_per_dp_rank / median
            ),
            "tokens_per_second_cluster": (
                config.training.num_tokens_per_train_step / median
            ),
            "loss": float(trainer.engine.loss),
            "max_memory_gib": torch.cuda.max_memory_reserved() / 2**30,
            "warmup_memory_gib": warmup_peak,
            "timed_tilelang_compilations": counter.count,
            "precision": config.precision.dtype,
            "param_dtype": config.precision.param_dtype,
            "activation_checkpointing": config.activation_remat is not None,
            "data_loader": "C4, first packed batch reused for each measured step",
            "document_lengths": document_lengths,
            "measurement": (
                "host wall time with CUDA synchronization; includes preprocessing, "
                "forward, backward, gradient reduction, optimizer; excludes "
                "checkpoint loading, dataloader iteration, warmup and logging"
            ),
            "accelerator_graphs": not config.training.disable_accelerator_graphs,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
        }
        if rank == 0:
            print("RWKV_BENCH_JSON=" + json.dumps(result), flush=True)
            output = Path(
                os.environ.get("RWKV_BENCH_OUTPUT", config.dump_folder + ".json")
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        trainer.close()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    from torch.distributed.elastic.multiprocessing.errors import record

    record(benchmark_main)()
