# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Data-parallel MXFP8 KDA training with locally accumulated dMuon gradients."""

import logging
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import dmuon
import torch
import torch.distributed as dist
from dmuon.utils import iter_dedicated_states

from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.config import derive
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine

from .dmuon import DMuonKDAMoEModel, DMuonTrainer

logger = logging.getLogger(__name__)


class StreamedCrossEntropy(CrossEntropyLoss):
    """Compute the chunk's summed cross-entropy directly from BF16 logits."""

    @dataclass(kw_only=True, slots=True)
    class Config(CrossEntropyLoss.Config):
        def __post_init__(self):
            if self.z_loss_weight is not None:
                raise ValueError(
                    "Streamed KDA cross-entropy requires z_loss_weight=None."
                )

    def __call__(self, pred, labels, global_loss_token_counts=None, **kwargs):
        from quack.cross_entropy import cross_entropy

        if pred.shape[-1] != self.global_vocab_size:
            raise ValueError(
                "Streamed KDA cross-entropy requires the complete local vocabulary."
            )
        loss = cross_entropy(pred, labels, ignore_index=IGNORE_INDEX, reduction="sum")
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}


class OwnerBucketedDMuonModel(DMuonKDAMoEModel):
    """Publish one buffer per layer and dMuon owner during gradient accumulation."""

    _published_matrix_groups: set[object] | None = None
    mxfp8_flop_fraction: float

    @dataclass(kw_only=True, slots=True)
    class Config(DMuonKDAMoEModel.Config):
        def build_flops_estimator(self, model, *, seq_len, excluded_submodules=()):
            from torchtitan.quantization.mxfp8 import MXFP8Linear

            from .mxfp8_mlp import MXFP8SiTUFeedForward, MXFP8SiTURoutedExperts

            build = super(OwnerBucketedDMuonModel.Config, self).build_flops_estimator
            estimate = build(
                model, seq_len=seq_len, excluded_submodules=excluded_submodules
            )
            # The engine calls this on the complete model before dMuon assigns
            # owners. Its estimator already accounts for top-k routed experts.
            mx_modules = tuple(
                m
                for m in model.modules()
                if isinstance(
                    m, (MXFP8Linear, MXFP8SiTUFeedForward, MXFP8SiTURoutedExperts)
                )
            )
            other = build(
                model,
                seq_len=seq_len,
                excluded_submodules=(*excluded_submodules, *mx_modules),
            )
            token = {
                "positions": torch.tensor([[0]], device="cpu"),
                "padding_mask": torch.tensor([[False]], device="cpu"),
            }
            model.mxfp8_flop_fraction = 1.0 - other(token) / estimate(token)
            return estimate

    @contextmanager
    def reuse_owner_buckets(self):
        """Reuse weight publications while one optimizer update accumulates gradients."""
        self._published_matrix_groups = set()
        try:
            yield
        finally:
            # An optimizer update, state load or standalone forward can now occur.
            self._published_matrix_groups = None

    # TODO: Move owner bucketing into dMuon's matrix-group broadcast.
    # https://github.com/X-Square-Robot/dmuon/pull/22
    def _broadcast_owner_buckets(
        self, matrices, buckets, dp_group, global_owner_ranks, device
    ):
        if not buckets:
            views_by_owner = defaultdict(list)
            for tensor, offset, count, owner in matrices.broadcast_runs:
                views_by_owner[owner].append(tensor.narrow(0, offset, count))
            for owner, views in sorted(views_by_owner.items()):
                sizes = [view.numel() for view in views]
                buffer = views[0].new_empty(sum(sizes))
                buckets.append(
                    (
                        global_owner_ranks[owner],
                        buffer,
                        views,
                        list(buffer.split(sizes)),
                    )
                )
        published = self._published_matrix_groups
        rank = dist.get_rank()
        with torch.no_grad(), torch.autograd._unsafe_preserve_version_counter(
            tuple(matrices.packed_buffers.values())
        ):
            if published is None or matrices not in published:
                for owner, _, native, packed in buckets:
                    if owner == rank:
                        torch._foreach_copy_(packed, native)
                with dist._coalescing_manager(group=dp_group, device=device):
                    for owner, buffer, _, _ in buckets:
                        dist.broadcast(buffer, src=owner, group=dp_group)
                if published is not None:
                    published.add(matrices)
            # dMuon filled the local owner's native slices before this call.
            # Reshard freed the other native slices but retained the owner buckets.
            for owner, _, native, packed in buckets:
                if owner != rank:
                    torch._foreach_copy_(native, packed)

    def _apply_fsdp(self, **kwargs):
        super()._apply_fsdp(**kwargs)
        for state in iter_dedicated_states(self):
            matrices = state.group._matrix_params
            if matrices is not None:
                matrices.broadcast = partial(
                    self._broadcast_owner_buckets, matrices, []
                )


class AccumulatingDMuonEngine(TrainingEngine):
    def _forward_backward_body(
        self, microbatch_groups, global_loss_token_counts, **kwargs
    ):
        self._microbatches_remaining = len(microbatch_groups)
        (model,) = self.model_parts
        reuse = (
            model.reuse_owner_buckets()
            if isinstance(model, OwnerBucketedDMuonModel)
            else nullcontext()
        )
        with reuse:
            return super()._forward_backward_body(
                microbatch_groups, global_loss_token_counts, **kwargs
            )

    def _non_pp_forward_backward_microbatch(self, **kwargs):
        self._microbatches_remaining -= 1
        if self._microbatches_remaining == 0:
            return super()._non_pp_forward_backward_microbatch(**kwargs)
        with dmuon.no_sync(self.model_parts[0]):
            return super()._non_pp_forward_backward_microbatch(**kwargs)


class B300MixedPrecisionMetrics(MetricsProcessor):
    """Report B300 ideal compute time divided by measured training wall time."""

    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.gpu_peak_flops = None

    def log(
        self,
        step,
        global_avg_loss,
        global_max_loss,
        grad_norm,
        extra_metrics=None,
        *,
        num_flops
    ):
        assert self.model_parts
        fraction = self.model_parts[0].mxfp8_flop_fraction
        # B300 dense peaks. The non-MXFP8 remainder uses the BF16 reference,
        # including the recurrence term in the decoder's logical FLOP count.
        elapsed = perf_counter() - self.time_last_log
        flops_per_second = num_flops / (
            elapsed * self.parallelism_context.non_data_parallel_size
        )
        mixed = (
            100 * flops_per_second * (fraction / 4.5e15 + (1.0 - fraction) / 2.25e15)
        )
        metrics = dict(extra_metrics or {})
        metrics["mfu/b300_mixed_model(%)"] = mixed
        metrics["mfu/b300_bf16_equivalent(%)"] = 100 * flops_per_second / 2.25e15
        logger.info(
            "B300 mixed-model MFU %.2f%% (%.2f%% of logical FLOPs in MXFP8)",
            mixed,
            100 * fraction,
        )
        super().log(
            step,
            global_avg_loss,
            global_max_loss,
            grad_norm,
            metrics,
            num_flops=num_flops,
        )


class ThroughputDMuonTrainer(DMuonTrainer):
    engine_cls = AccumulatingDMuonEngine

    @dataclass(kw_only=True, slots=True)
    class Config(DMuonTrainer.Config):
        def __post_init__(self):
            DMuonTrainer.Config.__post_init__(self)
            if (
                self.parallelism.data_parallel_shard_degree < 2
                or self.parallelism.data_parallel_replicate_degree != 1
                or not self.parallelism.fsdp_defer_gradient_reduction
                or self.activation_remat is not None
            ):
                raise ValueError(
                    "KDA throughput requires at least two FSDP shards, deferred gradient "
                    "reduction, and disabled activation recomputation."
                )


def four_gpu_throughput(
    config: Trainer.Config, *, flavor: str
) -> ThroughputDMuonTrainer.Config:
    from torchtitan.config.transform import MXFP8LinearTransform

    assert isinstance(config, DMuonTrainer.Config)
    config.parallelism.fsdp_defer_gradient_reduction = True
    config.activation_remat = None
    config.model = MXFP8LinearTransform(
        fqns=[
            "attention.q_proj",
            "attention.k_proj",
            "attention.v_proj",
            "attention.forget_a",
            "attention.forget_b",
            "attention.output_gate",
            "attention.output_proj",
            "lm_head",
        ],
        linears_saving_inputs_for_backward_in_mxfp8=[
            # Q owns the one columnwise operand for all five input projections.
            "attention.q_proj",
            "attention.forget_b",
            "attention.output_proj",
            "lm_head",
        ],
    ).transform(config.model)

    from .local_attention import (
        JointInputProjectionKDA,
        JointMXFP8Linear,
        PackedShortConvKDA,
    )
    from .local_moe import OrderedLocalTokenDispatcher
    from .mxfp8_mlp import MXFP8SiTUFeedForward, MXFP8SiTURoutedExperts

    for layer in config.model.layers:
        routed = layer.feed_forward.routed_experts
        routed.token_dispatcher = derive(
            routed.token_dispatcher,
            OrderedLocalTokenDispatcher.Config,
            pad_multiple=128,
        )
        layer.feed_forward.routed_experts = derive(
            routed, MXFP8SiTURoutedExperts.Config
        )
        shared = layer.feed_forward.shared_experts
        shared.w13.inplace_wgrad_accum = False
        shared.w2.inplace_wgrad_accum = False
        layer.feed_forward.shared_experts = derive(shared, MXFP8SiTUFeedForward.Config)
        if flavor in ("S", "L"):
            layer.attention.inner_attention = derive(
                layer.attention.inner_attention, PackedShortConvKDA.Config
            )
        layer.attention = derive(
            layer.attention,
            JointInputProjectionKDA.Config,
            q_proj=derive(
                layer.attention.q_proj,
                JointMXFP8Linear.Config,
                inplace_wgrad_accum=False,
            ),
        )
    config.model = derive(config.model, OwnerBucketedDMuonModel.Config)
    config.metrics = derive(config.metrics, B300MixedPrecisionMetrics.Config)
    if flavor == "S":
        config.loss.loss_fn = derive(config.loss.loss_fn, StreamedCrossEntropy.Config)
    return derive(config, ThroughputDMuonTrainer.Config)
