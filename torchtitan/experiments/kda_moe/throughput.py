# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Four-rank KDA training with local accumulation of dedicated dMuon gradients."""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import dmuon
import torch
import torch.distributed as dist
from dmuon.utils import iter_dedicated_states

from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.config import derive
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine

from .dmuon import DMuonKDAMoEModel, DMuonTrainer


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


# TODO: Move owner bucketing into dMuon's matrix-group broadcast so the recipe
# can drop its private storage and collective calls. Upstream implementation:
# https://github.com/X-Square-Robot/dmuon/pull/22
def _broadcast_owner_buckets(matrices, buckets, dp_group, global_owner_ranks, device):
    if not buckets:
        views_by_owner = defaultdict(list)
        for tensor, offset, count, owner in matrices.broadcast_runs:
            views_by_owner[owner].append(tensor.narrow(0, offset, count))
        for owner, views in sorted(views_by_owner.items()):
            sizes = [view.numel() for view in views]
            buffer = views[0].new_empty(sum(sizes))
            buckets.append(
                (global_owner_ranks[owner], buffer, views, list(buffer.split(sizes)))
            )
    rank = dist.get_rank()
    # Pinned dMuon publishes new contents through the same packed parameter storage.
    with torch.no_grad(), torch.autograd._unsafe_preserve_version_counter(
        tuple(matrices.packed_buffers.values())
    ):
        for owner, _, native, packed in buckets:
            if owner == rank:
                torch._foreach_copy_(packed, native)
        with dist._coalescing_manager(group=dp_group, device=device):
            for owner, buffer, _, _ in buckets:
                dist.broadcast(buffer, src=owner, group=dp_group)
        for owner, _, native, packed in buckets:
            if owner != rank:
                torch._foreach_copy_(native, packed)


class OwnerBucketedDMuonModel(DMuonKDAMoEModel):
    """Broadcast one contiguous buffer per layer and dMuon owner on KDA-S."""

    @dataclass(kw_only=True, slots=True)
    class Config(DMuonKDAMoEModel.Config):
        pass

    def _apply_fsdp(self, **kwargs):
        super()._apply_fsdp(**kwargs)
        for state in iter_dedicated_states(self):
            matrices = state.group._matrix_params
            if matrices is not None:
                matrices.broadcast = partial(_broadcast_owner_buckets, matrices, [])


class AccumulatingDMuonEngine(TrainingEngine):
    def _forward_backward_body(
        self, microbatch_groups, global_loss_token_counts, **kwargs
    ):
        self._microbatches_remaining = len(microbatch_groups)
        return super()._forward_backward_body(
            microbatch_groups, global_loss_token_counts, **kwargs
        )

    def _non_pp_forward_backward_microbatch(self, **kwargs):
        self._microbatches_remaining -= 1
        if self._microbatches_remaining == 0:
            return super()._non_pp_forward_backward_microbatch(**kwargs)
        with dmuon.no_sync(self.model_parts[0]):
            return super()._non_pp_forward_backward_microbatch(**kwargs)


class ThroughputDMuonTrainer(DMuonTrainer):
    engine_cls = AccumulatingDMuonEngine

    @dataclass(kw_only=True, slots=True)
    class Config(DMuonTrainer.Config):
        def __post_init__(self):
            DMuonTrainer.Config.__post_init__(self)
            if (
                self.parallelism.data_parallel_shard_degree != 4
                or self.parallelism.data_parallel_replicate_degree != 1
                or not self.parallelism.fsdp_defer_gradient_reduction
                or self.activation_remat is not None
            ):
                raise ValueError(
                    "Four-GPU KDA throughput requires FSDP4, deferred gradient "
                    "reduction, and disabled activation recomputation."
                )


def four_gpu_throughput(
    config: Trainer.Config, *, flavor: str
) -> ThroughputDMuonTrainer.Config:
    from .local_attention import LocalQKVProjectionKDA, PackedShortConvKDA
    from .local_moe import FusedSiTUGLU, OrderedLocalTokenDispatcher

    assert isinstance(config, DMuonTrainer.Config)
    config.parallelism.fsdp_defer_gradient_reduction = True
    config.activation_remat = None
    for layer in config.model.layers:
        routed = layer.feed_forward.routed_experts
        routed.token_dispatcher = derive(
            routed.token_dispatcher, OrderedLocalTokenDispatcher.Config
        )
        routed.activation_fn = derive(routed.activation_fn, FusedSiTUGLU.Config)
        shared = layer.feed_forward.shared_experts
        shared.activation_fn = derive(shared.activation_fn, FusedSiTUGLU.Config)
        if flavor in ("S", "L"):
            layer.attention.inner_attention = derive(
                layer.attention.inner_attention, PackedShortConvKDA.Config
            )
        if flavor == "S":
            layer.attention = derive(layer.attention, LocalQKVProjectionKDA.Config)
    if flavor == "S":
        config.model = derive(config.model, OwnerBucketedDMuonModel.Config)
        config.loss.loss_fn = derive(config.loss.loss_fn, StreamedCrossEntropy.Config)
    return derive(config, ThroughputDMuonTrainer.Config)
