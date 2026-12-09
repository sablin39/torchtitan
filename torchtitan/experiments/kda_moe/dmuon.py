# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-head and per-expert dMuon training for the pure KDA decoder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Self

import dmuon
import torch
from torch import nn
from torch.distributed.tensor import DTensor

from torchtitan.components.optim import BaseOptimizer, GradientClipper, Optim
from torchtitan.components.optim.optimizer import OptimizersContainer
from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.trainer import Trainer

from .model import KDAMoEModel


class DMuonKDAMoEModel(KDAMoEModel):
    @dataclass(kw_only=True, slots=True)
    class Config(KDAMoEModel.Config):
        pass

    _parallelize_after_init: Callable[[], Self] | None = None

    def matrix_layouts(self) -> dict[str, dmuon.MatrixLayout]:
        """Return the logical Muon matrices for each dedicated parameter."""
        layouts = {}
        for layer_id, layer in self.layers.items():
            attention = layer.attention
            assert isinstance(attention, KDA)
            for name, parameter in layer.named_parameters():
                if not parameter.requires_grad:
                    continue
                fqn = f"layers.{layer_id}.{name}"
                if name.endswith(
                    (
                        "q_proj.weight",
                        "k_proj.weight",
                        "v_proj.weight",
                        "forget_b.weight",
                        "output_gate.weight",
                    )
                ):
                    num_proj_heads = parameter.shape[0] // attention.head_dim
                    layouts[fqn] = dmuon.MatrixLayout.view(
                        num_proj_heads, attention.head_dim, parameter.shape[-1]
                    )
                elif name.endswith(
                    (
                        "routed_experts.w13.weight",
                        "routed_experts.w2.weight",
                        "shared_experts.w13.weight",
                    )
                ):
                    layouts[fqn] = dmuon.MatrixLayout.view(*parameter.shape)
                elif name.endswith(
                    (
                        "forget_a.weight",
                        "output_proj.weight",
                        "router.gate.weight",
                        "shared_experts.w2.weight",
                    )
                ):
                    layouts[fqn] = dmuon.MatrixLayout.whole()
        return layouts

    def parallelize(self, **kwargs) -> Self:
        # dMuon partitions initialized matrices. The engine materializes a meta
        # model after calling parallelize, so defer sharding until that point.
        if next(self.parameters()).is_meta:
            self._parallelize_after_init = partial(super().parallelize, **kwargs)
            return self
        return super().parallelize(**kwargs)

    def init_states(self, *, buffer_device: torch.device | None = None) -> None:
        super().init_states(buffer_device=buffer_device)
        if self._parallelize_after_init is not None:
            self._parallelize_after_init()
            self._parallelize_after_init = None

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        layouts = self.matrix_layouts()
        dmuon.dedicate_params(
            self,
            parallelism_context.get_mesh("dp_shard"),
            replicate_mesh=parallelism_context.get_optional_mesh("dp_replicate"),
            predicate=lambda name, parameter: name in layouts,
            param_policy_fn=lambda name, parameter: dmuon.DMuonParamPolicy(
                route="muon",
                matrix_layout=layouts[name],
                param_dtype=torch.bfloat16,
                grad_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                master_dtype=torch.bfloat16,
                optim_dtype=torch.bfloat16,
            ),
            hook_boundary_predicate=lambda module: isinstance(module, TransformerBlock),
            reshard_after_forward=False,
        )
        super()._apply_fsdp(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
        )


class DMuon(dmuon.Muon, BaseOptimizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 2e-3
        momentum: float = 0.95
        weight_decay: float = 0.1
        adamw_lr: float = 4e-4
        adamw_betas: tuple[float, float] = (0.9, 0.95)
        adamw_weight_decay: float = 0.1
        adamw_eps: float = 1e-15

    def __init__(
        self, config: Config, *, model: nn.Module, params: list[nn.Parameter]
    ) -> None:
        coefficients = [[3.4445, -4.7750, 2.0315]] * 8 + [[2.0, -1.5, 0.5]] * 2
        super().__init__(
            model,
            param_groups=[{"params": params}],
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            adamw_lr=config.adamw_lr,
            adamw_betas=config.adamw_betas,
            adamw_weight_decay=config.adamw_weight_decay,
            adamw_eps=config.adamw_eps,
            ns_steps=len(coefficients),
            ns_backend=dmuon.NewtonSchulz("direct", coefficients=coefficients),
            first_step_progress_log=False,
        )


class DMuonContainer(OptimizersContainer):
    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        enable_accelerator_graph: bool = False,
    ) -> None:
        if enable_accelerator_graph:
            raise ValueError(
                "KDA dMuon requires optim.enable_accelerator_graph=False "
                "because backward records the optimizer's reduction events."
            )
        if (
            len(model_parts) != 1
            or len(config.optimizers) != 1
            or not isinstance(config.optimizers[0], DMuon.Config)
        ):
            raise ValueError(
                "KDA dMuon requires one model part and one DMuon optimizer."
            )
        self.model_parts = model_parts
        (model,) = model_parts
        (optimizer_config,) = config.optimizers
        group = self._build_param_group(model, optimizer_config, set())
        self._validate_params(group["params"])
        self.optimizers = [optimizer_config.build(model=model, params=group["params"])]
        self._post_init(group["params"])


class DMuonGradientClipper(GradientClipper):
    def __init__(self, config: GradientClipper.Config, *, optimizer: DMuon) -> None:
        super().__init__(config)
        self.optimizer = optimizer

    def clip_grad_norm_(
        self,
        parameters: list[nn.Parameter],
        max_norm: float | int,
        *,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        fsdp_grads = [
            parameter.grad.to_local()
            for parameter in parameters
            if isinstance(parameter.grad, DTensor)
        ]
        replicas = parallelism_context.get_optional_mesh("dp_replicate")
        count_fsdp_shards = replicas is None or replicas.get_local_rank() == 0
        dp_degree = parallelism_context.dp_shard * parallelism_context.dp_replicate

        def clip_model_grads(context):
            owned_grads = [entry.grad for entry in context.entries]
            # The loss already divides by the global token count. FSDP sums
            # gradients, while dMuon averages them across the DP ranks.
            if owned_grads and dp_degree > 1:
                torch._foreach_mul_(owned_grads, dp_degree)
            # Each owned matrix contributes once. FSDP shards are identical
            # across the replicate axis and contribute on its first rank.
            grads = owned_grads + fsdp_grads
            counted = grads if count_fsdp_shards else owned_grads
            if counted:
                norms = torch._foreach_norm(counted, 2, dtype=torch.float32)
                norm_sq = torch.stack(norms).square().sum()
            else:
                norm_sq = torch.zeros((), device=parameters[0].device)
            if dp_degree > 1:
                torch.distributed.all_reduce(
                    norm_sq, group=parallelism_context.get_mesh("dp").get_group()
                )
            norm = norm_sq.sqrt()
            coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
            if grads:
                torch._foreach_mul_(grads, coef)
            finite = norm.isfinite()
            return dmuon.MuonGradClipStats(
                total_norm=norm,
                max_norm=max_norm,
                norm_type=2.0,
                clip_coef=coef,
                clipped=finite & (coef < 1),
                param_count=len(counted),
                found_inf=~finite,
            )

        return self.optimizer.clip_grad_norm_(
            max_norm, strategy=clip_model_grads
        ).total_norm


class DMuonOptim(Optim):
    @dataclass(kw_only=True, slots=True)
    class Config(Optim.Config):
        optimizer: DMuonContainer.Config  # pyrefly: ignore [bad-override]

    def __init__(self, config: Config, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        (optimizer,) = self.optimizers
        assert isinstance(optimizer, DMuon)
        self.gradient_clipper = DMuonGradientClipper(
            config.gradient_clipper, optimizer=optimizer
        )


class DMuonTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        model: DMuonKDAMoEModel.Config  # pyrefly: ignore [bad-override]
        optim: DMuonOptim.Config  # pyrefly: ignore [bad-override]

        def __post_init__(self) -> None:
            if (
                not self.training.disable_accelerator_graphs
                or self.optim.enable_accelerator_graph
            ):
                raise ValueError(
                    "KDA dMuon uses its own Newton-Schulz graphs and requires "
                    "training.disable_accelerator_graphs=True and "
                    "optim.enable_accelerator_graph=False."
                )
            if self.precision.dtype != "bfloat16":
                raise ValueError("KDA dMuon requires full-BF16 precision.")
            if self.debug.spmd_typechecking:
                raise ValueError(
                    "dMuon communication buffers do not carry SPMD type annotations. "
                    "KDA dMuon requires debug.spmd_typechecking=False."
                )
            p = self.parallelism
            if any(
                degree != 1
                for degree in (
                    p.tensor_parallel_degree,
                    p.expert_parallel_degree,
                    p.pipeline_parallel_degree,
                    p.context_parallel_degree,
                )
            ):
                raise ValueError("KDA dMuon requires TP=EP=PP=CP=1.")
            if p.fsdp_enable_cpu_offloading:
                raise ValueError("KDA dMuon requires device-resident optimizer state.")
            if self.checkpointer is not None:
                raise ValueError(
                    "KDA dMuon checkpointing requires serialization of dedicated matrices."
                )
            if self.parallelism.fsdp_defer_gradient_reduction:
                raise ValueError(
                    "KDA dMuon requires an accumulation trainer that disables "
                    "reduction for dedicated matrices as well as FSDP."
                )
            Trainer.Config.__post_init__(self)
