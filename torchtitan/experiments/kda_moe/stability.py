# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-BF16 Blackwell fusions and low-precision stability telemetry for KDA MoE."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from torchtitan.components.optim import AdamW
from torchtitan.config import derive, PrecisionConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.trainer import Trainer

from .kernels import GroupedKDA
from .mxfp8 import (
    FusedResidualKDAMoEBlock,
    GATE_MONITOR_RESET_VAL,
    KDAGateMode,
    NativeLocalTokenDispatcher,
    WARPDRIVE_CHUNK,
    WarpdriveGQAKDA,
)

logger = logging.getLogger(__name__)


def apply_kda_moe_bf16_fused(
    config: Any,
    *,
    use_warpdrive_kda: bool = True,
    use_fused_residual: bool = True,
    use_native_dispatcher: bool = True,
    fp32_master_weights: bool = True,
    gate_mode: KDAGateMode = "safe_gate",
    gate_sat_thresh: float | None = None,
):
    """Apply pure-BF16 Blackwell kernel fusions and FP32 master weights.

    Keeps all GEMMs in BF16 (algorithmically identical to the BF16 baseline)
    while enabling the same non-quantized fusions used by ``apply_kda_moe_mxfp8``
    so BF16 vs MXFP8 comparisons isolate quantization cleanly:
      - ``WarpdriveGQAKDA`` (tcgen05 + TMEM BF16 GQA-KDA recurrence)
      - ``FusedResidualKDAMoEBlock`` (Quack fused residual + ffn_norm)
      - ``NativeLocalTokenDispatcher`` (vectorized BF16x8 MoE permute/combine)
      - FP32 master weights + BF16 compute + FP32 reductions + BF16 AdamW moments
    """
    new_layers = []
    for layer_cfg in config.model.layers:
        attn_cfg = layer_cfg.attention
        if use_warpdrive_kda:
            inner_cfg = replace(
                attn_cfg.inner_attention,
                kernel=WarpdriveGQAKDA.Config(
                    lower_bound=attn_cfg.inner_attention.kernel.lower_bound,
                    gate_mode=gate_mode,
                    gate_sat_thresh=gate_sat_thresh,
                ),
            )
            attn_cfg = replace(attn_cfg, inner_attention=inner_cfg)

        moe_cfg = layer_cfg.feed_forward
        if use_native_dispatcher:
            experts_cfg = moe_cfg.routed_experts
            if type(experts_cfg.token_dispatcher) in (
                LocalTokenDispatcher.Config,
                AllToAllTokenDispatcher.Config,
            ):
                new_disp = derive(
                    experts_cfg.token_dispatcher,
                    NativeLocalTokenDispatcher.Config,
                )
                experts_cfg = replace(experts_cfg, token_dispatcher=new_disp)
                moe_cfg = replace(moe_cfg, routed_experts=experts_cfg)

        if use_fused_residual:
            new_layers.append(
                derive(
                    layer_cfg,
                    FusedResidualKDAMoEBlock.Config,
                    attention=attn_cfg,
                    feed_forward=moe_cfg,
                )
            )
        else:
            new_layers.append(
                replace(layer_cfg, attention=attn_cfg, feed_forward=moe_cfg)
            )

    new_model = replace(config.model, layers=new_layers)
    new_precision = config.precision
    new_optim = config.optim
    if fp32_master_weights:
        has_adamw = any(
            isinstance(opt_cfg, AdamW.Config)
            for opt_cfg in config.optim.optimizer.optimizers
        )
        if not has_adamw:
            raise ValueError(
                "fp32_master_weights=True requires AdamW; pass "
                "fp32_master_weights=False for non-AdamW optimizers."
            )
        new_precision = PrecisionConfig(
            dtype="float32",
            param_dtype="bfloat16",
            reduce_dtype="float32",
        )
        new_opt_list = [
            replace(opt_cfg, moment_dtype="bfloat16")
            if isinstance(opt_cfg, AdamW.Config)
            else opt_cfg
            for opt_cfg in config.optim.optimizer.optimizers
        ]
        new_optim = replace(
            config.optim,
            optimizer=replace(config.optim.optimizer, optimizers=new_opt_list),
        )

    return replace(
        config,
        model=new_model,
        precision=new_precision,
        optim=new_optim,
    )


def _to_local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _local_dim0_slice(param: torch.Tensor) -> tuple[int, int]:
    """Return (start, length) along logical dim 0 owned by this rank."""
    if not isinstance(param, DTensor):
        return 0, int(param.shape[0])
    local_shape, global_offset = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    return int(global_offset[0]), int(local_shape[0])


@dataclass(kw_only=True, slots=True)
class KDAGateClipConfig:
    """Post-step anchored per-channel QK-Clip controller for KDA decay gates.

    When per-channel gate pre-activations (safe_gate mode) or 16-token chunk
    cumulative decays (causal_chunk_budget mode) exceed ``trigger_thresh``,
    propagates an exact anchored contraction around the long-memory pivot
    ``anchor_pivot`` back into head-private ``(A_log, forget_b.weight, dt_bias)``
    while leaving shared ``forget_a.weight`` and cold long-memory channels untouched.
    """

    trigger_thresh: float | None = None
    """Trigger threshold s_tau (safe_gate default 4.0) or tau_chunk (causal_chunk_budget
    default 0.8 * 16 * |lower_bound| = 64.0)."""
    anchor_pivot: float = -4.0
    """Long-memory pivot s_0 (safe_gate) or z_0 (causal_chunk_budget), must be <= 0."""
    a_log_split: float = 0.5
    """Exponent lambda in [0, 1] for head-safe A_log absorption eta_h = (max_d gamma)^lambda."""
    min_gamma: float = 0.25
    """Minimum single-step contraction factor in (0, 1] to prevent step over-shock."""
    clip_every_n_steps: int = 1
    """Apply post-step contraction every N optimizer steps."""

    def __post_init__(self) -> None:
        if self.trigger_thresh is not None and self.trigger_thresh <= 0.0:
            raise ValueError(
                f"trigger_thresh must be positive, got {self.trigger_thresh}."
            )
        if self.anchor_pivot > 0.0:
            raise ValueError(
                f"anchor_pivot must be non-positive to preserve long memory, got {self.anchor_pivot}."
            )
        if not 0.0 <= self.a_log_split <= 1.0:
            raise ValueError(f"a_log_split must be in [0, 1], got {self.a_log_split}.")
        if not 0.0 < self.min_gamma <= 1.0:
            raise ValueError(f"min_gamma must be in (0, 1], got {self.min_gamma}.")
        if self.clip_every_n_steps < 1:
            raise ValueError(
                f"clip_every_n_steps must be >= 1, got {self.clip_every_n_steps}."
            )


@torch.no_grad()
def apply_kda_gate_clip_step(
    kda_modules: list[tuple[GroupedKDA, WarpdriveGQAKDA]],
    clip_cfg: KDAGateClipConfig,
    *,
    dp_group: dist.ProcessGroup | None = None,
    dp_shard_group: dist.ProcessGroup | None = None,
    collect_stats: bool = False,
) -> dict[str, torch.Tensor]:
    """Apply anchored per-channel QK-Clip across all KDA layers (vectorized, zero host sync).

    Uses a single batched [L, G, K] all-reduce for gate monitors, a single batched
    [L, G] all-reduce for sharded A_log, vectorized [L, G, K] contraction math,
    and fused ``torch._foreach_*`` in-place updates so steady-state step overhead
    stays negligible (<1 ms/step).
    """
    if not kda_modules:
        return {}

    smax_list: list[torch.Tensor] = []
    sat_list: list[torch.Tensor] = []
    for _attn, kernel in kda_modules:
        if (
            kernel._gate_monitor_smax_GK is None
            or kernel._gate_monitor_sat_count is None
        ):
            return {}
        smax_list.append(kernel._gate_monitor_smax_GK)
        sat_list.append(kernel._gate_monitor_sat_count)

    # 1. Single batched [L, G, K] all-reduce across DP ranks (48 KiB for S).
    smax_LGK = torch.stack(smax_list, dim=0)
    if dp_group is not None:
        dist.all_reduce(smax_LGK, op=dist.ReduceOp.MAX, group=dp_group)
    sat_L: torch.Tensor | None = None
    if collect_stats:
        sat_L = torch.cat(sat_list, dim=0)
        if dp_group is not None:
            dist.all_reduce(sat_L, op=dist.ReduceOp.SUM, group=dp_group)

    L, G, K = smax_LGK.shape
    dev = smax_LGK.device
    valid_LGK = smax_LGK > (GATE_MONITOR_RESET_VAL * 0.5)

    # 2. Single batched [L, G] gather of A_log (384 B for S) instead of L full_tensor() calls.
    a_log_LG = torch.zeros((L, G), dtype=torch.float32, device=dev)
    any_a_sharded = False
    a_slices: list[tuple[int, int, torch.Tensor]] = []
    for li, (attn, _kernel) in enumerate(kda_modules):
        a_param = attn.A_log
        a_start, a_len = _local_dim0_slice(a_param)
        a_local = _to_local(a_param.detach())
        a_slices.append((a_start, a_len, a_local))
        if isinstance(a_param, DTensor) and a_len < G:
            any_a_sharded = True
        if a_len > 0:
            a_log_LG[li, a_start : a_start + a_len] = a_local.float()
    if any_a_sharded:
        gather_group = dp_shard_group if dp_shard_group is not None else dp_group
        if gather_group is not None:
            dist.all_reduce(a_log_LG, op=dist.ReduceOp.SUM, group=gather_group)

    # 3. Vectorized [L, G, K] anchored contraction math across all layers at once.
    s0 = float(clip_cfg.anchor_pivot)
    lam = float(clip_cfg.a_log_split)
    min_g = float(clip_cfg.min_gamma)
    sp_z0 = math.log1p(math.exp(s0)) if s0 < 20.0 else s0

    amp_LG1 = a_log_LG.exp().unsqueeze(-1)
    first_kernel = kda_modules[0][1]
    is_chunk_budget = first_kernel.gate_mode == "causal_chunk_budget"
    tau = (
        float(clip_cfg.trigger_thresh)
        if clip_cfg.trigger_thresh is not None
        else float(first_kernel.gate_sat_thresh)
    )

    if is_chunk_budget:
        eps_LG1 = torch.clamp(WARPDRIVE_CHUNK * amp_LG1 * sp_z0, max=0.5 * tau)
        denom_LGK = torch.clamp(smax_LGK.clamp(min=tau) - eps_LG1, min=1e-6)
        raw_gamma_LGK = (tau - eps_LG1) / denom_LGK
    else:
        denom_LGK = torch.clamp(smax_LGK.clamp(min=tau) - s0, min=1e-6)
        raw_gamma_LGK = (tau - s0) / denom_LGK

    gamma_LGK = torch.where(
        valid_LGK & (smax_LGK > tau),
        raw_gamma_LGK.clamp(min=min_g, max=1.0),
        torch.ones_like(raw_gamma_LGK),
    )

    # Head-safe absorption: eta_LG = (max_d gamma)^lambda <= 1 (never amplifies cold channels).
    gamma_head_LG = gamma_LGK.amax(dim=-1)
    eta_LG = gamma_head_LG.pow(lam) if lam > 0.0 else torch.ones_like(gamma_head_LG)
    eta_log_LG = eta_LG.log()
    gamma_tilde_LGK = gamma_LGK / eta_LG.unsqueeze(-1)

    if is_chunk_budget:
        bias_shift_LGK = (1.0 - gamma_tilde_LGK) * s0
    else:
        bias_shift_LGK = ((1.0 - gamma_LGK) / eta_LG.unsqueeze(-1)) * (s0 / amp_LG1)

    # 4. Batched in-place parameter updates via torch._foreach_* (minimal kernel launches).
    a_targets: list[torch.Tensor] = []
    a_deltas: list[torch.Tensor] = []
    fb_targets: list[torch.Tensor] = []
    fb_scales: list[torch.Tensor] = []
    dt_targets: list[torch.Tensor] = []
    dt_scales: list[torch.Tensor] = []
    dt_shifts: list[torch.Tensor] = []

    gamma_tilde_L_GK = gamma_tilde_LGK.reshape(L, G * K)
    bias_shift_L_GK = bias_shift_LGK.reshape(L, G * K)

    for li, (attn, _kernel) in enumerate(kda_modules):
        a_start, a_len, a_local = a_slices[li]
        if a_len > 0:
            a_targets.append(a_local)
            a_deltas.append(eta_log_LG[li, a_start : a_start + a_len].to(a_local.dtype))

        fb_param = attn.forget_b.weight
        fb_start, fb_len = _local_dim0_slice(fb_param)
        if fb_len > 0:
            fb_local = _to_local(fb_param.detach())
            fb_targets.append(fb_local)
            fb_scales.append(
                gamma_tilde_L_GK[li, fb_start : fb_start + fb_len]
                .unsqueeze(-1)
                .to(fb_local.dtype)
            )

        dt_param = attn.dt_bias
        dt_start, dt_len = _local_dim0_slice(dt_param)
        if dt_len > 0:
            dt_local = _to_local(dt_param.detach())
            dt_targets.append(dt_local)
            if dt_local.ndim == 2:
                dt_scales.append(
                    gamma_tilde_LGK[li, dt_start : dt_start + dt_len].to(dt_local.dtype)
                )
                dt_shifts.append(
                    bias_shift_LGK[li, dt_start : dt_start + dt_len].to(dt_local.dtype)
                )
            else:
                dt_scales.append(
                    gamma_tilde_L_GK[li, dt_start : dt_start + dt_len].to(
                        dt_local.dtype
                    )
                )
                dt_shifts.append(
                    bias_shift_L_GK[li, dt_start : dt_start + dt_len].to(dt_local.dtype)
                )

    if a_targets:
        torch._foreach_add_(a_targets, a_deltas)
    if fb_targets:
        torch._foreach_mul_(fb_targets, fb_scales)
    if dt_targets:
        torch._foreach_mul_(dt_targets, dt_scales)
        torch._foreach_add_(dt_targets, dt_shifts)

    # 5. Reset all layer monitors in fused launches.
    torch._foreach_zero_(smax_list)
    torch._foreach_add_(smax_list, GATE_MONITOR_RESET_VAL)
    torch._foreach_zero_(sat_list)

    if not collect_stats:
        return {}
    assert sat_L is not None
    finite_smax = torch.where(valid_LGK, smax_LGK, torch.zeros_like(smax_LGK))
    return {
        "smax_max": finite_smax.max(),
        "smax_p99": torch.quantile(finite_smax.reshape(-1), 0.99),
        "clip_frac": (gamma_LGK < 1.0).float().mean(),
        "clip_gamma_min": gamma_LGK.min(),
        "sat_count": sat_L.sum(),
    }


class KDAMoEStabilityTrainer(Trainer):
    """Trainer subclass logging low-precision & long-context stability metrics
    and optionally running post-step anchored KDA gate clipping.

    Diagnostic logging runs only on periodic steps outside captured CUDA graphs so
    steady-state step throughput is unaffected. Post-step KDA gate clipping runs
    purely on GPU tensors with zero host-device synchronization.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        stability_diag_freq: int = 200
        """Interval (in optimizer steps) for logging weight, optimizer, KDA, and
        MoE stability telemetry. Set to 0 to disable."""
        gate_clip: KDAGateClipConfig | None = None
        """Optional post-step anchored per-channel QK-Clip controller for KDA gates."""

        def __post_init__(self) -> None:
            if self.stability_diag_freq < 0:
                raise ValueError("stability_diag_freq must be non-negative.")
            Trainer.Config.__post_init__(self)

    def _collect_kda_modules(self) -> list[tuple[GroupedKDA, WarpdriveGQAKDA]]:
        cached = getattr(self, "_cached_kda_modules", None)
        if cached is not None:
            return cached
        modules: list[tuple[GroupedKDA, WarpdriveGQAKDA]] = []
        for model in self.engine.model_parts:
            for mod in model.modules():
                if isinstance(mod, GroupedKDA) and isinstance(
                    getattr(mod.inner_attention, "kernel", None), WarpdriveGQAKDA
                ):
                    modules.append((mod, mod.inner_attention.kernel))
        self._cached_kda_modules = modules
        return modules

    def train_step(self, data_iterator) -> None:
        super().train_step(data_iterator)
        assert isinstance(self.config, KDAMoEStabilityTrainer.Config)
        step = self.engine.num_completed_steps
        kda_modules = self._collect_kda_modules()
        clip_cfg = self.config.gate_clip
        clip_stats: dict[str, torch.Tensor] = {}

        freq = self.config.stability_diag_freq
        should_diag = freq > 0 and (step == 1 or step % freq == 0)

        if clip_cfg is not None and (step % clip_cfg.clip_every_n_steps == 0):
            pctx = self.engine.parallelism_context
            dp_group = pctx.get_mesh("dp").get_group() if pctx.dp_enabled else None
            dp_shard_mesh = (
                pctx.get_optional_mesh("dp_shard") if pctx.dp_shard > 1 else None
            )
            dp_shard_group = (
                dp_shard_mesh.get_group() if dp_shard_mesh is not None else None
            )
            clip_stats = apply_kda_gate_clip_step(
                kda_modules,
                clip_cfg,
                dp_group=dp_group,
                dp_shard_group=dp_shard_group,
                collect_stats=should_diag,
            )

        if should_diag:
            self._log_stability_diagnostics(step, kda_modules, clip_stats)
        elif clip_cfg is None and kda_modules:
            smax_list = [
                k._gate_monitor_smax_GK
                for _attn, k in kda_modules
                if k._gate_monitor_smax_GK is not None
            ]
            sat_list = [
                k._gate_monitor_sat_count
                for _attn, k in kda_modules
                if k._gate_monitor_sat_count is not None
            ]
            if smax_list:
                torch._foreach_zero_(smax_list)
                torch._foreach_add_(smax_list, GATE_MONITOR_RESET_VAL)
            if sat_list:
                torch._foreach_zero_(sat_list)

    @torch.no_grad()
    def _log_stability_diagnostics(
        self,
        step: int,
        kda_modules: list[tuple[GroupedKDA, WarpdriveGQAKDA]] | None = None,
        clip_stats: dict[str, torch.Tensor] | None = None,
    ) -> None:
        engine = self.engine
        device = engine.device
        pctx = engine.parallelism_context
        shard_mesh = pctx.get_optional_mesh("dp_shard") if pctx.dp_shard > 1 else None

        norm_sq: dict[str, torch.Tensor] = {
            "kda": torch.zeros((), dtype=torch.float64, device=device),
            "router": torch.zeros((), dtype=torch.float64, device=device),
            "routed_experts": torch.zeros((), dtype=torch.float64, device=device),
            "shared_experts": torch.zeros((), dtype=torch.float64, device=device),
            "lm_head_embed": torch.zeros((), dtype=torch.float64, device=device),
        }
        amax_map: dict[str, torch.Tensor] = {
            k: torch.zeros((), dtype=torch.float32, device=device) for k in norm_sq
        }

        shared_cos_sum = torch.zeros((), dtype=torch.float64, device=device)
        shared_cos_cnt = torch.zeros((), dtype=torch.float64, device=device)
        shared_cos_max = torch.tensor(-1.0, dtype=torch.float32, device=device)
        routed_cos_sum = torch.zeros((), dtype=torch.float64, device=device)
        routed_cos_cnt = torch.zeros((), dtype=torch.float64, device=device)
        routed_cos_max = torch.tensor(-1.0, dtype=torch.float32, device=device)

        a_log_min = torch.tensor(float("inf"), dtype=torch.float32, device=device)
        a_log_max = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
        a_log_sum = torch.zeros((), dtype=torch.float64, device=device)
        a_log_cnt = torch.zeros((), dtype=torch.float64, device=device)
        dt_bias_amax = torch.zeros((), dtype=torch.float32, device=device)

        bias_ranges: list[float] = []
        bias_stds: list[float] = []

        seen_ptrs: set[int] = set()
        for model in engine.model_parts:
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                local = _to_local(param.detach())
                ptr = local.data_ptr()
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)

                if ".attention." in name:
                    bucket = "kda"
                elif ".router." in name:
                    bucket = "router"
                elif ".routed_experts." in name:
                    bucket = "routed_experts"
                elif ".shared_experts." in name:
                    bucket = "shared_experts"
                elif "tok_embeddings" in name or "lm_head" in name:
                    bucket = "lm_head_embed"
                else:
                    bucket = None

                if local.numel() > 0:
                    lf = local.float()
                    if bucket is not None:
                        norm_sq[bucket] += lf.pow(2).sum(dtype=torch.float64)
                        amax_map[bucket] = torch.maximum(
                            amax_map[bucket], lf.abs().max()
                        )

                    # Track SiTU-GLU gate/up alignment cos(w1, w3) (Fishman et al. 2024).
                    if (
                        name.endswith("shared_experts.w13.weight")
                        and lf.ndim == 3
                        and lf.shape[0] == 2
                    ):
                        cos = F.cosine_similarity(lf[0], lf[1], dim=-1)
                        shared_cos_sum += cos.sum(dtype=torch.float64)
                        shared_cos_cnt += cos.numel()
                        shared_cos_max = torch.maximum(shared_cos_max, cos.max())
                    elif (
                        name.endswith("routed_experts.w13.weight")
                        and lf.ndim == 4
                        and lf.shape[1] == 2
                    ):
                        cos = F.cosine_similarity(lf[:, 0], lf[:, 1], dim=-1)
                        routed_cos_sum += cos.sum(dtype=torch.float64)
                        routed_cos_cnt += cos.numel()
                        routed_cos_max = torch.maximum(routed_cos_max, cos.max())
                    elif name.endswith(".attention.A_log"):
                        a_log_min = torch.minimum(a_log_min, lf.min())
                        a_log_max = torch.maximum(a_log_max, lf.max())
                        a_log_sum += lf.sum(dtype=torch.float64)
                        a_log_cnt += lf.numel()
                    elif name.endswith(".attention.dt_bias"):
                        dt_bias_amax = torch.maximum(dt_bias_amax, lf.abs().max())

            # MoE quantile bias buffers (replicated FP32 across ranks).
            for name, buf in model.named_buffers():
                if name.endswith("expert_bias_E") and buf.numel() > 0:
                    bf = _to_local(buf.detach()).float()
                    bias_ranges.append(float((bf.max() - bf.min()).item()))
                    bias_stds.append(float(bf.std().item()))

        # AdamW second-moment (exp_avg_sq) underflow check across owned shards.
        v_zero = torch.zeros((), dtype=torch.float64, device=device)
        v_lt_1e12 = torch.zeros((), dtype=torch.float64, device=device)
        v_total = torch.zeros((), dtype=torch.float64, device=device)
        v_min_pos = torch.tensor(float("inf"), dtype=torch.float32, device=device)
        for opt in engine.optim.optimizers:
            for state in opt.state.values():
                v = state.get("exp_avg_sq")
                if v is None:
                    continue
                vl = _to_local(v.detach())
                if vl.numel() == 0:
                    continue
                v_total += vl.numel()
                zero_mask = vl == 0
                v_zero += zero_mask.sum(dtype=torch.float64)
                v_lt_1e12 += (vl < 1e-12).sum(dtype=torch.float64)
                pos = vl[~zero_mask]
                if pos.numel() > 0:
                    v_min_pos = torch.minimum(v_min_pos, pos.float().min())

        def _sum(t: torch.Tensor) -> float:
            return (
                dist_utils.dist_sum(t, shard_mesh)
                if shard_mesh is not None
                else float(t.item())
            )

        def _max(t: torch.Tensor) -> float:
            return (
                dist_utils.dist_max(t, shard_mesh)
                if shard_mesh is not None
                else float(t.item())
            )

        def _min(t: torch.Tensor) -> float:
            if shard_mesh is not None:
                return -dist_utils.dist_max(-t, shard_mesh)
            return float(t.item())

        metrics: dict[str, Any] = {}
        for k in norm_sq:
            metrics[f"stability/weight_norm/{k}"] = math.sqrt(
                max(_sum(norm_sq[k]), 0.0)
            )
            metrics[f"stability/weight_amax/{k}"] = _max(amax_map[k])

        sc_cnt = _sum(shared_cos_cnt)
        if sc_cnt > 0:
            metrics["stability/situ_cos_align/shared_mean"] = (
                _sum(shared_cos_sum) / sc_cnt
            )
            metrics["stability/situ_cos_align/shared_max"] = _max(shared_cos_max)
        rc_cnt = _sum(routed_cos_cnt)
        if rc_cnt > 0:
            metrics["stability/situ_cos_align/routed_mean"] = (
                _sum(routed_cos_sum) / rc_cnt
            )
            metrics["stability/situ_cos_align/routed_max"] = _max(routed_cos_max)

        al_cnt = _sum(a_log_cnt)
        if al_cnt > 0:
            metrics["stability/kda/A_log_min"] = _min(a_log_min)
            metrics["stability/kda/A_log_max"] = _max(a_log_max)
            metrics["stability/kda/A_log_mean"] = _sum(a_log_sum) / al_cnt
            metrics["stability/kda/dt_bias_amax"] = _max(dt_bias_amax)

        if bias_ranges:
            metrics["stability/moe/bias_range_mean"] = sum(bias_ranges) / len(
                bias_ranges
            )
            metrics["stability/moe/bias_range_max"] = max(bias_ranges)
            metrics["stability/moe/bias_std_max"] = max(bias_stds)

        vt = _sum(v_total)
        if vt > 0:
            metrics["stability/optim/v_zero_pct"] = 100.0 * _sum(v_zero) / vt
            metrics["stability/optim/v_lt_1e12_pct"] = 100.0 * _sum(v_lt_1e12) / vt
            min_v = _min(v_min_pos)
            if math.isfinite(min_v):
                metrics["stability/optim/v_min_nonzero"] = min_v

        if clip_stats:
            metrics["stability/kda/gate_smax_max"] = float(
                clip_stats["smax_max"].item()
            )
            metrics["stability/kda/gate_smax_p99"] = float(
                clip_stats["smax_p99"].item()
            )
            metrics["stability/kda/gate_clip_frac"] = float(
                clip_stats["clip_frac"].item()
            )
            metrics["stability/kda/gate_clip_gamma_min"] = float(
                clip_stats["clip_gamma_min"].item()
            )
            metrics["stability/kda/gate_sat_count"] = float(
                clip_stats["sat_count"].item()
            )
        elif kda_modules:
            smax_vals = [
                k._gate_monitor_smax_GK
                for _a, k in kda_modules
                if k._gate_monitor_smax_GK is not None
            ]
            sat_vals = [
                k._gate_monitor_sat_count
                for _a, k in kda_modules
                if k._gate_monitor_sat_count is not None
            ]
            if smax_vals:
                smax_all = torch.stack(smax_vals, dim=0)
                sat_all = torch.cat(sat_vals, dim=0)
                if pctx.dp_enabled:
                    dp_grp = pctx.get_mesh("dp").get_group()
                    dist.all_reduce(smax_all, op=dist.ReduceOp.MAX, group=dp_grp)
                    dist.all_reduce(sat_all, op=dist.ReduceOp.SUM, group=dp_grp)
                valid = smax_all > (GATE_MONITOR_RESET_VAL * 0.5)
                if valid.any():
                    finite = smax_all[valid]
                    metrics["stability/kda/gate_smax_max"] = float(finite.max().item())
                    metrics["stability/kda/gate_smax_p99"] = float(
                        torch.quantile(finite, 0.99).item()
                    )
                    metrics["stability/kda/gate_sat_count"] = float(
                        sat_all.sum().item()
                    )
            for _a, k in kda_modules:
                k.reset_gate_monitors()

        for metric_logger in self.metrics_processor.loggers:
            metric_logger.log(metrics, step=step)
