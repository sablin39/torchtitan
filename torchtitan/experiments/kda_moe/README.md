# Pure KDA MoE

This experiment combines KDA layers from Kimi K3 with the MobileMoE geometry
from [arXiv:2605.27358](https://arxiv.org/html/2605.27358). Every block is an
ordinary pre-norm residual block containing KDA followed by MoE. The model has
no MLA, vision encoder, LatentMoE, dense FFN-only layer, or K3 attention
residuals.

## Architecture

| Flavor | Model dim | Layers | Query / KV heads | Vocabulary | Experts / top-k | Expert hidden | Shared hidden | Non-embedding (body) total / active | Total / active parameters |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `debugmodel` | 256 | 3 | 4 / 2 | 2,048 | 8 / 2 | 128 | 512 | - | - |
| `S` | 1,024 | 24 | 8 / 4 | 163,840 | 64 / 4 | 256 | 1,280 | 1.410B / 277.2M (19.66%) | 1.577B / 445.0M (28.21%) |
| `M` | 1,536 | 30 | 12 / 6 | 163,840 | 64 / 4 | 256 | 1,536 | 2.773B / 649.6M (23.43%) | 3.025B / 901.2M (29.80%) |
| `L` | 2,048 | 36 | 16 / 8 | 163,840 | 64 / 4 | 256 | 1,536 | 4.588B / 1.190B (25.95%) | 4.923B / 1.526B (30.99%) |

Each S/M/L flavor matches the baseline non-embedding (body) active parameter
budget (and stays within +-20% of baseline non-embedding total parameters) while
stacking deeper `24 / 30 / 36` residual layers on 256-aligned SM100 2-SM
`tcgen05` (`cta_group::2`) shapes (`D = 1024 / 1536 / 2048`, `expert_hidden_dim
= 256`, `shared_expert_hidden_dim = 1280 / 1536 / 1536`), power-of-two `64`
routed experts with `top_k = 4` (divisible by `EP = 8` and
`MXFP8GroupedLinear` scale blocks), and uniform `2:1` state-shared GQA KDA
(`num_kv_heads = n_heads // 2`, sustaining 2 CTAs/SM in `NativeWYKDA` and
512-aligned packed `ShortConv` channels across all three scales).

`GroupedKDA` uses head width 128 and convolution width 4. Query projections and
output gates use `n_heads`, while key/value projections, `forget_b`, `beta`,
`A_log`, `dt_bias`, and the `[128, 128]` recurrent delta state are shared across
`G = n_heads // num_kv_heads = 2` query heads across S, M, and L. K3's
RMSNorm, SiTU-GLU (`beta=4`, `linear_beta=25`), initialization, tied
embeddings, and 163,840-token vocabulary are retained. Every routed MoE uses
K3's quantile-balanced sigmoid router with normalized top-k scores, scale 1,
1,000 bins, and a persistent quantile bias. There is no sign-based balance
coefficient.

Use `torchtitan.experiments.kda_moe.build_model_config(flavor,
parallelism=..., seq_len=...)`. The default document segment length is 2,048;
the supported maximum follows K3 at 262,144. TP must divide both `num_heads`
and `num_kv_heads` as well as the shared expert width; EP must divide the
expert count. The model registers the quantile balancing optimizer pre-hook.

Training uses K3's full-BF16 `PrecisionConfig(dtype="bfloat16")`: BF16
parameters, gradients, and optimizer states, with FP32 reductions and logits.
Optimizer defaults follow the paper: AdamW betas 0.9/0.95, epsilon 1e-15,
weight decay 0.1, learning rate 4e-4, 8,000 warmup steps, cosine decay, and
minimum LR ratio 0.1.

## Native Blackwell kernels and tokenizer setup

On SM100/SM103 GPUs, `torchtitan/experiments/kda_moe/kernels.py` builds and
loads native C++/CUDA/CUTLASS kernels under `csrc/` via `tvm_ffi` (`tirx`) on
the active PyTorch stream without requiring `cudnn-frontend`:

- `NativeWYKDA` (`csrc/kda_wy_gqa.cu`): single-pass warp-specialized Chunked WY
  state-shared GQA-KDA recurrence (`H_kv` recurrent `[128, 128]` states shared
  across `G = n_heads // num_kv_heads` query heads via dual GEMM, built-in Q/K
  L2 norm, beta sigmoid, bounded gate, odd ragged document offsets, and empty
  document slots).
- `GroupedInnerKDA` (`csrc/short_conv_and_norm.cu`): dispatches 512-aligned
  packed `W=4` `ShortConv + SiLU` to Attention Gym's TMA kernel and unaligned
  channel widths to a single-pass `BF16x4` register-pipeline varlen kernel.
- `NativeGatedRMSNorm` & `NativeSiTUGLU` (`csrc/short_conv_and_norm.cu`):
  vectorized `BF16x8` sigmoid-gated RMSNorm (persistent single-launch backward)
  and PTX MUFU split-half `SiTUGLU` safe on ragged routed-expert token counts.
- `NativeDenseFeedForward` (`csrc/ffn_dual_situ.cu`): CUTLASS SM100 2-SM
  cooperative `tcgen05` `W2_DGRAD + dSiTUGLU` custom TMA epilogue eliminating
  the `[T, Fs]` `dh` HBM round-trip on shared experts.
- `NativeQuantileBalancedTopKRouter` + `StackedHiMidLoLinear`
  (`csrc/quantile_router.cu`): single warp-register kernel fusing sigmoid,
  biased `Top-(k+1)` selection, `route_norm`, `routing_map_TE`, SMEM
  `tokens_per_expert_E`, and 1,000-bin quantile histograms, paired with a
  stacked single-GEMM `[P*E, T] @ [T, D]` `HiMidLoLinear` narrow `wgrad`.
- MXFP8 & Warpdrive Blackwell fusions (`csrc/mxfp8_common.cuh`,
  `csrc/mxfp8_ce.cu`, `csrc/mxfp8_epilogues.cu`, `csrc/moe_dispatch.cu`,
  orchestrated by `mxfp8/`: `linear.py`, `lm_head.py`, `ffn_moe.py`, `kda.py`,
  `warpdrive_kda.py`, plus the self-contained `kda_fused/` package:
  `prefill.py`, `recompute.py`, `bprop.py`, `driver.py`, `csrc/kda_fused_ops.cu`):
  hardware TMA 2D online-CE -> MXFP8 LM head (`wgrad_only`), fused
  `GatedRMSNorm -> 2D MXFP8` and single-pass dual-output `SiTU-GLU -> 2D MXFP8`,
  token-centric `BF16x8` MoE permute/combine with fused residual/shared-expert
  additions, and model-local tcgen05+TMEM GQA-KDA recurrence with zero-copy
  packed-QKV prep/post.

The official K3 assets provide a slow TikToken tokenizer rather than the
`tokenizer.json` required by TorchTitan. The converted tokenizer and source
files are already installed in `assets/hf/Kimi-K3`; no model weights were
downloaded. Conversion matched the official tokenizer on 105 strings/documents,
including 100 FineWeb documents.

To regenerate it, download only the tokenizer sources and convert them:

```bash
python scripts/download_hf_assets.py \
  --repo_id moonshotai/Kimi-K3 \
  --local_dir outputs/kda-moe-tokenizer-source \
  --additional_patterns tokenizer_config.json tiktoken.model tokenization_kimi.py encoding_k3.py

python -m torchtitan.experiments.kda_moe.prepare_tokenizer \
  --source-dir outputs/kda-moe-tokenizer-source/Kimi-K3 \
  --output-dir assets/hf/Kimi-K3
```

The converter refuses to overwrite an existing destination. It validates five
strings in a temporary directory, prints the result, and publishes the
converted files only after validation succeeds.

## Training

`torchtitan_recipes/models/kda_moe.py` provides S/M/L recipes using C4 and
`assets/hf/Kimi-K3`, plus a debug recipe using bundled C4 test data and its
tokenizer. The default is 32,768 tokens per rank. `seq_len` bounds document
segments; `num_tokens_per_microbatch_per_dp_rank` independently controls the
physical packed-row capacity. A host-specific Python recipe can replace the
returned dataset or tokenizer path without proprietary paths or KDA-specific
environment variables in this repository.

```bash
source .venv/bin/activate
NGPU=1 MODULE=torchtitan_recipes.models.kda_moe CONFIG=kda_moe_debugmodel ./run_train.sh
NGPU=8 MODULE=torchtitan_recipes.models.kda_moe CONFIG=kda_moe_s ./run_train.sh
```

`kda_moe_m` and `kda_moe_l` use the same launch form. Use `--output-dir` for
run-specific output placement. A local Python recipe can use `partial` with
`kda_moe_s`, including `steps`, `seq_len`,
`num_tokens_per_microbatch_per_dp_rank`, `max_num_documents`, and
`loss_num_chunks`, and select that factory with `MODULE` and `CONFIG`.

## DMuon

Select `kda_moe_debugmodel_dmuon`, `kda_moe_s_dmuon`, `kda_moe_m_dmuon`
or `kda_moe_l_dmuon` with the same recipe arguments as the corresponding
AdamW flavor. Install the pinned dMuon dependency with the KDA extra above.

| Parameters | Update unit | Peak learning rate |
| --- | --- | ---: |
| Q, `output_gate` | One Muon matrix per query head (`n_heads`) | 2e-3 |
| K, V, `forget_b` | One Muon matrix per KV head (`num_kv_heads`) | 2e-3 |
| Routed and shared expert gate/up/down projections | One Muon matrix per projection per expert | 2e-3 |
| `forget_a`, `output_proj`, router gate | One Muon matrix per weight | 2e-3 |
| Tied embedding and LM head, norms, `beta`, `A_log`, `dt_bias`, depthwise convolutions | FSDP AdamW | 4e-4 |

For example, the S flavor splits a `[1024, 1024]` query weight into eight
`[128, 1024]` matrices and a `[512, 1024]` key weight into four `[128, 1024]`
matrices. dMuon applies eight `(3.4445, -4.7750, 2.0315)` and
two `(2.0, -1.5, 0.5)` direct Newton-Schulz iterations to each matrix.
Parameters and momentum use BF16. The reduction dtype defaults to FP32.
The optimizer clips all gradients with one global L2 norm after accounting for
the global token denominator and data-parallel ownership.

The recipes support FSDP and HSDP with TP, EP, PP and CP set to one.
dMuon captures the Newton-Schulz iterations once per local matrix batch
shape and replays them by default. Gradient clipping, parameter updates
and learning-rate scheduling use the standard training loop. The recipes
use device-resident state and disable SPMD type checking. Checkpointing
the dedicated matrices is currently unsupported.

```bash
NGPU=1 MODULE=torchtitan_recipes.models.kda_moe CONFIG=kda_moe_debugmodel_dmuon ./run_train.sh
```

### Four-GPU throughput recipes

The four-L20D recipes use four-way FSDP, packed 2,048-token document
segments and one microbatch per optimizer update. Select
`kda_moe_s_dmuon`, `kda_moe_m_dmuon` or `kda_moe_l_dmuon`.

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=4,5,6,7 NGPU=4 \
  MODULE=torchtitan_recipes.models.kda_moe_4xl20d CONFIG=kda_moe_s_dmuon \
  ./run_train.sh --output-dir outputs/kda_moe_s_4xl20d
```

### Eight-GPU FineWeb-Edu training on L20D

`torchtitan_recipes.models.kda_moe_fineweb_edu_8xl20d` reads the local
`/open_data/valeria/text_datasets/fineweb-edu/sample/350BT/*.parquet` files.
The default `kda_moe_s` recipe uses AdamW with eight-way FSDP
(`fsdp_reshard_after_forward="never"`), 163,840 packed tokens per rank per
update (1.31M global tokens), no activation recomputation, `loss_num_chunks=8`,
CUDA graph capture for forward/backward and fused AdamW, `metrics.log_freq=25`
to overlap CPU batch preparation with GPU graph replay, and
`num_prefetch_microbatches=8`. It keeps two checkpoints and saves every 100
updates with pinned-memory staging.

On this eight-L20D host (267.69 GiB/GPU), warmed throughput over 25 replay
updates (steps 26-50):

| Config | Global tokens/step | Recomputation | Peak GiB/GPU | Warmed tok/s/GPU (8-GPU total) |
| --- | ---: | --- | ---: | ---: |
| `kda_moe_s` (default, 160K x 1, chunks=8) | 1,310,720 | Disabled (`None`) | 250.03 (93.4%) | 199,842 (1.60M) |
| `kda_moe_s_1m` (128K x 1, chunks=4) | 1,048,576 | Disabled (`None`) | 211.23 (78.9%) | 192,559 (1.54M) |
| `kda_moe_s_max_tps` (160K x 2, defer reduce) | 2,621,440 | Disabled (`None`) | 255.27 (95.4%) | 201,809 (1.61M) |

Moving from `log_freq=1` + `reshard="default"` at 128K (145,398 tok/s/GPU,
~77% GPU busy due to a ~200 ms/step CPU/sync bubble) to `kda_moe_s` raised
GPU busy time to 99.1% and increased throughput by +37.4% (+38.8% with
`kda_moe_s_max_tps`). Selective `*routed_experts.w13.*` recomputation at 256K
(2.10M global) reached 192,685 tok/s/GPU (252.54 GiB), while 176K without
recomputation OOMed by 3.44 GiB.

```bash
git switch kda_moe_dmuon
./torchtitan_recipes/models/launch_kda_moe_fineweb_edu.sh
```

Set `KDA_CONFIG=kda_moe_s_1m` (1.05M global batch) or
`KDA_CONFIG=kda_moe_s_max_tps` (2.62M global batch) to select the other AdamW
operating points, `KDA_SWANLAB=1` (or `kda_moe_s_swanlab` /
`kda_moe_s_dmuon_swanlab`) to log metrics to SwanLab alongside TensorBoard, or
`KDA_OUTPUT_DIR=...` to resume from a checkpoint.
The launcher uses `.venv`, all eight GPUs, and a timestamped output directory
by default. TensorBoard and `resolved_config.json` are written there.

### Throughput and recomputation on L20D

With uniform `2:1` state-shared GQA-KDA (`H_kv = 4 / 6 / 8`), 256-aligned SM100
2-SM `tcgen05` projections (`Fe = 256`, `Fs = 1280 / 1536 / 1536`), and
bijection `[T, K]` MoE dispatch/combine, the deeper `24 / 30 / 36`-layer
flavors fit on four 288 GiB L20D GPUs without allocator retries (`S` and `M`
also support `activation_remat=None` at `163,840` and `81,920` tokens/GPU,
while `kda_moe_4xl20d` uses single-microbatch `163,840` `noremat` on `S` and
`786,432` / `524,288` full-block remat on `M` / `L`):

| Flavor | Recomputation | Packed tokens/GPU x accum | Global tokens/update (4 GPUs) | 4-GPU valid tokens/s (`dMuon 0.2` / batched `dMuon`) | Peak GiB/GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| `S` (`24L`) | Disabled (`None`) | 163,840 x 1 | 655,360 | 523,093 / 760,914 | 247.0 |
| `M` (`30L`) | Disabled (`None`) | 81,920 x 3 | 983,040 | 282,827 / 402,514 | 229.7 |
| `M` (`30L`) | Full block | 786,432 x 1 | 3,145,728 | 325,454 / 350,668 | 154.7 |
| `L` (`36L`) | Full block | 524,288 x 1 | 2,097,152 | 201,324 / 219,903 | 155.2 |

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.models.kda_moe import kda_moe_s_dmuon


def kda_s_four_gpu():
    return kda_moe_s_dmuon(
        parallelism=ParallelismConfig(data_parallel_shard_degree=4),
        num_tokens_per_microbatch_per_dp_rank=786_432,
        loss_num_chunks=16,
    )
```

To keep the original 262,144-token optimizer batch, use four data shards,
65,536 tokens per rank and disable activation recomputation. All three
flavors fit that batch on four L20Ds.

## Tests

The CPU tests check the quantile-balancing hook, GQA state shapes, tied weights,
and per-head/per-expert dMuon matrix layouts. The two-GPU dMuon test compares
the global gradient norm and each head's update against a dense reference. The
Blackwell `tvm_ffi` test checks ragged packed forward/backward numerical
equivalence across `GroupedKDA`, `NativeDenseFeedForward`, and
`NativeQuantileBalancedTopKRouter` with seven odd-length documents, four
repeated terminal offsets, and trailing inactive padding tokens.

```bash
.venv/bin/pytest -q torchtitan/experiments/kda_moe/tests/test_kda_moe.py
```
