# Pure KDA MoE

This experiment combines KDA layers from Kimi K3 with the MobileMoE geometry
from [arXiv:2605.27358](https://arxiv.org/html/2605.27358). Every block is an
ordinary pre-norm residual block containing KDA followed by MoE. The model has
no MLA, vision encoder, LatentMoE, dense FFN-only layer, or K3 attention
residuals.

## Architecture

| Flavor | Model dim | Layers | KDA heads | Vocabulary | Experts / top-k | Expert hidden | Shared hidden | Total / active parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `debugmodel` | 256 | 3 | 2 | 2,048 | 8 / 2 | 128 | 512 | 5.79M / 4.02M |
| `S` | 768 | 20 | 6 | 163,840 | 60 / 4 | 384 | 3,072 | 1.519B / 528M |
| `M` | 1,024 | 26 | 8 | 163,840 | 60 / 4 | 512 | 4,096 | 3.262B / 972M |
| `L` | 1,280 | 32 | 10 | 163,840 | 60 / 4 | 640 | 5,120 | 6.043B / 1.639B |

The paper's S/M/L model widths and depths are preserved. Its dense-equivalent
FFN widths are 3,072/4,096/5,120. The shared expert replaces four `g=8`
segments, so its width is eight times a fine-grained routed expert's width.
Parameter totals differ from MobileMoE because KDA has different projections
and the vocabulary follows K3 rather than Llama 3.

KDA uses head width 128, convolution width 4, and projection width equal to the
model width. The model uses K3's RMSNorm, SiTU-GLU (`beta=4`, `linear_beta=25`)
and 163,840-token vocabulary. The input embedding and output projection train
independently. The embedding uses a unit normal initialization. The head uses a
normal initialization with standard deviation `model_dim**-0.5`, truncated at
three standard deviations. The MFU estimator counts the output matrix multiply
and excludes the input lookup. Every routed MoE
uses K3's quantile-balanced sigmoid router with normalized top-k scores, scale
1, 1,000 bins, and a persistent quantile bias. There is no sign-based balance
coefficient.

Use `torchtitan.experiments.kda_moe.build_model_config(flavor,
parallelism=..., seq_len=...)`. The default cap is 2,047 tokens per document
segment. The supported maximum follows K3 at 262,144. TP must divide the KDA
head count and shared expert width. EP must divide the expert count. The
model registers the quantile balancing optimizer pre-hook.

The AdamW defaults are betas 0.9/0.95, epsilon 1e-15,
weight decay 0.1, learning rate 4e-4, 8,000 warmup steps, cosine decay, and
minimum LR ratio 0.1.

### Training and checkpoint precision

The base pure KDA recipes and TorchTitan's Kimi K3 debug recipe use BF16
projection and expert GEMMs. The KDA throughput presets use MXFP8 GEMMs
with BF16 parameters and FP32 gradient reductions. Both produce FP32
router scores and BF16 logits. SiTU-GLU evaluates in FP32 and rounds to
BF16 before the throughput path quantizes its result.
[K3 debug recipe](../../../torchtitan_recipes/tests/models/kimi_k3.py)

| Component | Pure KDA training | Moonshot Kimi K3 |
| --- | --- | --- |
| Routed experts | BF16 parameters. The throughput presets use MXFP8 operands for forward, input gradients and weight gradients. | From SFT onward, quantization-aware training uses MXFP4 weights and MXFP8 inputs. The release packs expert weights in groups of 32. |
| Saved activations | The throughput presets save columnwise MXFP8 operands for expert weight gradients and selected linears. Recurrence state uses the cuDNN training format. | In pretraining, most saved activations use blockwise FP8 storage with offload. |
| KDA gate, convolutions and output norm | BF16 stored `A_log`, `dt_bias`, Q/K/V convolution weights and output-norm weight. cuDNN receives the two gate parameters in FP32. | The release stores all six tensors in FP32. |
| Router and shared experts | BF16 projection weights, FP32 quantile bias | The sampled release shard stores the router and shared-expert weights in BF16 and its correction bias in FP32. |

Moonshot documents the training policies in its technical report. The storage
dtypes above were checked against the release config and the first two
checkpoint shards. [Technical report](https://arxiv.org/html/2607.24653v2) ·
[Release config](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) ·
[Checkpoint tensor headers](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/model-00002-of-000096.safetensors)

## cuDNN and tokenizer setup

[cuDNN frontend v1.33.0](https://github.com/NVIDIA/cudnn-frontend/tree/v1.33.0)
provides the only KDA recurrence on SM100/SM103. `CuDNNKDA` is a sibling
`Module` behind K3's `InnerKDA` convolution and metadata plumbing; its config
retains K3's gate-bound validation. Built-in Q/K L2 normalization, beta
sigmoid, safe gate, FP32 gate parameters, and query scaling are enabled. Odd
ragged document offsets and repeated empty-document entries are passed directly
to cuDNN without padding or sequential document scans. Install the pinned
frontend with:

```bash
uv pip install -r .ci/docker/requirements-kda-moe-cudnn.txt
# or install the project extra after reinstalling:
uv pip install -e '.[kda-moe-cudnn]'
```

The BF16 Attention Gym convolution and the cuDNN KDA recurrence both consume
the loader's original `cu_seqlens` on every microbatch. Each rank can pack
different numbers of documents with different boundaries. With a cap, the
loader repeats the physical endpoint in unused metadata slots. For six tokens
and four slots, lengths 1 and 5 give `[0, 1, 6, 6, 6]`. The next six tokens
can have lengths 1, 1, 1 and 3, giving `[0, 1, 2, 3, 6]`. Both kernels use
these boundaries directly. An uncapped loader can emit exact-length vectors.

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

### Frost backward schedule

The experiment includes an optional patch for cuDNN frontend v1.33.0 on
Blackwell. The producer publishes the K decay/inverse and Q decay tiles
before copying raw Q/K to tensor memory for the gradient warps. The raw
shared-memory stage is released after the copy completes. Packed offsets
are still supplied on each call.

To use it, run these commands from the TorchTitan checkout in a dedicated
KDA training shell. The preparation script checks the installed version
and kernel source digest, then applies the patch to a private package copy.

```bash
kda_frost_dir="$PWD/outputs/kda-frost-v1.33.0"
python torchtitan/experiments/kda_moe/prepare_frost_overlay.py "$kda_frost_dir"
export PYTHONPATH="$kda_frost_dir${PYTHONPATH:+:$PYTHONPATH}"
```

On SM103, the median duration of the complete BF16 recurrence backward
went from 4.392 to 4.363 ms for S, 2.911 to 2.894 ms for M, and 2.435
to 2.421 ms for L. Each comparison used ten alternating pairs of runs
with three different odd-length packings at the recipe's token count.
The outputs and all seven input gradients matched bitwise.

## Training

`torchtitan_recipes/models/kda_moe.py` provides S/M/L recipes using C4 and
`assets/hf/Kimi-K3`, plus a debug recipe using bundled C4 test data and its
tokenizer. The default packed row holds 32,768 tokens per rank. `seq_len`
bounds individual document segments. An explicit
`num_tokens_per_microbatch_per_dp_rank` sets the physical row capacity.
Shorter documents keep their natural lengths. A host-specific Python recipe
can replace the returned dataset or tokenizer path without proprietary paths
or KDA-specific environment variables in this repository.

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
| Q, K, V, `forget_b`, `output_gate` | One Muon matrix per KDA head | 2e-3 |
| Routed and shared expert gate/up/down projections | One Muon matrix per projection per expert | 2e-3 |
| `forget_a`, `output_proj`, router gate | One Muon matrix per weight | 2e-3 |
| Input embedding, LM head, norms, `beta`, `A_log`, `dt_bias`, depthwise convolutions | FSDP AdamW | 4e-4 |

For example, the S flavor splits a `[768, 768]` query weight into six
`[128, 768]` matrices. dMuon applies eight `(3.4445, -4.7750, 2.0315)` and
two `(2.0, -1.5, 0.5)` direct Newton-Schulz iterations to each matrix.
Dedicated weights and momentum use BF16. dMuon normalizes in FP32, runs its
matrix iterations in FP16, and converts the result back to the input dtype.
TorchTitan's K3 debug recipe uses FlexShard DistMuon's BF16 iterations.
The reduction dtype defaults to FP32.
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

The `_throughput` presets train the untied model on SM103 GPUs. They default
to four data shards and 3,145,728 predictions per optimizer update. Per-head
dMuon uses its own Newton-Schulz graph. Each owner publishes a BF16 buffer
once per layer during an accumulated update. Later microbatches restore
the nonowner slices locally. Both dMuon and ordinary FSDP reduce gradients
on the final microbatch.

Q, K, V, both forget projections, the output gate and output projection,
both shared and routed expert projections, and the LM head use E4M3
operands with E8M0 scales. Expert groups are padded independently to 128
rows. Padding has zero input and gradient, and the saved token permutation
restores the original expert reduction order. The beta projection has
only 6, 8 or 10 outputs. It uses BF16, while the router retains its
precision-split backward and FP32 scores. S streams the chunked vocabulary
loss with QuACK. The convolution and cuDNN recurrence receive BF16 inputs.

The measured CUDA 13.2 environment used PyTorch 2.16.0.dev20261123,
TorchAO 0.19.0.dev20261103, CuTe DSL 4.8.0 and TVM FFI 0.1.12.
The throughput presets require TorchAO's dual-orientation CuTe activation
quantizer and 32-by-32 weight quantizer. The shared and routed MLPs save
the columnwise operands needed by weight-gradient GEMMs. Their clipped
SiTU runs separately. On the full S shared expert, forward and backward
took 5.535 ms with the separate SiTU and 6.460 ms with a single Triton
kernel for SiTU and both quantization orientations.

The metric `mfu/b300_mixed_model(%)` divides ideal model compute time by
measured wall time. It uses the HGX B300 dense peak of 4.5 PFLOP/s for
MXFP8 GEMMs and 2.25 PFLOP/s for the remaining logical work. The allocation
comes from the built model and its active top-k expert FLOP estimator.
`mfu/b300_bf16_equivalent(%)` provides a fixed denominator for comparisons
with older runs. Both metrics include the wall time spent on data movement,
online casts, padding, optimizer work and communication.
[NVIDIA HGX specifications](https://www.nvidia.com/en-us/data-center/hgx/)

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 NGPU=4 \
  MODULE=torchtitan_recipes.models.kda_moe_4xl20d CONFIG=kda_moe_s_dmuon_throughput \
  ./run_train.sh --output-dir outputs/kda_moe_s_throughput
```

The following four-GPU measurements use the earlier BF16 compute path.

| Preset | Packed tokens per rank | Microbatches per update | Loss chunks | Conv input-gradient tile | Four-GPU valid tokens/s | BF16-reference MFU | Peak reserved GiB/GPU |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `kda_moe_s_dmuon_throughput` | 196,608 | 4 | 16 | 256 channels | 914,292 | 24.88% | 252.38 |
| `kda_moe_m_dmuon_throughput` | 98,304 | 8 | 16 | Upstream default | 459,698 | 24.95% | 224.92 |
| `kda_moe_l_dmuon_throughput` | 65,536 | 12 | 32 | 256 channels | 257,866 | 24.85% | 245.99 |

These untied-model runs used variable odd-length segments up to 2,047 tokens.
Rates count valid labels across complete four-GPU optimizer updates. Timing
excludes the first five of 20 updates on S and 12 on M and L. The devices
were L20Ds. MFU uses the B300 dense BF16 peak of 2.25 PFLOP/s per device.

The current MXFP8 presets project Q, K, V, the output gate and the first
forget projection in one GEMM. The stored weights and per-head dMuon
layouts remain independent. A two-GPU run on physical L20Ds used the
optional Frost overlay, two FSDP shards, 3,145,728 valid labels per update
and changing odd-length FineWeb-Edu documents. Rates use updates 6 through
12 and include the optimizer.

| Flavor | Packed tokens per rank | Microbatches per update | Five separate MXFP8 projections, valid tokens/s | Joint MXFP8 projection, valid tokens/s | B300 mixed MFU | Peak reserved GiB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 196,608 | 8 | 448,031 | 468,951 | 12.99% | 231.39 |
| M | 98,304 | 16 | 244,373 | 278,974 | 15.37% | 214.35 |
| L | 65,536 | 24 | 134,034 | 154,198 | 15.05% | 244.55 |

Raising M to 131,072 packed tokens per rank with 12 microbatches and
the same optimizer batch exhausted both 267.69 GiB devices during forward.
The matched S BF16 control reached 463,944 valid tokens/s. On a separate
100-update KDA-S convergence run with 6,553,600 training labels and 262,144
held-out labels per evaluation, BF16 finished at 6.200574 cross-entropy and
the joint MXFP8 recipe finished at 6.200949.

On KDA-S, a four-GPU comparison varied the number of real documents from 348
to 414 per 196,608-token pack. Released cuDNN Frost requires strictly
increasing offsets. Compacting them rebuilt 21 to 23 exact-shape training
plans per rank in 20 updates and yielded 655,344 valid tokens/s. Keeping a
fixed capacity with a convolution-only zero tail yielded 910,502. Two runs
using Attention Gym's public 256-channel configuration handled the original
offsets at 910,078 and 916,429 with identical logged loss and gradient norm.
A local change to the cuDNN frontend accepted repeated terminal
offsets directly and reached 937,390 in one run. The forward result, input
gradient and filter gradient matched compact Frost bit for bit on the full S
shape and the odd-length edge cases.
[cuDNN causal convolution](https://docs.nvidia.com/cudnn/latest/operations/CausalConv1d/causal_conv1d)

With 96 real documents per rank on L, the released fixed-capacity Frost
candidate reached 260,944 valid tokens/s and the public Attention Gym tile
reached 257,866. The varying-document-count training comparison used S.

The base and throughput recipes have the same parameter names, shapes, and
dMuon matrix layouts. Several throughput kernels change floating-point
accumulation order. The dedicated optimizer checkpoint limitation described
above applies to both sets of recipes.

A separate 100-update BF16 KDA-S validation used seed 42, 13,107,200 training
labels, and 1,048,576 held-out labels from disjoint FineWeb-Edu articles per
evaluation. The throughput recipe finished at 5.982042 cross-entropy and the
untied base model at 5.981964.

### Base recipes and historical measurements

The four-L20D recipes use four-way FSDP, a 2,047-token document cap and
3,145,728 tokens per optimizer update. S and M retain activations in their
working dtypes and accumulate gradients over four and eight microbatches,
respectively. Select
`kda_moe_s_dmuon`, `kda_moe_m_dmuon` or `kda_moe_l_dmuon`.

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=4,5,6,7 NGPU=4 \
  MODULE=torchtitan_recipes.models.kda_moe_4xl20d CONFIG=kda_moe_s_dmuon \
  ./run_train.sh --output-dir outputs/kda_moe_s_4xl20d
```

The historical measurements below used a tied vocabulary. Untying the two
matrices adds AdamW state and gradient communication for the embedding.

| Flavor | Tokens per rank per microbatch | Microbatches per update | Activation recomputation | Loss chunks | Four-GPU valid tokens/s | B300 MFU | Peak GiB/GPU |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S | 196,608 | 4 | Disabled | 16 | 677,184 | 18.43% | 245.70 |
| M | 98,304 | 8 | Disabled | 16 | 381,526 | 20.71% | 222.93 |
| L | 786,432 | 1 | Full | 32 | 196,225 | 18.91% | 193.45 |

The four-GPU stress dataset samples next-token spans from FineWeb-Edu. It
packs six variable odd-length spans into 4,096 valid positions. For example,
lengths of 1, 63, 65, 959, 961 and 2,047 yield cumulative offsets of 0, 1,
64, 129, 1,088, 2,049 and 4,096. The actual cuDNN offsets were checked on
every rank and update, including the repeated terminal entries.

Each preset ran 12 updates with the production learning-rate schedule.
Throughput counts valid labels across all four ranks after the first five
updates and includes data loading and optimizer work. Memory is peak PyTorch
reserved memory across the four GPUs. These recipes report MFU using the
HGX B300 dense BF16 reference peak of 2.25 PFLOP/s per GPU. At this optimizer
batch, disabling full block recomputation increased S and M throughput by
20.0% and 13.5% over the full-recompute reference below.

For the full-recompute reference, use 786,432 tokens per rank, full
activation recomputation and 16 loss chunks. Each update covers 3,145,728
valid tokens. The native rates and measured fusion results are shown below.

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

### Wall time at the base settings

CUDA events on all four ranks measured three warmed optimizer updates at
3,145,728 valid tokens each. The vocabulary head includes its backward pass.
The decoder backward column excludes the time spent replaying checkpointed
blocks. Input processing, trainer hooks and metrics account for the balance.

| Model | Update | Decoder forward | Vocabulary head and loss | Block replay | Decoder backward | Clipping and optimizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 4.63 s | 1.29 s | 0.57 s | 0.00 s | 2.42 s | 0.28 s |
| M | 8.34 s | 2.63 s | 0.75 s | 0.00 s | 4.42 s | 0.40 s |
| L | 16.06 s | 3.67 s | 0.90 s | 3.39 s | 7.52 s | 0.54 s |

On S, fusing the MoE score multiply and precision conversions increased
throughput from 680,070 to 730,694 valid tokens/s (+7.4%). The benchmark
kept the FP32 score-gradient reduction and deterministic expert scatter.
M reached 390,185 valid tokens/s, 3.8% above two native runs pooled by
elapsed time (375,787 tokens/s). Both models matched the native loss and
gradient norm across all 12 updates. Separate
rank-zero Nsight traces measured 85.7 ms of standalone FP32-to-BF16 kernels
per native update and 2.9 ms with the fusion. Forward combine still spent
160 ms in indexing and scatter after the fusion.

KDA-S has 2,304 short-convolution channels. The pinned attention-gym
input-gradient kernel uses a 512-channel tile, which requires exact
divisibility to use its TMA path. A 256-channel tile increased S throughput
to 716,286 tokens/s (+5.3%). It changed 12,003 of 452,984,832 BF16 input
gradient values on a 196,608-token pack and changed the training gradient
norm on the first update. The base presets use the upstream kernel
defaults. [attention-gym kernel selection](https://github.com/meta-pytorch/attention-gym/blob/755691f3fe5da772a6e4023ea08bbb4db8173b49/attn_gym/linear/short_conv/cute.py#L2715)

### GPU time with full block recomputation

Nsight Systems traced rank zero on updates 7 and 8 of 12. Each rank packed
1,152 live odd-length sequences per update, half beginning at odd offsets.
The combine columns sum kernel time in forward and recomputation. Device
activity includes kernels, copies and native dMuon graph replay.

| Flavor | Update time | Device active | Combine FP32 multiply | Combine cast to BF16 | dMuon graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 5.64 s | 97.4% | 359 ms | 83 ms | 196 ms |
| M | 9.41 s | 97.9% | 656 ms | 143 ms | 285 ms |
| L | 16.17 s | 98.5% | 1043 ms | 219 ms | 398 ms |

On S, each of the 40 combines per update materializes a 9 GiB FP32 product
before writing its BF16 result. Saving the KDA recurrence activations raised
reserved memory from 94.74 to 244.88 GiB/GPU. Throughput changed from
564,224 to 575,132 valid tokens/s.

A benchmark fused the FP32 score multiply and BF16 store in forward and in the
expert-output gradient. It retained the existing FP32 score-gradient reduction
and deterministic scatter. Each pair used the same token data, document
offsets, optimizer batch and schedule.

| Flavor | Updates | Native valid tokens/s | Fused valid tokens/s | Gain | Peak reserved GiB/GPU, native / fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 15 | 564,224 | 609,761 | 8.1% | 94.74 / 91.37 |
| M | 12 | 336,123 | 368,685 | 9.7% | 139.87 / 135.37 |
| L | 12 | 196,290 | 213,797 | 8.9% | 193.45 / 187.82 |

Full-precision logged loss and gradient norm matched bit-for-bit in all
39 paired updates and in a separate 12-update deterministic S comparison.
The base recipes use the native combine. The throughput dispatcher incorporates
the score multiply into its ordered BF16 sum.

## Tests

The CPU tests check the quantile-balancing hook, independent vocabulary updates
and model-state round trips, and dMuon matrix layouts. The two-GPU dMuon test
compares the global gradient norm and each head's update against a dense
reference. The convolution tests pack eleven odd-length
documents, apply loss to the 2,047-token document at an odd start offset,
and check that input gradients are zero in both neighboring regions. The
packed metadata includes repeated terminal offsets. The throughput case includes
a seven-token physical padding segment and checks new boundaries after merging
three real documents at the same capacity. It also runs a shorter, uncapped pack
through the same model and checks the gradient across the newly merged boundary.

In a separate cuDNN comparison, changing the surrounding documents preserved
the selected document's outputs bit-for-bit. Running each document separately
gave a maximum BF16 forward difference of 0.000244 with the training default.
The cuDNN `batch_invariant=True` diagnostic matched all 1,024,768 output
elements exactly. The five per-token input gradients matched under the default.

```bash
.venv/bin/pytest -q torchtitan/experiments/kda_moe/tests/test_kda_moe.py
```
