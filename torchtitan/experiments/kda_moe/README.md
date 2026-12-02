# Pure KDA MoE

This experiment combines KDA layers from Kimi K3 with the MobileMoE geometry
from [arXiv:2605.27358](https://arxiv.org/html/2605.27358). Every block is an
ordinary pre-norm residual block containing KDA followed by MoE. The model has
no MLA, vision encoder, LatentMoE, dense FFN-only layer, or K3 attention
residuals.

## Architecture

| Flavor | Model dim | Layers | KDA heads | Vocabulary | Experts / top-k | Expert hidden | Shared hidden | Total / active parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `debugmodel` | 256 | 3 | 2 | 2,048 | 8 / 2 | 128 | 512 | - |
| `S` | 768 | 20 | 6 | 163,840 | 60 / 4 | 384 | 3,072 | 1.393B / 402M |
| `M` | 1,024 | 26 | 8 | 163,840 | 60 / 4 | 512 | 4,096 | 3.094B / 804M |
| `L` | 1,280 | 32 | 10 | 163,840 | 60 / 4 | 640 | 5,120 | 5.834B / 1.430B |

The paper's S/M/L model widths and depths are preserved. Its dense-equivalent
FFN widths are 3,072/4,096/5,120. The shared expert replaces four `g=8`
segments, so its width is eight times a fine-grained routed expert's width.
Parameter totals differ from MobileMoE because KDA has different projections
and the vocabulary follows K3 rather than Llama 3.

KDA uses head width 128, convolution width 4, and projection width equal to the
model width. K3's RMSNorm, SiTU-GLU (`beta=4`, `linear_beta=25`), initialization,
tied embeddings, and 163,840-token vocabulary are retained. Every routed MoE
uses K3's quantile-balanced sigmoid router with normalized top-k scores, scale
1, 1,000 bins, and a persistent quantile bias. There is no sign-based balance
coefficient.

Use `torchtitan.experiments.kda_moe.build_model_config(flavor,
parallelism=..., seq_len=...)`. The default document segment length is 2,048;
the supported maximum follows K3 at 262,144. TP must divide the KDA head count
and shared expert width; EP must divide the expert count. The model registers
the quantile balancing optimizer pre-hook.

Training uses K3's full-BF16 `PrecisionConfig(dtype="bfloat16")`: BF16
parameters, gradients, and optimizer states, with FP32 reductions and logits.
Optimizer defaults follow the paper: AdamW betas 0.9/0.95, epsilon 1e-15,
weight decay 0.1, learning rate 4e-4, 8,000 warmup steps, cosine decay, and
minimum LR ratio 0.1.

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

The existing packed BF16 Attention Gym convolution is retained because
cuDNN's separate packed convolution API rejects the active-prefix and
repeated-offset metadata used here. No `nn.Conv1d` call or alternate recurrence
is used.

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
| Q, K, V, `forget_b`, `output_gate` | One Muon matrix per KDA head | 2e-3 |
| Routed and shared expert gate/up/down projections | One Muon matrix per projection per expert | 2e-3 |
| `forget_a`, `output_proj`, router gate | One Muon matrix per weight | 2e-3 |
| Tied embedding and LM head, norms, `beta`, `A_log`, `dt_bias`, depthwise convolutions | FSDP AdamW | 4e-4 |

For example, the S flavor splits a `[768, 768]` query weight into six
`[128, 768]` matrices. dMuon applies eight `(3.4445, -4.7750, 2.0315)` and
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

| Flavor | Tokens per rank | Tokens per update | Activation recomputation | Loss chunks | Four-GPU valid tokens/s | Peak GiB/GPU |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| S | 204,800 | 819,200 | Disabled | 16 | 574,508 | 252.48 |
| M | 1,048,576 | 4,194,304 | Full | 32 | 334,844 | 183.09 |
| L | 786,432 | 3,145,728 | Full | 32 | 195,109 | 193.44 |

Each measurement used pretokenized FineWeb-Edu and 36 training updates with
the production learning-rate schedule. Throughput counts valid labels across
all four ranks over the last 31 updates, including data loading and optimizer
work. Memory is peak PyTorch reserved memory across the four ranks.

For a sweep across S, M and L at the same optimizer batch, call the base
recipe with the following settings. Full activation recomputation is the
base recipe's default. Each size updates every 3,145,728 tokens. This
setting reached 552,839, 333,485 and 195,461 valid tokens/s for S, M and
L respectively, using 94.74, 139.87 and 193.44 GiB/GPU. S and M ran
24 updates and L ran 20, with the first five excluded from timing.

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

The CPU tests check the quantile-balancing hook, tied weights and dMuon matrix
layouts. The two-GPU dMuon test compares the global gradient norm and each
head's update against a dense reference. The cuDNN test checks finite gradients
with seven odd-length documents and four repeated terminal offsets.

```bash
.venv/bin/pytest -q torchtitan/experiments/kda_moe/tests/test_kda_moe.py
```
