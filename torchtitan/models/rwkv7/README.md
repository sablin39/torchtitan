# RWKV7 supervised training

RWKV7 uses packed token shifts, low-rank projections, a generalized delta-rule
recurrence, grouped normalization, and first-layer value residuals. The CUDA
kernels come from [sablin39/rwkv-ops](https://github.com/sablin39/rwkv-ops).
The TorchTitan integration supports supervised training only; it has no RL,
rollout, or inference-engine integration.

## Install

The optional dependency is pinned to commit
`edc2ab4f79cf0e0f5e09bf5a917757858df11d02`. Its repository authenticates over
SSH, so configure GitHub SSH access before installing:

```bash
uv pip install --python .venv/bin/python -e '.[rwkv7]'
```

The package's version metadata may be older than its source revision. The
pinned commit, not that metadata, identifies the tested kernel implementation.

## Run

```bash
NGPU=1 MODULE=torchtitan_recipes.models.rwkv7 CONFIG=rwkv7_0_1b \
  ./run_train.sh
```

The converted 1.5B smoke recipe runs two optimizer steps by default:

```bash
NGPU=1 MODULE=torchtitan_recipes.models.rwkv7 CONFIG=rwkv7_1_5b \
  ./run_train.sh
```

The smaller test recipe uses the bundled C4 sample:

```bash
NGPU=1 MODULE=torchtitan_recipes.tests.models.rwkv7 CONFIG=rwkv7_debugmodel \
  ./run_train.sh
```

`rwkv7_1_5b` currently points to a local converted checkpoint. Set its
`hf_assets_path` to your converted model directory before running it.

Use the default FP32 master/optimizer dtype with BF16 compute and
`param_dtype="bfloat16"`. The recurrent kernel requires BF16 inputs; full BF16
parameters and full FP32 computation are not supported.
The supported model has 64-dimensional key and value heads. The chunk size may
be 16, 32, or 64; recipes use 32, and larger models can use 64. The external
SM120 `K=V=128` path is not exposed. Validation used NVIDIA L20D GPUs (SM103),
not SM120.

Single-device, FSDP2, and tensor parallelism with sequence parallelism are
supported. Each TP rank owns complete heads, and external kernels run locally
on each rank's full token sequence. TP requires SP. Pipeline, context, and
expert parallelism are rejected at model configuration time.

Use the packed-document dataloader and its position resets. Both token shifts
and recurrent state reset at every document boundary; they must not carry
state between packed documents. The supervised recipes disable whole-model
accelerator graphs. The benchmark harness enables them for its fixed-shape
measurements; that does not establish correctness for general graph capture.

## Checkpoints

The `fla-hub/rwkv7-0.1B-g1` layout uses hidden size 768, 12 layers, 64-wide
heads, decay/gate/a low-rank sizes 64/128/64, and value low-rank size 32. Put
the model and tokenizer files under `assets/hf/rwkv7-0.1B-g1` to use the public
recipe.

Convert official checkpoints with
`scripts/checkpoint_conversion/convert_rwkv7_g1l_to_hf.py`. All PyTorch-to-
safetensors tensor mappings are in that script. The resulting self-contained HF
package embeds modeling code backed by rwkv7-ops, without FLA, together with
the reference tokenizer. `RWKV7StateDictAdapter` maps those HF weights to
native names and reshapes mixing and per-head parameters. The real G1l 1.5B
checkpoint loads all 795 native tensors with an exact round-trip mapping.

The `rwkv7_1_5b` recipe loads that HF checkpoint and uses the packaged reference
tokenizer with BOS and EOS IDs 0 and 10060. It preserves the `Bot` template and
both `<think>` forms. `scripts/checkpoint_conversion/infer_rwkv7_hf.py` runs
continuation and chat prompts. `validate_rwkv7_hf.py --checks generation` checks
cached and uncached batched generation, supplied empty caches, and both
chunk/recurrent handoff directions. The model preserves the current token's
layer-0 value across decode and never advances through left padding. BF16
chunk/recurrent logits are compared with a maximum absolute error of 1.0, not
bitwise. `--checks prefill` retains the separate packed-prefill comparison; its
shape-dependent BF16 accumulation can exceed that tolerance and remains under
review. Official-CUDA generation parity has not been established.

Set `config.model.disable_split_k = True` after `build_model_config()` to select
cuBLASLt and full-precision BF16 reduction with split-K disabled during model
parallelization. This makes the native packed and independent forwards agree
bitwise in the GPU tests; it does not change the exported HF model. Both BLAS
settings are process-wide, so do not enable this when another model in the same
process requires different BLAS behavior. The default is `False`, which leaves
PyTorch's BLAS settings untouched.

On the measured L20D setup, this setting made four-token 1.5B generation about
5.8% faster and two-GPU FSDP2 training about 0.35% slower, with unchanged peak
memory. The packed-prefill issue remains under review.

## Throughput baseline

`scripts/benchmark_rwkv7.py` measures complete optimizer steps with real
converted checkpoints and FSDP2. It reuses the first packed C4 batch on each
rank, performs three warmups and ten measured steps, enables graph replay for
fixed shapes, and counts TileLang compilations in the timed window. See its
module docstring for a two-GPU `torchrun` example.
