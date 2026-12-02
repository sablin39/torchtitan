# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validate packed HF inference and rwkv7-ops chunk/recurrent state transfer."""

import argparse
import sys
from pathlib import Path
from typing import cast, TypedDict

import torch
from rwkv7_kernels.dplr import chunk_rwkv7, dplr_recurrence
from rwkv7_kernels.rwkv7 import fused_recurrent_rwkv7_e2e
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

DECAY_BOUND = -0.6065306597126334


class RecurrentInputs(TypedDict):
    r: torch.Tensor
    w: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument(
        "--checks", choices=("all", "prefill", "generation"), default="all"
    )
    parser.add_argument("--logit-atol", type=float, default=0.25)
    parser.add_argument("--decode-atol", type=float, default=1.0)
    parser.add_argument("--state-atol", type=float, default=0.0625)
    args = parser.parse_args()
    tokenizer = cast(
        PreTrainedTokenizer,
        AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True),
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map=args.device,
    ).eval()
    assert not any(name == "fla" or name.startswith("fla.") for name in sys.modules)
    print("PASS: the exported model does not import FLA", flush=True)

    torch.manual_seed(42)
    gate_input = torch.randn(
        2, 7, model.config.hidden_size, device=model.device, dtype=torch.bfloat16
    )
    gate = model.model.layers[0].attn.g_lora
    expected_gate = gate.lora[2](torch.sigmoid(gate.lora[0](gate_input)))
    torch.testing.assert_close(gate(gate_input), expected_gate, rtol=0, atol=0)
    print(
        "PASS: gate sigmoid precedes its up projection, as in official RWKV7",
        flush=True,
    )

    batch = tokenizer(
        ["The capital of France is", "Write one sentence about the history of Paris."],
        return_tensors="pt",
        padding=True,
        padding_side="left",
    ).to(model.device)
    prefill = model(**batch, use_cache=True)
    if args.checks == "prefill":
        check_packed_prefill(model, batch, prefill, args)
        return
    cache = prefill.past_key_values
    assert cache.get_seq_length() == batch.input_ids.shape[1]
    token = prefill.logits[:, -1:].argmax(-1)
    mask = torch.cat((batch.attention_mask, torch.ones_like(token)), dim=1)
    decoded = model(token, attention_mask=mask, cache=cache, use_cache=True)
    assert cache.get_seq_length() == batch.input_ids.shape[1] + 1
    for row in range(batch.input_ids.shape[0]):
        ids = batch.input_ids[row : row + 1, batch.attention_mask[row].bool()]
        full = model(torch.cat((ids, token[row : row + 1]), dim=1), use_cache=False)
        error = (decoded.logits[row, 0] - full.logits[0, -1]).abs().max()
        assert error <= args.decode_atol, f"Decode row {row}: {error}"
        print(
            f"PASS: chunk-to-decode row {row}, max logit error {error.item():.8g}",
            flush=True,
        )

    generated = model.generate(
        **batch,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
        output_hidden_states=True,
    )
    assert generated.sequences.shape[0] == batch.input_ids.shape[0]
    assert (
        generated.sequences.shape[1] <= batch.input_ids.shape[1] + args.max_new_tokens
    )
    for row, sequence in enumerate(generated.sequences):
        text = tokenizer.decode(
            sequence[batch.input_ids.shape[1] :], skip_special_tokens=True
        )
        print(f"Generated row {row}: {text!r}", flush=True)
    current_ids = [
        batch.input_ids[row : row + 1, batch.attention_mask[row].bool()]
        for row in range(batch.input_ids.shape[0])
    ]
    for step, logits in enumerate(generated.logits):
        expected = torch.cat(
            [model(ids, use_cache=False).logits[:, -1] for ids in current_ids]
        )
        for row in range(batch.input_ids.shape[0]):
            error = (logits[row] - expected[row]).abs().max()
            assert (
                error <= args.decode_atol
            ), f"Generate row {row}, step {step}: {error}"
        next_token = expected.argmax(-1, keepdim=True)
        current_ids = [
            torch.cat((ids, next_token[row : row + 1]), dim=1)
            for row, ids in enumerate(current_ids)
        ]
    print(
        "PASS: batched generation follows independent full-prefix decoding", flush=True
    )

    empty = model(**batch, cache=type(prefill.past_key_values)(), use_cache=True)
    torch.testing.assert_close(empty.logits, prefill.logits, rtol=0, atol=0)
    print("PASS: a supplied empty cache uses packed prefill", flush=True)

    class ForceCachedTokens:
        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - batch.input_ids.shape[1]
            if step >= len(generated.logits):
                return scores
            tokens = generated.logits[step].argmax(-1, keepdim=True)
            return torch.full_like(scores, -torch.inf).scatter(1, tokens, 0.0)

    uncached = model.generate(
        **batch,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=False,
        return_dict_in_generate=True,
        output_logits=True,
        logits_processor=[ForceCachedTokens()],
    )
    torch.testing.assert_close(uncached.sequences, generated.sequences, rtol=0, atol=0)
    for actual, expected in zip(uncached.logits, generated.logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=args.decode_atol)
    assert uncached.past_key_values is None
    print("PASS: uncached generation does not replay an advanced cache", flush=True)

    check_state_transfer(model.device)


def check_packed_prefill(model, batch, prefill, args) -> None:
    cache = prefill.past_key_values
    for row in range(batch.input_ids.shape[0]):
        valid = batch.attention_mask[row].bool()
        ids = batch.input_ids[row : row + 1, valid]
        expected = model(
            ids,
            cu_seqlens=torch.tensor(
                [0, ids.shape[1]], dtype=torch.int32, device=model.device
            ),
            use_cache=True,
        )
        error = (prefill.logits[row, valid] - expected.logits[0]).abs().max()
        assert error < args.logit_atol, f"Prefill row {row}: {error}"
        for layer_idx in range(model.config.num_hidden_layers):
            actual_layer = cache.layers[layer_idx]
            expected_layer = expected.past_key_values.layers[layer_idx]
            for name in ("conv_states", "recurrent_states"):
                for state_idx, actual_state in getattr(actual_layer, name).items():
                    expected_state = getattr(expected_layer, name)[state_idx]
                    if actual_state is None or expected_state is None:
                        assert actual_state is expected_state is None
                        continue
                    torch.testing.assert_close(
                        actual_state[row],
                        expected_state[0],
                        rtol=0,
                        atol=args.state_atol,
                        msg=(
                            f"Row {row}, layer {layer_idx}, {name}[{state_idx}] "
                            "differs from independent prefill"
                        ),
                    )
        print(
            f"PASS: padded prefill row {row}, max logit error {error.item():.8g}",
            flush=True,
        )


@torch.inference_mode()
def check_state_transfer(device: torch.device) -> None:
    torch.manual_seed(42)
    batch_size, seq_len, heads, head_dim = 2, 65, 32, 64
    r, k, v = [
        0.05
        * torch.randn(
            batch_size, seq_len, heads, head_dim, device=device, dtype=torch.bfloat16
        )
        for _ in range(3)
    ]
    w = DECAY_BOUND * torch.rand(
        batch_size, seq_len, heads, head_dim, device=device, dtype=torch.bfloat16
    )
    a = torch.rand(
        batch_size, seq_len, heads, head_dim, device=device, dtype=torch.bfloat16
    )
    kk = torch.nn.functional.normalize(k, dim=-1)
    initial_state = 0.01 * torch.randn(
        batch_size, heads, head_dim, head_dim, device=device, dtype=torch.float32
    )
    neg_kk = -kk
    kka = kk * a
    reference_output, reference_state = dplr_recurrence(
        r.transpose(1, 2) * (head_dim**0.5),
        k.transpose(1, 2),
        v.transpose(1, 2),
        (-kk).transpose(1, 2),
        (kk * a).transpose(1, 2),
        w.transpose(1, 2),
        initial_state=initial_state,
        output_final_state=True,
    )
    assert reference_state is not None
    reference_output = reference_output.transpose(1, 2)

    def packed(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(1, batch_size * seq_len, heads, head_dim)

    chunk_output, chunk_state = chunk_rwkv7(
        r=packed(r),
        w=packed(w),
        k=packed(k),
        v=packed(v),
        a=packed(neg_kk),
        b=packed(kka),
        scale=1.0,
        initial_state=initial_state.clone(),
        output_final_state=True,
        cu_seqlens=torch.tensor(  # pyrefly: ignore [bad-argument-type]
            [0, seq_len, 2 * seq_len], dtype=torch.int32, device=device
        ),
        chunk_size=64,
        lower_bound=DECAY_BOUND,
    )
    recurrent_output, recurrent_state = fused_recurrent_rwkv7_e2e(
        r=r,
        w=w,
        k=k,
        v=v,
        a=neg_kk,
        b=kka,
        initial_state=initial_state.clone(),
        output_final_state=True,
    )
    assert chunk_state is not None and recurrent_state is not None
    chunk_output = chunk_output.view_as(recurrent_output)
    for name, chunk_value, recurrent_value, reference_value in (
        ("output", chunk_output, recurrent_output, reference_output),
        ("state", chunk_state, recurrent_state, reference_state),
    ):
        for actual_name, actual_value in (
            ("chunk", chunk_value),
            ("recurrent", recurrent_value),
        ):
            error = (actual_value.float() - reference_value).abs().max()
            assert error < 0.0625, f"{actual_name} {name} vs FP32: {error}"
            print(
                f"PASS: {actual_name} {name} vs FP32 error {error.item():.8g}",
                flush=True,
            )
        error = (recurrent_value.float() - chunk_value.float()).abs().max()
        assert error < 0.0625, f"Recurrent {name}: {error}"
        print(f"PASS: chunk-to-recurrent {name} error {error.item():.8g}", flush=True)

    def split_inputs(start: int, end: int) -> RecurrentInputs:
        return cast(
            RecurrentInputs,
            {
                name: value[:, start:end]
                for name, value in (
                    ("r", r),
                    ("w", w),
                    ("k", k),
                    ("v", v),
                    ("a", neg_kk),
                    ("b", kka),
                )
            },
        )

    def run_chunk(
        inputs: RecurrentInputs, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output, final_state = chunk_rwkv7(
            **inputs,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=None,
            chunk_size=64,
            lower_bound=DECAY_BOUND,
        )
        assert final_state is not None
        return output, final_state

    prefix = split_inputs(0, seq_len - 1)
    next_token = split_inputs(seq_len - 1, seq_len)
    _, recurrent_prefix_state = fused_recurrent_rwkv7_e2e(
        **prefix, initial_state=initial_state.clone(), output_final_state=True
    )
    assert recurrent_prefix_state is not None
    _, chunk_prefix_state = run_chunk(prefix, initial_state.clone())
    for name, initial, run_next in (
        ("recurrent-to-chunk", recurrent_prefix_state, run_chunk),
        (
            "chunk-to-recurrent",
            chunk_prefix_state,
            lambda inputs, state: fused_recurrent_rwkv7_e2e(
                **inputs, initial_state=state, output_final_state=True
            ),
        ),
    ):
        output, transferred_state = run_next(next_token, initial)
        assert transferred_state is not None
        output_error = (output.float() - reference_output[:, -1:]).abs().max()
        state_error = (transferred_state - reference_state).abs().max()
        assert output_error < 0.0625, f"{name} output: {output_error}"
        assert state_error < 0.0625, f"{name} state: {state_error}"
        print(
            f"PASS: {name} output error {output_error.item():.8g}, "
            f"state error {state_error.item():.8g}",
            flush=True,
        )
    print(
        "PASS: tensor-core chunking uses chunk_size=64 and the RWKV7 decay bound",
        flush=True,
    )


if __name__ == "__main__":
    main()
