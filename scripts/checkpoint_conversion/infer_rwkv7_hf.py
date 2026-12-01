# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run greedy inference on converted RWKV7 HF checkpoints using rwkv7-ops."""

import argparse
from pathlib import Path
from typing import cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument(
        "--prompt", action="append", help="Raw continuation prompt; repeatable"
    )
    parser.add_argument("--question", default="What is 2+2?")
    parser.add_argument(
        "--mode", choices=("all", "continuation", "chat", "think"), default="all"
    )
    parser.add_argument(
        "--suffix",
        default="<think></think>",
        help="Appended to raw prompts and the preserved Bot chat template (default: <think></think>)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        raise ValueError(f"Model directory does not exist: {args.model_dir}")
    torch.manual_seed(args.seed)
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
    print(f"Loaded {type(model).__name__} from {args.model_dir}")
    for prompt in args.prompt or (
        ["The capital of France is"] if args.mode in ("all", "continuation") else []
    ):
        run(prompt, tokenizer, model, "", args.max_new_tokens)
    if args.mode in ("all", "chat"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        run(prompt, tokenizer, model, args.suffix, args.max_new_tokens)
    if args.mode in ("all", "think"):
        run(
            f"User: {args.question} (think)\n\nAssistant:",
            tokenizer,
            model,
            "<think",
            args.max_new_tokens,
        )


@torch.inference_mode()
def run(prompt, tokenizer, model, suffix: str, max_new_tokens: int) -> None:
    prompt = prompt.rstrip() + suffix
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    text = tokenizer.decode(
        generated[0, input_ids.shape[1] :], skip_special_tokens=True
    )
    print(f"PROMPT: {prompt!r}\nOUTPUT: {text!r}\n", flush=True)


if __name__ == "__main__":
    main()
