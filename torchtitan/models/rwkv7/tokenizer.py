# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from transformers import AutoTokenizer, PreTrainedTokenizer

from torchtitan.components.tokenizer import BaseTokenizer


class RWKVTokenizer(BaseTokenizer):
    """Use the reference RWKV tokenizer packaged with the HF checkpoint."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config | None = None, *, tokenizer_path: str) -> None:
        super().__init__()
        self.tokenizer = cast(
            PreTrainedTokenizer,
            AutoTokenizer.from_pretrained(
                tokenizer_path, trust_remote_code=True, use_fast=False
            ),
        )
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = cast(int | None, self.tokenizer.eos_token_id)

    def encode(self, *args, **kwargs) -> list[int]:
        text = args[0] if args else kwargs.pop("text", "")
        add_bos = kwargs.pop("add_bos", False)
        add_eos = kwargs.pop("add_eos", False)
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if add_bos and self.bos_id is not None:
            token_ids.insert(0, self.bos_id)
        if add_eos and self.eos_id is not None:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(self, *args, **kwargs) -> str:
        token_ids = args[0] if args else kwargs.pop("token_ids", [])
        return cast(str, self.tokenizer.decode(token_ids, **kwargs))

    def get_vocab_size(self) -> int:
        return len(self.tokenizer)

    def apply_chat_template(self, messages: Sequence[Mapping], **kwargs) -> str:
        conversation = [dict(message) for message in messages]
        return cast(
            str,
            self.tokenizer.apply_chat_template(conversation, tokenize=False, **kwargs),
        )


__all__ = ["RWKVTokenizer"]
