# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-local fused Blackwell tcgen05+TMEM GQA-KDA kernels."""

from .driver import fused_kda_backward, fused_kda_forward
from .ops import load_fused_kda_ops

__all__ = [
    "fused_kda_backward",
    "fused_kda_forward",
    "load_fused_kda_ops",
]
