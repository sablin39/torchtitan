# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""JIT loader for model-local vectorized CUDA prologue/epilogue KDA kernels."""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
from typing import Any

import torch

_CSRC_PATH = Path(__file__).parent / "csrc" / "kda_fused_ops.cu"
_MOD_CACHE: dict[tuple[int, int], Any] = {}


def load_fused_kda_ops(device: torch.device | None = None) -> Any:
    """Build (cached by arch + source hash) and load kda_fused_ops via TVM-FFI."""
    import tvm_ffi
    import tvm_ffi.cpp

    major, minor = torch.cuda.get_device_capability(device)
    key = (major, minor)
    cached = _MOD_CACHE.get(key)
    if cached is not None:
        return cached

    digest = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:12]
    arch_str = f"{major}.{minor}a"
    gencode = f"compute_{major}{minor}a,code=sm_{major}{minor}a"
    cache_base = Path(
        os.environ.get(
            "TORCH_EXTENSIONS_DIR",
            Path.home() / ".cache" / "torchtitan_kda_fused_ops",
        )
    )
    build_dir = cache_base / f"sm{major}{minor}a_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ.setdefault("TVM_FFI_CUDA_ARCH_LIST", arch_str)

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            lib_path = tvm_ffi.cpp.build(
                name="kda_fused_ops",
                sources=[str(_CSRC_PATH)],
                build_directory=str(build_dir),
                backend="cuda",
                extra_cuda_cflags=[
                    "-O3",
                    "-lineinfo",
                    "--expt-relaxed-constexpr",
                    f"-gencode=arch={gencode}",
                ],
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    mod = tvm_ffi.load_module(str(lib_path))
    _MOD_CACHE[key] = mod
    return mod
