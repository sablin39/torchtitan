# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare an isolated cuDNN frontend with the KDA backward schedule patch."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from importlib.metadata import distribution
from pathlib import Path


def prepare_frost_overlay(destination: Path) -> None:
    frontend = distribution("nvidia-cudnn-frontend")
    source = Path(frontend.locate_file("cudnn")).resolve()
    kernel = source / "linear_attention/frost/kernel/kda_bprop_f16.py"
    # NVIDIA/cudnn-frontend v1.33.0, e341436356657f797742f58d6b4c731536c7d859.
    upstream_sha256 = "29bbe9b22d8db123a755642b4abea266e03807cb1e8339fa843483a8fa163631"
    if (
        frontend.version != "1.33.0"
        or hashlib.sha256(kernel.read_bytes()).hexdigest() != upstream_sha256
    ):
        raise ValueError(
            "The KDA backward patch requires the cuDNN frontend v1.33.0 source."
        )

    destination = destination.resolve()
    if destination.is_relative_to(source) or (destination / "cudnn").exists():
        raise ValueError(
            "Choose a separate directory without an existing cudnn package."
        )
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary) / "cudnn"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns("__pycache__"))
        patch = Path(__file__).with_name("frost_kda_bprop.patch").resolve()
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
            cwd=temporary,
            check=True,
        )
        staged.rename(destination / "cudnn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, help="Parent directory of the new cudnn package"
    )
    prepare_frost_overlay(parser.parse_args().destination)
