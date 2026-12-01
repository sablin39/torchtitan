# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Download the RWKV7 G1l checkpoints from ModelScope, resuming partial files."""

import argparse
from pathlib import Path

from modelscope_hub import HubApi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/work/models/rwkv7-g1l/source")
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Files downloaded concurrently; use 1 on slow connections",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        help="Exact checkpoint filename to download; default is all four G1l .pth files",
    )
    args = parser.parse_args()
    api = HubApi()
    files = [
        entry.path
        for entry in api.list_repo_files("RWKV/rwkv7-g1", "model")
        if entry.path.startswith("rwkv7-g1l-") and entry.path.endswith(".pth")
    ]
    if args.checkpoint:
        unknown = set(args.checkpoint) - set(files)
        if unknown:
            raise ValueError(f"Unknown G1l checkpoints: {sorted(unknown)}")
        files = args.checkpoint
    if not files:
        raise ValueError("No G1l checkpoints found in RWKV/rwkv7-g1")
    print(f"Downloading {len(files)} G1l checkpoints to {args.output_dir}", flush=True)
    for name in files:
        path = api.download_file(
            "RWKV/rwkv7-g1", "model", name, local_dir=args.output_dir
        )
        print(path, flush=True)


if __name__ == "__main__":
    main()
