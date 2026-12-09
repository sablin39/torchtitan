# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in override appending SwanLabLogger to metrics.loggers."""

from dataclasses import replace

from torchtitan.config import override
from torchtitan.observability.metrics import MetricsProcessor, SwanLabLogger


@override(
    target=MetricsProcessor.Config,
    description="Enable SwanLab metric logging alongside configured loggers",
)
def swanlab_logging(cfg: MetricsProcessor.Config) -> MetricsProcessor.Config:
    loggers = list(cfg.loggers)
    if not any(isinstance(item, SwanLabLogger.Config) for item in loggers):
        loggers.append(SwanLabLogger.Config())
    return replace(cfg, loggers=loggers)
