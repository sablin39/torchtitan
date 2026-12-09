# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.observability.metrics import (
    MetricsProcessor,
    SwanLabLogger,
    TensorBoardLogger,
)
from torchtitan.trainer import Trainer


@pytest.fixture
def fake_swanlab(monkeypatch):
    client = MagicMock()
    client.has_run.return_value = False
    monkeypatch.setitem(sys.modules, "swanlab", client)
    return client


def test_metrics_run_and_status(fake_swanlab, tmp_path, monkeypatch):
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)
    monkeypatch.delenv("SWANLAB_LOGDIR", raising=False)
    monkeypatch.delenv("SWANLAB_PROJECT_NAME", raising=False)
    monkeypatch.delenv("SWANLAB_PROJ_NAME", raising=False)
    monkeypatch.delenv("SWANLAB_INTERACTIVE", raising=False)

    log_dir = str(tmp_path / "swan")
    metric_logger = SwanLabLogger.Config().build(
        log_dir=log_dir, config_dict={"steps": 10}, tag="train"
    )
    fake_swanlab.Settings.assert_called_once_with(interactive=False)
    fake_swanlab.init.assert_called_once_with(
        project="torchtitan",
        log_dir=log_dir,
        config={"steps": 10},
        settings=fake_swanlab.Settings.return_value,
    )

    run = fake_swanlab.init.return_value
    metric_logger.log({"throughput(tps)": 42, "mfu(%)": 35}, step=2)
    metric_logger.log({"validation/loss": 0.5}, step=2)

    assert run.log.call_args_list[0].args == (
        {"train/throughput(tps)": 42, "train/mfu(%)": 35},
    )
    assert run.log.call_args_list[0].kwargs == {"step": 2}
    assert run.log.call_args_list[1].args == ({"train/validation/loss": 0.5},)
    assert run.log.call_args_list[1].kwargs == {"step": 2}

    metric_logger.close()
    metric_logger.close()
    run.finish.assert_called_once_with(state="success")


def test_env_project_and_log_dir_precedence(fake_swanlab, tmp_path, monkeypatch):
    monkeypatch.setenv("SWANLAB_PROJ_NAME", "env-proj")
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "env-dir"))
    monkeypatch.setenv("SWANLAB_INTERACTIVE", "true")

    SwanLabLogger.Config().build(log_dir=str(tmp_path / "default-dir"))
    fake_swanlab.init.assert_called_once_with(
        project=None,
        log_dir=None,
        config=None,
        settings=None,
    )


def test_failed_run(fake_swanlab, tmp_path):
    metric_logger = SwanLabLogger.Config().build(log_dir=str(tmp_path))
    try:
        raise RuntimeError("training failed")
    except RuntimeError:
        metric_logger.close()
    fake_swanlab.init.return_value.finish.assert_called_once_with(
        state="crashed", error="RuntimeError: training failed"
    )


def test_existing_run_is_not_closed(fake_swanlab, tmp_path):
    existing_run = MagicMock()
    fake_swanlab.has_run.return_value = True
    fake_swanlab.get_run.return_value = existing_run

    metric_logger = SwanLabLogger.Config().build(
        log_dir=str(tmp_path), config_dict={"lr": 1e-3}
    )
    metric_logger.log({"loss": 0.5}, step=1)
    metric_logger.close()

    fake_swanlab.init.assert_not_called()
    existing_run.config.update.assert_called_once_with({"lr": 1e-3})
    existing_run.log.assert_called_once_with({"loss": 0.5}, step=1)
    existing_run.finish.assert_not_called()


@pytest.mark.parametrize("save_for_all_ranks", [False, True])
@pytest.mark.parametrize(
    "parallelism_context, rank, num_runs",
    [
        (SimpleNamespace(pp_enabled=False), 0, 1),
        (SimpleNamespace(pp_enabled=False), 1, 0),
        (SimpleNamespace(pp_enabled=True, world_size=8, pp=2), 4, 1),
        (SimpleNamespace(pp_enabled=True, world_size=8, pp=2), 0, 0),
    ],
)
def test_only_metrics_rank_uses_swanlab(
    fake_swanlab,
    monkeypatch,
    tmp_path,
    save_for_all_ranks,
    parallelism_context,
    rank,
    num_runs,
):
    monkeypatch.setattr("torch.distributed.get_rank", lambda: rank)
    monkeypatch.setattr(
        "torchtitan.observability.metrics._is_v_schedule", lambda _: False
    )
    monkeypatch.setattr(
        "torchtitan.observability.metrics.utils.get_peak_flops", lambda _: 1.0
    )
    result = MetricsProcessor.Config(
        loggers=[TensorBoardLogger.Config(), SwanLabLogger.Config()],
        save_for_all_ranks=save_for_all_ranks,
    ).build(
        device_memory_monitor=SimpleNamespace(
            device_name="unused", reset_peak_stats=lambda: None
        ),
        parallelism_context=parallelism_context,
        dump_folder=str(tmp_path),
        pp_schedule="1F1B",
    )
    for metric_logger in result.loggers:
        metric_logger.log({"loss": 1.0}, step=1)
    assert fake_swanlab.init.call_count == num_runs
    events_files = list(tmp_path.rglob("events.out.tfevents.*"))
    assert len(events_files) == int(save_for_all_ranks or num_runs > 0)
    result.close()


def test_missing_dependency_fails_before_rank_selection(monkeypatch):
    monkeypatch.setitem(sys.modules, "swanlab", None)
    with pytest.raises(ModuleNotFoundError, match="pip install swanlab"):
        SwanLabLogger.Config()


def test_swanlab_logging_override_appends_once(fake_swanlab):
    from torchtitan_recipes.models.kda_moe import kda_moe_debugmodel

    cfg: Trainer.Config = kda_moe_debugmodel()
    cfg.metrics.loggers = [TensorBoardLogger.Config()]
    apply_overrides(
        OverrideConfig(
            imports=["torchtitan_recipes.overrides.swanlab_logging.swanlab_logging"]
        ),
        cfg,
    )
    assert [type(item) for item in cfg.metrics.loggers] == [
        TensorBoardLogger.Config,
        SwanLabLogger.Config,
    ]
    # Re-applying does not duplicate SwanLabLogger.Config.
    apply_overrides(
        OverrideConfig(
            imports=["torchtitan_recipes.overrides.swanlab_logging.swanlab_logging"]
        ),
        cfg,
    )
    assert [type(item) for item in cfg.metrics.loggers] == [
        TensorBoardLogger.Config,
        SwanLabLogger.Config,
    ]


def test_offline_tracking_store(tmp_path, monkeypatch):
    swanlab = pytest.importorskip("swanlab")
    monkeypatch.setenv("SWANLAB_MODE", "offline")
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)
    monkeypatch.delenv("SWANLAB_LOGDIR", raising=False)
    monkeypatch.delenv("SWANLAB_PROJ_NAME", raising=False)
    monkeypatch.setenv("SWANLAB_PROJECT_NAME", "torchtitan-unit-test")

    log_dir = tmp_path / "swan_offline"
    metric_logger = SwanLabLogger.Config().build(
        log_dir=str(log_dir), config_dict={"training": {"steps": 3}}
    )
    metric_logger.log({"loss": 1.25, "mfu(%)": 42}, step=1)
    metric_logger.log({"validation_metrics/nll": 0.6}, step=1)
    metric_logger.log({"loss": 0.75}, step=3)
    metric_logger.close()

    assert not swanlab.has_run()
    run_files = list(log_dir.rglob("*.swanlab"))
    assert len(run_files) == 1
    config_files = list(log_dir.rglob("config.yaml"))
    assert len(config_files) == 1
    assert "steps: 3" in config_files[0].read_text()
