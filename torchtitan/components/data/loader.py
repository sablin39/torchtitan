# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grain-backed TorchTitan dataloader."""

import queue
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import grain.python as grain
import torch
import torch.multiprocessing as mp
from grain import experimental as grain_experimental
from torch.distributed.checkpoint.stateful import Stateful
from torchtitan.components.data.collators import Collator, TextCollator
from torchtitan.components.data.dataset import DatasetConfig

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
from torchtitan.components.data.types import (
    DatasetBuildContext,
    DatasetIterationPolicy,
    TokenizedTrainingMicrobatch,
    TrainingMicrobatch,
)
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer
from torchtitan.config import Configurable


# NOTE: This class deliberately inherits from `Exception` and not `StopIteration`.
# According to PEP 479, raising a `StopIteration` or its subclass from within a
# generator will wrap it in a `RuntimeError`. Since this exception is designed
# to be raised from a generator-based dataloader and caught by the training loop,
# inheriting from `StopIteration` would make it uncatchable and would crash the
# program.
# See: https://peps.python.org/pep-0479/
class DataloaderExhaustedError(Exception):
    """An exception that indicates dataloader exhaustion."""

    pass


class BaseDataLoader(Stateful, ABC, Configurable):
    """Enforces the `Stateful`, `state_dict()`, and `load_state_dict()` contract."""

    max_num_documents: int | None = None

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        max_num_documents: int | None = None
        """Maximum non-padding document segments in one local token microbatch."""
        num_mtp_layers: int = 0
        """Model-derived MTP depth used while preparing token counts."""

        def __post_init__(self) -> None:
            if self.num_mtp_layers < 0:
                raise ValueError("num_mtp_layers must be non-negative")
            if self.max_num_documents is not None and self.max_num_documents <= 0:
                raise ValueError("max_num_documents must be positive")

    @abstractmethod
    def __iter__(self) -> Iterator[TrainingMicrobatch]:
        ...

    def close(self) -> None:
        pass


def _build_inner_grain_iterator(
    config: "GrainDataLoader.Config",
    *,
    dp_world_size: int,
    dp_rank: int,
    tokenizer: BaseTokenizer,
    max_context_length: int,
    num_tokens_per_microbatch: int,
    vision_processor: VisionProcessor | None,
) -> grain.DatasetIterator[TrainingMicrobatch]:
    read_options = config.read_options
    context = DatasetBuildContext(
        tokenizer=tokenizer,
        max_context_length=max_context_length,
        num_tokens_per_microbatch=num_tokens_per_microbatch,
        read_options=read_options,
        max_num_documents=config.max_num_documents,
        num_mtp_layers=config.num_mtp_layers,
        per_sample_pad_multiple=config.per_sample_pad_multiple,
        vision_processor=vision_processor,
    )
    dataset_iteration_policy = DatasetIterationPolicy(
        seed=config.seed,
        shuffle=config.shuffle,
        repeat=config.repeat,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        streaming_shuffle_buffer_size=config.streaming_shuffle_buffer_size,
    )
    dataset = config.dataset.build(
        context=context,
        dataset_iteration_policy=dataset_iteration_policy,
    )
    collator = config.collator.build(context=context)
    if isinstance(dataset, grain.MapDataset):
        dataset = dataset.to_iter_dataset(read_options=read_options)
    dataset = dataset.batch(
        collator.num_rows_per_microbatch(),
        drop_remainder=config.repeat,
        batch_fn=collator,
    )
    return iter(dataset)


def _subprocess_prefetch_worker(
    config: "GrainDataLoader.Config",
    dp_world_size: int,
    dp_rank: int,
    tokenizer_path: str | None,
    tokenizer_obj: BaseTokenizer | None,
    max_context_length: int,
    num_tokens_per_microbatch: int,
    vision_processor: VisionProcessor | None,
    initial_state: dict[str, Any] | None,
    shm_i64: torch.Tensor,
    shm_mask: torch.Tensor,
    free_slots: Any,
    out_queue: Any,
    stop_event: Any,
) -> None:
    """Run the Grain pipeline in an isolated OS process to avoid Python GIL stalls."""
    inner_iter = None
    try:
        tokenizer = (
            HuggingFaceTokenizer(tokenizer_path=tokenizer_path)
            if tokenizer_path is not None
            else tokenizer_obj
        )
        assert tokenizer is not None
        inner_iter = _build_inner_grain_iterator(
            config,
            dp_world_size=dp_world_size,
            dp_rank=dp_rank,
            tokenizer=tokenizer,
            max_context_length=max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch,
            vision_processor=vision_processor,
        )
        if initial_state is not None:
            inner_iter.set_state(initial_state)
        while not stop_event.is_set():
            try:
                element = next(inner_iter)
            except StopIteration:
                out_queue.put(("stop", None, None))
                break
            state = inner_iter.get_state()
            if (
                isinstance(element, TokenizedTrainingMicrobatch)
                and not element.model_kwargs
                and element.input.shape == (num_tokens_per_microbatch,)
            ):
                slot = None
                while not stop_event.is_set():
                    try:
                        slot = free_slots.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue
                if slot is None:
                    break
                shm_i64[slot, 0].copy_(element.input)
                shm_i64[slot, 1].copy_(element.labels)
                shm_i64[slot, 2].copy_(element.positions)
                shm_mask[slot].copy_(element.padding_mask)
                meta = (
                    slot,
                    element.loss_token_counts.tolist(),
                    element.loss_token_counts.dtype,
                    element.routing_token_counts.tolist(),
                    element.routing_token_counts.dtype,
                )
                while not stop_event.is_set():
                    try:
                        out_queue.put(("slot", meta, state), timeout=0.1)
                        break
                    except queue.Full:
                        continue
            else:
                while not stop_event.is_set():
                    try:
                        out_queue.put(("item", element, state), timeout=0.1)
                        break
                    except queue.Full:
                        continue
    except Exception as exc:  # pragma: no cover - propagated to parent
        try:
            out_queue.put(("error", exc, None), timeout=1.0)
        except Exception:
            pass
    finally:
        if inner_iter is not None:
            inner_iter.close()


class _SubprocessPrefetchIterator(Iterator[TrainingMicrobatch]):
    """Checkpointable single-worker subprocess prefetcher for GrainDataLoader."""

    def __init__(
        self,
        *,
        config: "GrainDataLoader.Config",
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        vision_processor: VisionProcessor | None,
    ) -> None:
        self._config = config
        self._dp_world_size = dp_world_size
        self._dp_rank = dp_rank
        self._tokenizer = tokenizer
        self._tokenizer_path = (
            tokenizer.tokenizer_path
            if isinstance(tokenizer, HuggingFaceTokenizer)
            else None
        )
        self._max_context_length = max_context_length
        self._num_tokens_per_microbatch = num_tokens_per_microbatch
        self._vision_processor = vision_processor
        self._prefetch_size = max(1, config.num_prefetch_microbatches)
        self._num_slots = self._prefetch_size + 2
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._queue: Any = None
        self._free_slots: Any = None
        self._shm_i64: torch.Tensor | None = None
        self._shm_mask: torch.Tensor | None = None
        self._pin_i64: torch.Tensor | None = None
        self._pin_mask: torch.Tensor | None = None
        self._pin_cursor: int = 0
        self._stop_event: Any = None
        self._initial_state: dict[str, Any] | None = None
        self._last_state: dict[str, Any] | None = None
        self._closed = False

    def _start_worker(self) -> None:
        if self._proc is not None:
            return
        self._shm_i64 = torch.empty(
            (self._num_slots, 3, self._num_tokens_per_microbatch),
            dtype=torch.int64,
        ).share_memory_()
        self._shm_mask = torch.empty(
            (self._num_slots, self._num_tokens_per_microbatch),
            dtype=torch.bool,
        ).share_memory_()
        pin = torch.accelerator.is_available()
        self._pin_i64 = torch.empty(
            (self._num_slots, 3, self._num_tokens_per_microbatch),
            dtype=torch.int64,
            pin_memory=pin,
        )
        self._pin_mask = torch.empty(
            (self._num_slots, self._num_tokens_per_microbatch),
            dtype=torch.bool,
            pin_memory=pin,
        )
        self._pin_cursor = 0
        self._free_slots = self._ctx.Queue(maxsize=self._num_slots)
        for s in range(self._num_slots):
            self._free_slots.put(s)
        self._queue = self._ctx.Queue(maxsize=self._prefetch_size)
        self._stop_event = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_subprocess_prefetch_worker,
            args=(
                self._config,
                self._dp_world_size,
                self._dp_rank,
                self._tokenizer_path,
                None if self._tokenizer_path is not None else self._tokenizer,
                self._max_context_length,
                self._num_tokens_per_microbatch,
                self._vision_processor,
                self._initial_state,
                self._shm_i64,
                self._shm_mask,
                self._free_slots,
                self._queue,
                self._stop_event,
            ),
            daemon=True,
            name=f"grain-mp-prefetch-rank{self._dp_rank}",
        )
        self._proc.start()

    def _stop_worker(self) -> None:
        if self._proc is None:
            return
        if self._stop_event is not None:
            self._stop_event.set()
        for q in (self._queue, self._free_slots):
            if q is not None:
                while True:
                    try:
                        q.get_nowait()
                    except Exception:
                        break
        self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
        for q in (self._queue, self._free_slots):
            if q is not None:
                q.close()
                q.join_thread()
        self._proc = None
        self._queue = None
        self._free_slots = None
        self._shm_i64 = None
        self._shm_mask = None
        self._pin_i64 = None
        self._pin_mask = None
        self._stop_event = None

    def __iter__(self) -> "_SubprocessPrefetchIterator":
        return self

    def __next__(self) -> TrainingMicrobatch:
        if self._closed:
            raise ValueError("Attempting to use a closed iterator.")
        self._start_worker()
        kind, payload, state = self._queue.get()
        if kind == "slot":
            assert (
                self._shm_i64 is not None
                and self._shm_mask is not None
                and self._pin_i64 is not None
                and self._pin_mask is not None
            )
            slot, ltc_vals, ltc_dtype, rtc_vals, rtc_dtype = payload
            p_slot = self._pin_cursor
            self._pin_cursor = (p_slot + 1) % self._num_slots
            self._pin_i64[p_slot].copy_(self._shm_i64[slot])
            self._pin_mask[p_slot].copy_(self._shm_mask[slot])
            self._free_slots.put(slot)
            mb = TokenizedTrainingMicrobatch(
                input=self._pin_i64[p_slot, 0],
                labels=self._pin_i64[p_slot, 1],
                positions=self._pin_i64[p_slot, 2],
                padding_mask=self._pin_mask[p_slot],
                loss_token_counts=torch.tensor(ltc_vals, dtype=ltc_dtype),
                routing_token_counts=torch.tensor(rtc_vals, dtype=rtc_dtype),
            )
            self._last_state = state
            return mb
        if kind == "item":
            self._last_state = state
            return payload
        if kind == "stop":
            self._stop_worker()
            raise StopIteration
        self._stop_worker()
        raise payload

    def get_state(self) -> dict[str, Any]:
        if self._last_state is not None:
            return self._last_state
        if self._initial_state is not None:
            return self._initial_state
        inner = _build_inner_grain_iterator(
            self._config,
            dp_world_size=self._dp_world_size,
            dp_rank=self._dp_rank,
            tokenizer=self._tokenizer,
            max_context_length=self._max_context_length,
            num_tokens_per_microbatch=self._num_tokens_per_microbatch,
            vision_processor=self._vision_processor,
        )
        try:
            self._last_state = inner.get_state()
            return self._last_state
        finally:
            inner.close()

    def set_state(self, state: dict[str, Any]) -> None:
        self._stop_worker()
        self._initial_state = state
        self._last_state = state

    def close(self) -> None:
        self._closed = True
        self._stop_worker()


class GrainDataLoader(BaseDataLoader):
    """Batches and checkpoints one composed Grain dataset graph."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset: DatasetConfig
        per_sample_pad_multiple: int = 1
        """Pad each emitted document segment to this multiple after shifting labels
        and splitting. 1 leaves lengths unchanged; larger values require
        document-aware packing."""
        collator: Collator.Config = field(default_factory=TextCollator.Config)
        seed: int = 42
        shuffle: bool = True
        repeat: bool = True
        streaming_shuffle_buffer_size: int = 1_000
        """Streaming rows retained per rank for approximate shuffling."""
        read_options: grain.ReadOptions = field(default_factory=grain.ReadOptions)
        """Concurrent indexed reads used when a `MapDataset` becomes an `IterDataset`."""
        num_prefetch_microbatches: int = 2
        """Collated microbatches queued per rank for trainer consumption."""
        use_multiprocess_prefetch: bool = False
        """Run Grain prefetching in a dedicated child process to avoid Python GIL
        contention with the main training thread."""

        def __post_init__(self) -> None:
            BaseDataLoader.Config.__post_init__(self)
            if self.per_sample_pad_multiple < 1:
                raise ValueError("per_sample_pad_multiple must be positive")
            if self.per_sample_pad_multiple == 1:
                return
            if self.max_num_documents is None:
                raise ValueError(
                    "per_sample_pad_multiple requires max_num_documents so documents "
                    "are emitted as separate segments."
                )
            if not isinstance(self.dataset, ConcatThenSplitPackingConfig):
                raise ValueError(
                    "per_sample_pad_multiple requires ConcatThenSplitPackingConfig."
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        vision_processor: VisionProcessor | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        # Validate the run policy.
        # TODO(data-finite-dp): Support finite distributed datasets with a global
        # remainder policy. Simple map datasets can truncate or pad before DP
        # sharding; filtered, mixed, packed, and streaming datasets need coordinated
        # exhaustion so every rank runs the same number of steps.
        if dp_world_size > 1 and not config.repeat:
            raise ValueError(
                "repeat=False with data parallelism can exhaust ranks at different "
                "steps and hang collectives; use repeat=True with a trainer-"
                "controlled step count"
            )
        self._dp_world_size = dp_world_size
        self._rank_id = f"dp_rank_{dp_rank}"
        self.max_num_documents = config.max_num_documents

        if config.use_multiprocess_prefetch:
            self._iterator: Any = _SubprocessPrefetchIterator(
                config=config,
                dp_world_size=dp_world_size,
                dp_rank=dp_rank,
                tokenizer=tokenizer,
                max_context_length=max_context_length,
                num_tokens_per_microbatch=num_tokens_per_microbatch,
                vision_processor=vision_processor,
            )
            return

        # Build the dataset graph and collator.
        read_options = config.read_options
        context = DatasetBuildContext(
            tokenizer=tokenizer,
            max_context_length=max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch,
            read_options=read_options,
            max_num_documents=config.max_num_documents,
            num_mtp_layers=config.num_mtp_layers,
            per_sample_pad_multiple=config.per_sample_pad_multiple,
            vision_processor=vision_processor,
        )
        dataset_iteration_policy = DatasetIterationPolicy(
            seed=config.seed,
            shuffle=config.shuffle,
            repeat=config.repeat,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            streaming_shuffle_buffer_size=config.streaming_shuffle_buffer_size,
        )

        dataset = config.dataset.build(
            context=context,
            dataset_iteration_policy=dataset_iteration_policy,
        )
        collator = config.collator.build(context=context)

        # TODO(data-multiprocessing): CPU-heavy processing should use multiple
        # processes rather than only threads. Grain can divide map-style data among
        # workers, but packing and mixing map data with a stream produce an iterable
        # before the loader sees it. Investigate an earlier boundary where one
        # shared worker pool processes samples, instead of creating a pool per
        # dataset or packing per worker.
        if isinstance(dataset, grain.MapDataset):
            dataset = dataset.to_iter_dataset(read_options=read_options)

        # Group and collate samples into training microbatches. ``batch`` and
        # ``batch_fn`` are names from Grain's API.
        dataset = dataset.batch(
            collator.num_rows_per_microbatch(),
            drop_remainder=config.repeat,
            batch_fn=collator,
        )

        # Queue completed microbatches while the trainer consumes the previous one.
        dataset = grain_experimental.ThreadPrefetchIterDataset(
            dataset, prefetch_buffer_size=config.num_prefetch_microbatches
        )
        self._iterator = iter(dataset)

    def __iter__(self) -> Iterator[TrainingMicrobatch]:
        return self._iterator

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "dp_world_size": self._dp_world_size,
            self._rank_id: self._iterator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        if state_dict["version"] != 1:
            raise ValueError(
                f"unsupported GrainDataLoader state version {state_dict['version']}"
            )
        if state_dict["dp_world_size"] != self._dp_world_size:
            raise ValueError(
                "cannot resume after changing the effective data-parallel degree"
            )
        if self._rank_id not in state_dict:
            raise ValueError(
                f"checkpoint is missing dataloader state for {self._rank_id}"
            )
        try:
            self._iterator.set_state(state_dict[self._rank_id])
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._iterator.close()
