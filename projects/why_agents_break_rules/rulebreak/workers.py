"""Runs model jobs on one device, or on several at once with one process and one copy of the model per device.
With `split`, one copy is spread over all devices instead and jobs run one at a time.

The pipeline only calls `map`, which returns results in job order whatever the number of devices. The main process does
all the file writing, so output files, resuming and stamps work the same either way.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from typing import Callable, Iterable, Iterator

import torch

from .config import Config
from .model import LM, pick_device

_worker: tuple[Config, LM] | None = None  # set once in each worker process


def devices(cfg: Config) -> list[str | list[str]]:
    """One entry per model copy; a copy spread over several GPUs has a list."""
    if cfg.gpus == 1:
        return [pick_device(cfg.device)]
    if cfg.device not in ("auto", "cuda"):
        raise SystemExit(f"gpus={cfg.gpus} needs device 'auto' or 'cuda', not {cfg.device!r}")
    if torch.cuda.device_count() < cfg.gpus:
        raise SystemExit(f"gpus={cfg.gpus}, but {torch.cuda.device_count()} CUDA GPU(s) are visible")
    names = [f"cuda:{i}" for i in range(cfg.gpus)]
    return [names] if cfg.split else names


def _load(cfg: Config, device: str | list[str]) -> LM:
    t = time.time()
    lm = LM(cfg.model_id, device, cfg.dtype, cfg.thinking)
    print(f"[model] loaded {cfg.model_id} on {device if isinstance(device, list) else lm.device} ({lm.dtype}) in {time.time() - t:.0f}s", flush=True)
    return lm


def _init(cfg: Config, queue, lock, barrier) -> None:
    global _worker
    with lock:  # one at a time: a single download, and only one copy of the weights in main memory
        _worker = cfg, _load(cfg, queue.get())
    barrier.wait()  # no worker starts early, so time estimates are right and no device is left out


def _call(fn: Callable, job):
    return fn(*_worker, job)


def _info(cfg: Config, lm: LM, _) -> tuple[int, int]:
    return lm.n_layers, lm.d_model


class Workers:
    """`fn(cfg, lm, job)` must be a module-level function, and jobs and results must be picklable."""

    def __init__(self, cfg: Config, names: list[str | list[str]] | None = None):
        names = names or devices(cfg)
        self.cfg, self.n, self.lm, self.pool = cfg, len(names), None, None
        if self.n == 1:
            self.lm = _load(cfg, names[0])
        else:
            ctx = mp.get_context("spawn")  # CUDA does not survive a fork
            queue = ctx.SimpleQueue()
            for name in names:
                queue.put(name)
            self.pool = ProcessPoolExecutor(self.n, ctx, _init, (cfg, queue, ctx.Lock(), ctx.Barrier(self.n)))
        try:
            self.n_layers, self.d_model = list(self.map(_info, range(self.n)))[0]
        except BaseException:
            self.close()
            raise

    def map(self, fn: Callable, jobs: Iterable) -> Iterator:
        """Results in job order. Only a few jobs are queued ahead, so an interruption loses little."""
        if self.pool is None:
            for job in jobs:
                yield fn(self.cfg, self.lm, job)
            return
        jobs = iter(jobs)
        waiting = deque(self.pool.submit(_call, fn, j) for j in islice(jobs, 4 * self.n))
        while waiting:
            result = waiting.popleft().result()
            waiting.extend(self.pool.submit(_call, fn, j) for j in islice(jobs, 1))
            yield result

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
