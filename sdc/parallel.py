"""Ordered thread-pool helpers for instance-level concurrency."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, List, Optional, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def resolve_workers(
    requested: Optional[int] = None,
    cfg: Optional[dict] = None,
    *,
    default: int = 8,
) -> int:
    """Resolve worker count: CLI > env > config > default, clamped to >= 1."""
    if requested is not None:
        return max(1, int(requested))
    env = os.environ.get("SDC_MAX_WORKERS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    if cfg is not None:
        common = cfg.get("common") or {}
        if common.get("max_workers") is not None:
            return max(1, int(common["max_workers"]))
    cpu = os.cpu_count() or default
    return max(1, min(int(default), int(cpu)))


def map_parallel(
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int = 1,
) -> List[R]:
    """Apply ``fn`` to each item; preserve input order.

    ``workers <= 1`` or a single item falls back to a plain loop so dry-run /
    debugging stay deterministic and lock-free.
    """
    if not items:
        return []
    n = max(1, int(workers))
    if n == 1 or len(items) == 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(n, len(items))) as pool:
        return list(pool.map(fn, items))
