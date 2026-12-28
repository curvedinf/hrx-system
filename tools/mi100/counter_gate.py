# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Hardware-counter extraction and budgets for Loom profile reports.

The benchmark emits raw ``profile_counter`` rows whose payload schema belongs
to the target counter provider. This module deliberately classifies numeric
fields by stable counter-name substrings instead of reproducing that schema.
It supports DRAM/HBM traffic and cache hit/miss accounting without executing
hardware.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping


class CounterError(ValueError):
    """Raised when a counter report is malformed."""


def summarize_counters(rows: Iterable[object]) -> dict[str, object]:
    """Aggregates DRAM traffic and cache hit/miss counters.

    Numeric leaves are visited recursively. Field names containing ``dram`` or
    ``hbm`` contribute traffic bytes; ``hit``/``miss`` contribute cache events.
    The returned ``uncategorized`` list retains numeric fields that did not
    match a known family so new counter names remain visible.
    """
    traffic = defaultdict(int)
    hits = defaultdict(int)
    misses = defaultdict(int)
    uncategorized: list[tuple[str, int]] = []
    row_count = 0
    counter_row_count = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise CounterError("counter rows: expected objects")
        row_count += 1
        if row.get("row") != "profile_counter":
            continue
        counter_row_count += 1
        counter = row.get("counter")
        if not isinstance(counter, Mapping):
            raise CounterError("profile_counter.counter: expected object")
        _visit(counter, "", traffic, hits, misses, uncategorized)
    total_hits = sum(hits.values())
    total_misses = sum(misses.values())
    return {
        "row_count": row_count,
        "counter_row_count": counter_row_count,
        "traffic_bytes": dict(sorted(traffic.items())),
        "cache_hits": dict(sorted(hits.items())),
        "cache_misses": dict(sorted(misses.items())),
        "cache_hit_rate": (
            total_hits / (total_hits + total_misses)
            if total_hits + total_misses
            else 0.0
        ),
        "uncategorized": sorted(uncategorized),
    }


def check_counter_budget(
    summary: Mapping[str, object],
    *,
    max_dram_bytes: int | None = None,
    min_cache_hit_rate: float | None = None,
) -> list[str]:
    """Returns deterministic counter budget failures."""
    failures: list[str] = []
    traffic = summary.get("traffic_bytes", {})
    if not isinstance(traffic, Mapping):
        raise CounterError("summary.traffic_bytes: expected object")
    total_traffic = sum(value for value in traffic.values() if isinstance(value, int))
    if max_dram_bytes is not None and total_traffic > max_dram_bytes:
        failures.append(f"dram-traffic {total_traffic}B exceeds {max_dram_bytes}B")
    hit_rate = summary.get("cache_hit_rate", 0.0)
    if not isinstance(hit_rate, (int, float)):
        raise CounterError("summary.cache_hit_rate: expected number")
    if min_cache_hit_rate is not None and hit_rate < min_cache_hit_rate:
        failures.append(f"cache-hit-rate {hit_rate:.6f} below {min_cache_hit_rate:.6f}")
    return failures


def _visit(
    value: object,
    path: str,
    traffic: defaultdict[str, int],
    hits: defaultdict[str, int],
    misses: defaultdict[str, int],
    uncategorized: list[tuple[str, int]],
) -> None:
    if isinstance(value, Mapping):
        name = value.get("name")
        number = value.get("value")
        if (
            isinstance(name, str)
            and isinstance(number, int)
            and not isinstance(number, bool)
        ):
            _classify(name, number, traffic, hits, misses, uncategorized)
            return
        for key, child in value.items():
            _visit(
                child,
                f"{path}.{key}" if path else str(key),
                traffic,
                hits,
                misses,
                uncategorized,
            )
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _visit(child, f"{path}[{index}]", traffic, hits, misses, uncategorized)
        return
    if isinstance(value, bool) or not isinstance(value, int):
        return
    _classify(path, value, traffic, hits, misses, uncategorized)


def _classify(
    name: str,
    value: int,
    traffic: defaultdict[str, int],
    hits: defaultdict[str, int],
    misses: defaultdict[str, int],
    uncategorized: list[tuple[str, int]],
) -> None:
    name = name.rsplit(".", 1)[-1].lower()
    if "dram" in name or "hbm" in name:
        traffic[name] += value
    elif "hit" in name:
        hits[name] += value
    elif "miss" in name:
        misses[name] += value
    else:
        uncategorized.append((name, value))
