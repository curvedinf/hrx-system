# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile-time attribution and instruction-mix gates.

The compiler emits one pass-report artifact with duration and arena
utilization, and an optional compile report with static/dynamic instruction
mixes. This module turns those documents into deterministic budgets without
executing hardware.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Mapping, Sequence

_MIX_COUNT_FIELDS = (
    "descriptor_count",
    "unknown_count",
    "scalar_alu_count",
    "vector_alu_count",
    "matrix_count",
    "mfma_count",
    "smfmac_count",
    "wmma_count",
    "swmmac_count",
    "dot_count",
    "global_memory_count",
    "global_load_count",
    "global_store_count",
    "buffer_load_count",
    "buffer_store_count",
    "flat_memory_count",
    "local_memory_count",
    "scalar_memory_count",
    "private_memory_count",
    "generic_memory_count",
    "memory_read_unknown_width_count",
    "memory_write_unknown_width_count",
    "atomic_count",
    "branch_count",
    "execution_barrier_count",
    "control_count",
    "conversion_count",
    "cache_count",
    "register_move_count",
)
_MIX_BYTE_FIELDS = (
    "memory_read_byte_count",
    "memory_write_byte_count",
    "global_load_byte_count",
    "global_store_byte_count",
    "buffer_load_byte_count",
    "buffer_store_byte_count",
    "flat_read_byte_count",
    "flat_write_byte_count",
    "local_read_byte_count",
    "local_write_byte_count",
    "scalar_read_byte_count",
    "scalar_write_byte_count",
    "private_read_byte_count",
    "private_write_byte_count",
    "unclassified_read_byte_count",
    "unclassified_write_byte_count",
)
_MIX_FIELDS = _MIX_COUNT_FIELDS + _MIX_BYTE_FIELDS
_MIX_CLASS_FIELDS = tuple(
    field
    for field in _MIX_COUNT_FIELDS
    if field not in ("descriptor_count", "unknown_count")
)


class AttributionError(ValueError):
    """Raised when a compiler attribution document is malformed."""


def summarize_pass_report(document: object) -> dict[str, object]:
    """Aggregates per-pass time and arena attribution."""
    if not isinstance(document, Mapping):
        raise AttributionError("pass report: expected object")
    invocations = document.get("invocations", [])
    if not isinstance(invocations, Sequence) or isinstance(invocations, (str, bytes)):
        raise AttributionError("pass report.invocations: expected array")
    by_pass: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "invocations": 0,
            "changed": 0,
            "duration_ns": 0,
            "arena_used_bytes": 0,
            "arena_reserved_bytes": 0,
        }
    )
    total_duration = 0
    total_used = 0
    total_reserved = 0
    timed = 0
    for index, value in enumerate(invocations):
        if not isinstance(value, Mapping):
            raise AttributionError(f"pass report.invocations[{index}]: expected object")
        path = f"pass report.invocations[{index}]"
        key = value.get("pass")
        if not isinstance(key, str) or not key:
            raise AttributionError(f"{path}.pass: expected nonempty string")
        duration = _unsigned(value.get("duration_ns", 0), f"{path}.duration_ns")
        used = _unsigned(value.get("arena_used_bytes", 0), f"{path}.arena_used_bytes")
        reserved = _unsigned(
            value.get("arena_reserved_bytes", 0), f"{path}.arena_reserved_bytes"
        )
        changed = value.get("changed", False)
        if not isinstance(changed, bool):
            raise AttributionError(f"{path}.changed: expected boolean")
        row = by_pass[key]
        row["invocations"] += 1
        row["changed"] += int(changed)
        row["duration_ns"] += duration
        row["arena_used_bytes"] += used
        row["arena_reserved_bytes"] += reserved
        total_duration += duration
        total_used += used
        total_reserved += reserved
        timed += int(duration > 0)
    rows = [
        {"pass": key, **values}
        for key, values in sorted(
            by_pass.items(), key=lambda item: (-item[1]["duration_ns"], item[0])
        )
    ]
    return {
        "invocation_count": len(invocations),
        "timing_available": timed != 0,
        "total_duration_ns": total_duration,
        "total_arena_used_bytes": total_used,
        "total_arena_reserved_bytes": total_reserved,
        "passes": rows,
        "top_time_pass": rows[0]["pass"] if rows else None,
        "top_memory_pass": (
            max(rows, key=lambda row: (row["arena_used_bytes"], row["pass"]))["pass"]
            if rows
            else None
        ),
    }


def check_budget(
    summary: Mapping[str, object],
    *,
    max_total_ns: int | None = None,
    max_pass_ns: int | None = None,
    max_total_arena_bytes: int | None = None,
    max_pass_arena_bytes: int | None = None,
) -> list[str]:
    """Returns deterministic budget failures; empty means the build is within budget."""
    failures: list[str] = []
    total_ns = _unsigned(summary.get("total_duration_ns", 0), "total_duration_ns")
    total_used = _unsigned(
        summary.get("total_arena_used_bytes", 0), "total_arena_used_bytes"
    )
    if not summary.get("timing_available", False):
        failures.append("timing-unavailable")
    if max_total_ns is not None and total_ns > max_total_ns:
        failures.append(f"total-duration {total_ns}ns exceeds {max_total_ns}ns")
    if max_total_arena_bytes is not None and total_used > max_total_arena_bytes:
        failures.append(f"total-arena {total_used}B exceeds {max_total_arena_bytes}B")
    passes = summary.get("passes", [])
    if not isinstance(passes, Sequence):
        raise AttributionError("summary.passes: expected array")
    for row in passes:
        if not isinstance(row, Mapping):
            raise AttributionError("summary.passes[i]: expected object")
        key = str(row.get("pass"))
        duration = _unsigned(row.get("duration_ns", 0), "duration_ns")
        used = _unsigned(row.get("arena_used_bytes", 0), "arena_used_bytes")
        if max_pass_ns is not None and duration > max_pass_ns:
            failures.append(f"pass {key} duration {duration}ns exceeds {max_pass_ns}ns")
        if max_pass_arena_bytes is not None and used > max_pass_arena_bytes:
            failures.append(f"pass {key} arena {used}B exceeds {max_pass_arena_bytes}B")
    return failures


def summarize_instruction_mix(document: object) -> dict[str, object]:
    """Aggregates static and dynamic instruction mixes from a compile report."""
    if not isinstance(document, Mapping):
        raise AttributionError("compile report: expected object")
    entries = document.get("entries", {})
    if not isinstance(entries, Mapping):
        raise AttributionError("compile report.entries: expected object")
    rows = entries.get("rows", [])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise AttributionError("compile report.entries.rows: expected array")
    static: dict[str, int] = dict.fromkeys(_MIX_FIELDS, 0)
    dynamic: dict[str, int] = dict.fromkeys(_MIX_FIELDS, 0)
    for index, value in enumerate(rows):
        if not isinstance(value, Mapping):
            raise AttributionError(
                f"compile report.entries.rows[{index}]: expected object"
            )
        path = f"compile report.entries.rows[{index}]"
        for target, field in (
            (static, "static_instruction_mix"),
            (dynamic, "dynamic_instruction_mix"),
        ):
            mix = value.get(field, {})
            if mix is None:
                continue
            if not isinstance(mix, Mapping):
                raise AttributionError(f"{path}.{field}: expected object")
            for name in _MIX_FIELDS:
                target[name] += _unsigned(mix.get(name, 0), f"{path}.{field}.{name}")
    static_counts = sum(static[field] for field in _MIX_COUNT_FIELDS)
    static_known = sum(static[field] for field in _MIX_CLASS_FIELDS)
    return {
        "entry_count": len(rows),
        "static": static,
        "dynamic": dynamic,
        "static_known_count": static_known,
        "static_unknown_count": static["unknown_count"],
        "static_unknown_percent": (
            static["unknown_count"] * 100.0 / static_counts if static_counts else 0.0
        ),
        "top_static_classes": sorted(
            ((name, static[name]) for name in _MIX_CLASS_FIELDS if static[name]),
            key=lambda item: (-item[1], item[0]),
        )[:8],
    }


def _unsigned(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AttributionError(f"{field}: expected unsigned integer")
    return value


def bootstrap_confidence_interval(
    values: Sequence[float], *, confidence: float = 0.95, samples: int = 2000
) -> tuple[float, float, float]:
    """Returns a deterministic bootstrap mean confidence interval.

    The bootstrap uses a fixed LCG so a repeated report produces the same
    interval. It is a stability diagnostic, not a replacement for matched
    hardware experiments.
    """
    if not values:
        raise AttributionError("confidence interval: expected at least one sample")
    if not 0 < confidence < 1:
        raise AttributionError("confidence: expected open unit interval")
    if samples <= 0:
        raise AttributionError("samples: expected positive integer")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AttributionError("confidence interval: expected numeric sample")
        if not math.isfinite(value):
            raise AttributionError("confidence interval: expected finite sample")
    mean = sum(values) / len(values)
    state = 0x330E
    boots = []
    for _ in range(samples):
        total = 0.0
        for _ in range(len(values)):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            total += values[state % len(values)]
        boots.append(total / len(values))
    boots.sort()
    lower = boots[max(0, int(((1.0 - confidence) / 2.0) * samples) - 1)]
    upper = boots[min(samples - 1, int((1.0 - (1.0 - confidence) / 2.0) * samples))]
    return mean, lower, upper
