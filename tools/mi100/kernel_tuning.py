# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Deterministic target-aware kernel schedule tuning.

The module is deliberately pure so candidate generation, table validation and
selection can run on CPU build infrastructure. Measurements calibrate the
tables offline; the resulting validated rows are the stable contract that a
target or JIT consumer can load. Unknown feature classes always resolve to a
deterministic fallback schedule.
"""

from __future__ import annotations

import itertools
import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

TUNING_TABLE_VERSION = 1
TUNING_TABLE_KIND = "loom.mi100.kernel_tuning"

COST_COEFFICIENT_KEYS = ("fixed_ns", "instruction_ns", "memory_ns", "sync_ns")
IDLE_VALUES = ("unknown", "none", "")
ELEMENT_BITS = {"f32": 32, "f16": 16, "bf16": 16, "i8": 8, "i32": 32, "i64": 64}


class TuningError(ValueError):
    """Raised when a tuning table or observation is malformed."""


@dataclass(frozen=True)
class Schedule:
    """One concrete schedule point in the target search space."""

    workgroup_threads: int = 64
    vector_width: int = 4
    unroll: int = 1
    pipeline_depth: int = 2
    prefetch_distance: int = 1
    split_k: int = 1
    tile_m: int = 0
    tile_n: int = 0
    tile_k: int = 0
    register_budget: int = 128
    collective: str = "none"
    memory_space: str = "global"
    memory_layout: str = "row_major"

    def key(self) -> tuple[object, ...]:
        return (
            self.workgroup_threads,
            self.vector_width,
            self.unroll,
            self.pipeline_depth,
            self.prefetch_distance,
            self.split_k,
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.register_budget,
            self.collective,
            self.memory_space,
            self.memory_layout,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "workgroup_threads": self.workgroup_threads,
            "vector_width": self.vector_width,
            "unroll": self.unroll,
            "pipeline_depth": self.pipeline_depth,
            "prefetch_distance": self.prefetch_distance,
            "split_k": self.split_k,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "register_budget": self.register_budget,
            "collective": self.collective,
            "memory_space": self.memory_space,
            "memory_layout": self.memory_layout,
        }

    @classmethod
    def from_json(cls, value: object) -> "Schedule":
        if not isinstance(value, Mapping):
            raise TuningError("schedule: expected object")
        try:
            schedule = cls(
                workgroup_threads=_positive_int(
                    value.get("workgroup_threads", 64), "workgroup_threads"
                ),
                vector_width=_positive_int(
                    value.get("vector_width", 4), "vector_width"
                ),
                unroll=_positive_int(value.get("unroll", 1), "unroll"),
                pipeline_depth=_nonnegative_int(
                    value.get("pipeline_depth", 2), "pipeline_depth"
                ),
                prefetch_distance=_positive_int(
                    value.get("prefetch_distance", 1), "prefetch_distance"
                ),
                split_k=_positive_int(value.get("split_k", 1), "split_k"),
                tile_m=_nonnegative_int(value.get("tile_m", 0), "tile_m"),
                tile_n=_nonnegative_int(value.get("tile_n", 0), "tile_n"),
                tile_k=_nonnegative_int(value.get("tile_k", 0), "tile_k"),
                register_budget=_positive_int(
                    value.get("register_budget", 128), "register_budget"
                ),
                collective=_identifier(value.get("collective", "none")),
                memory_space=_identifier(value.get("memory_space", "global")),
                memory_layout=_identifier(value.get("memory_layout", "row_major")),
            )
        except TuningError as error:
            raise TuningError(f"schedule.{error}") from error
        if schedule.vector_width not in (1, 2, 4, 8, 16):
            raise TuningError("schedule.vector_width: unsupported width")
        if schedule.unroll not in (1, 2, 4, 8):
            raise TuningError("schedule.unroll: unsupported factor")
        if schedule.pipeline_depth > 8:
            raise TuningError("schedule.pipeline_depth: unsupported depth")
        if schedule.prefetch_distance > 16:
            raise TuningError("schedule.prefetch_distance: unsupported distance")
        if schedule.split_k not in (1, 2, 4, 8, 16):
            raise TuningError("schedule.split_k: unsupported factor")
        if schedule.register_budget > 256:
            raise TuningError("schedule.register_budget: unsupported budget")
        if schedule.memory_layout not in ("row_major", "column_major", "blocked"):
            raise TuningError("schedule.memory_layout: unsupported layout")
        if (schedule.tile_m == 0) != (schedule.tile_n == 0) or (
            schedule.tile_m == 0
        ) != (schedule.tile_k == 0):
            raise TuningError("schedule.tile_*: incomplete matrix tile")
        return schedule


@dataclass(frozen=True)
class MatrixTile:
    """One matrix-contraction tile and split-K choice."""

    m: int
    n: int
    k: int
    split_k: int
    stage_count: int

    def key(self) -> tuple[int, ...]:
        return (self.m, self.n, self.k, self.split_k, self.stage_count)

    def to_json(self) -> dict[str, object]:
        return {
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "split_k": self.split_k,
            "stage_count": self.stage_count,
        }


def matrix_tiles(
    m: int,
    n: int,
    k: int,
    *,
    max_workgroup_threads: int = 256,
    max_candidates: int = 64,
) -> list[MatrixTile]:
    """Enumerates deterministic matrix tile and split-K candidates.

    Candidates are ranked by a reuse-first heuristic (larger inner tiles and
    deeper staging first), then by a stable key. The caller validates a tile
    against the target's legal MFMA shapes before emitting it.
    """
    if m <= 0 or n <= 0 or k <= 0 or max_candidates <= 0:
        raise TuningError("matrix tile dimensions must be positive")
    tiles: list[MatrixTile] = []
    for tile_m in (8, 16, 32, 64, 128):
        if tile_m > m:
            continue
        for tile_n in (8, 16, 32, 64, 128):
            if tile_n > n:
                continue
            if tile_m * tile_n > max_workgroup_threads:
                continue
            for tile_k in (8, 16, 32):
                if tile_k > k:
                    continue
                for split_k in (1, 2, 4, 8):
                    if split_k * tile_k > k:
                        continue
                    for stage_count in (1, 2, 3):
                        tiles.append(
                            MatrixTile(tile_m, tile_n, tile_k, split_k, stage_count)
                        )
    tiles.sort(
        key=lambda tile: (
            -(tile.m * tile.n * tile.k),
            -(tile.m * tile.n),
            tile.split_k,
            -tile.stage_count,
            tile.key(),
        )
    )
    return tiles[:max_candidates]


def extract_features(
    report: Mapping[str, object], entry_index: int = 0
) -> dict[str, object]:
    """Extracts stable computational, shape, layout and quantization features.

    Fusion rows are authoritative when present. Otherwise the feature is
    inferred conservatively from the entry instruction mix and workload so an
    unseen report still receives the deterministic fallback.
    """
    if report.get("kind") != "loom.compile_report":
        raise TuningError("report: expected a Loom compile report")
    target_family = _identifier(report.get("target_family", "unknown"))
    target_key = _identifier(report.get("target_key", "unknown"))
    entries = report.get("entries", {})
    if not isinstance(entries, Mapping):
        raise TuningError("report.entries: expected object")
    rows = entries.get("rows", [])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TuningError("report.entries.rows: expected array")
    if entry_index < 0 or entry_index >= len(rows):
        raise TuningError("entry_index: out of range")
    entry = rows[entry_index]
    if not isinstance(entry, Mapping):
        raise TuningError("report.entries.rows[i]: expected object")
    mix = entry.get("static_instruction_mix", {})
    mix = mix if isinstance(mix, Mapping) else {}
    workload = entry.get("workload", report.get("workload", {}))
    workload = workload if isinstance(workload, Mapping) else {}
    fusion = report.get("fusion", {})
    fusion = fusion if isinstance(fusion, Mapping) else {}
    fusion_rows = fusion.get("rows", [])
    fusion_rows = fusion_rows if isinstance(fusion_rows, Sequence) else []
    idiom = _infer_idiom(mix, fusion_rows)
    quantization = _infer_quantization(entry, fusion_rows)
    threads = _workgroup_threads(workload)
    vector_width = _infer_vector_width(entry)
    shape = _shape_class(workload)
    return {
        "target_family": target_family,
        "target_key": target_key,
        "idiom": idiom,
        "match": _match_class(idiom, fusion_rows),
        "shape_class": shape,
        "element": _element_type(entry),
        "quantization": quantization,
        "workgroup_threads": threads,
        "vector_width": vector_width,
        "matrix": bool(mix.get("matrix_count", 0) or mix.get("mfma_count", 0)),
        "collective": bool(entry.get("collective_count", 0)),
    }


def generate_candidates(
    features: Mapping[str, object],
    *,
    max_workgroup_threads: int = 1024,
    max_candidates: int = 256,
) -> list[Schedule]:
    """Generates a bounded deterministic schedule space for one feature class."""
    if max_candidates <= 0:
        raise TuningError("max_candidates: expected a positive integer")
    threads = _positive_int(features.get("workgroup_threads", 64), "workgroup_threads")
    thread_options = sorted(
        {
            option
            for option in (32, 64, 128, 256, 512, 1024)
            if option <= min(max_workgroup_threads, max(threads, 32))
        }
    )
    element = str(features.get("element", "unknown"))
    bits = ELEMENT_BITS.get(element, 32)
    max_lanes = max(1, 128 // bits)
    vector_options = sorted({width for width in (1, 2, 4, 8, 16) if width <= max_lanes})
    unroll_options = [1, 2, 4, 8]
    pipeline_options = [0, 1, 2, 3]
    prefetch_options = [1, 2]
    register_options = [64, 128, 256]
    layout_options = ["row_major", "column_major"]
    matrix = bool(features.get("matrix", False))
    split_options = [1, 2, 4, 8] if matrix else [1]
    tile_options = [(16, 16, 16), (32, 32, 8), (64, 64, 8)] if matrix else [(0, 0, 0)]
    collective_options = (
        ["auto", "one_stage", "two_stage"] if features.get("collective") else ["none"]
    )
    memory_options = ["global", "workgroup"] if matrix else ["global"]
    candidates: list[Schedule] = []
    for values in itertools.product(
        thread_options,
        vector_options,
        unroll_options,
        pipeline_options,
        prefetch_options,
        split_options,
        tile_options,
        register_options,
        collective_options,
        memory_options,
        layout_options,
    ):
        candidates.append(
            Schedule(
                workgroup_threads=values[0],
                vector_width=values[1],
                unroll=values[2],
                pipeline_depth=values[3],
                prefetch_distance=values[4],
                split_k=values[5],
                tile_m=values[6][0],
                tile_n=values[6][1],
                tile_k=values[6][2],
                register_budget=values[7],
                collective=values[8],
                memory_space=values[9],
                memory_layout=values[10],
            )
        )
    candidates.sort(
        key=lambda schedule: (_schedule_rank(schedule, features), schedule.key())
    )
    return candidates[:max_candidates]


def validate_table(table: object) -> dict[str, object]:
    """Validates a versioned tuning table and returns its normalized rows."""
    if not isinstance(table, Mapping):
        raise TuningError("tuning table: expected object")
    if table.get("kind") != TUNING_TABLE_KIND:
        raise TuningError("tuning table: unexpected kind")
    if table.get("version") != TUNING_TABLE_VERSION:
        raise TuningError("tuning table: unsupported version")
    target_family = _identifier(table.get("target_family"))
    target_key = _identifier(table.get("target_key"))
    rows_value = table.get("rows", [])
    if not isinstance(rows_value, Sequence) or isinstance(rows_value, (str, bytes)):
        raise TuningError("tuning table.rows: expected array")
    rows = []
    fallback_count = 0
    for index, value in enumerate(rows_value):
        if not isinstance(value, Mapping):
            raise TuningError(f"tuning table.rows[{index}]: expected object")
        path = f"tuning table.rows[{index}]"
        schedule_value = value.get("schedule")
        schedule = (
            schedule_value
            if isinstance(schedule_value, Schedule)
            else Schedule.from_json(schedule_value)
        )
        row = {
            "target_family": _identifier(value.get("target_family", "*"), path),
            "target_key": _identifier(value.get("target_key", "*"), path),
            "idiom": _identifier(value.get("idiom", "*"), path),
            "match": _identifier(value.get("match", "*"), path),
            "shape_class": _identifier(value.get("shape_class", "*"), path),
            "schedule": schedule,
            "sample_count": _nonnegative_int(value.get("sample_count", 0), path),
            "median_gain_ns": _finite(value.get("median_gain_ns", 0.0), path),
            "confidence": _unit_interval(value.get("confidence", 0.0), path),
            "source": _identifier(value.get("source", "unknown"), path),
        }
        if all(
            row[field] == "*"
            for field in (
                "idiom",
                "match",
                "shape_class",
                "target_family",
                "target_key",
            )
        ):
            fallback_count += 1
        rows.append(row)
    if fallback_count != 1:
        raise TuningError("tuning table: expected exactly one wildcard fallback row")
    coefficients = table.get("cost_coefficients", {})
    if not isinstance(coefficients, Mapping):
        raise TuningError("tuning table.cost_coefficients: expected object")
    missing = [key for key in COST_COEFFICIENT_KEYS if key not in coefficients]
    if missing:
        raise TuningError(
            "tuning table.cost_coefficients: missing " + ", ".join(missing)
        )
    for key in COST_COEFFICIENT_KEYS:
        value = _finite(coefficients[key], f"tuning table.cost_coefficients.{key}")
        if value < 0.0:
            raise TuningError(
                f"tuning table.cost_coefficients.{key}: expected non-negative number"
            )
    return {
        "kind": TUNING_TABLE_KIND,
        "version": TUNING_TABLE_VERSION,
        "target_family": target_family,
        "target_key": target_key,
        "cost_coefficients": dict(coefficients),
        "rows": rows,
    }


def default_table() -> dict[str, object]:
    """Returns the smallest valid table: one deterministic fallback row."""
    return {
        "kind": TUNING_TABLE_KIND,
        "version": TUNING_TABLE_VERSION,
        "target_family": "*",
        "target_key": "*",
        "cost_coefficients": {
            "fixed_ns": 1200.0,
            "instruction_ns": 2.0,
            "memory_ns": 0.0,
            "sync_ns": 0.0,
        },
        "rows": [
            {
                "target_family": "*",
                "target_key": "*",
                "idiom": "*",
                "match": "*",
                "shape_class": "*",
                "schedule": Schedule().to_json(),
                "sample_count": 0,
                "median_gain_ns": 0.0,
                "confidence": 0.0,
                "source": "default",
            }
        ],
    }


def select_schedule(
    table: object, features: Mapping[str, object]
) -> tuple[Schedule, dict[str, object]]:
    """Selects the most specific validated row, or the deterministic fallback."""
    validated = validate_table(table)
    rows = validated["rows"]
    assert isinstance(rows, list)
    target_family = _identifier(features.get("target_family", "unknown"))
    target_key = _identifier(features.get("target_key", "unknown"))
    idiom = _identifier(features.get("idiom", "unknown"))
    match = _identifier(features.get("match", "unknown"))
    shape = _identifier(features.get("shape_class", "unknown"))
    best: tuple[tuple[int, ...], dict[str, object]] | None = None
    for row in rows:
        assert isinstance(row, dict)
        score = _row_specificity(row, target_family, target_key, idiom, match, shape)
        if score is None:
            continue
        key = (score, -row["sample_count"], row["source"])
        if best is None or key > best[0]:
            best = (key, row)
    if best is None:
        raise TuningError("tuning table: no fallback row matched the features")
    row = best[1]
    schedule = row["schedule"]
    assert isinstance(schedule, Schedule)
    return schedule, row


def calibrate(
    observations: Iterable[Mapping[str, object]],
    *,
    min_samples: int = 3,
) -> dict[str, object]:
    """Builds a validated tuning table from measured schedule observations.

    Each observation supplies features, a schedule, a gain in nanoseconds and
    a sample count. Positive gains are required before a schedule can replace
    the fallback. Ties select the lexicographically smallest schedule key.
    """
    if min_samples <= 0:
        raise TuningError("min_samples: expected a positive integer")
    grouped: dict[tuple[object, ...], list[tuple[Schedule, float, int]]] = {}
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise TuningError("observation: expected object")
        features = observation.get("features", {})
        if not isinstance(features, Mapping):
            raise TuningError("observation.features: expected object")
        schedule = Schedule.from_json(observation.get("schedule"))
        samples = _positive_int(observation.get("sample_count", 1), "sample_count")
        gain = _finite(observation.get("median_gain_ns", 0.0), "median_gain_ns")
        key = _feature_key(features)
        grouped.setdefault(key, []).append((schedule, gain, samples))
    rows: list[dict[str, object]] = []
    for key, samples in sorted(grouped.items(), key=lambda item: repr(item[0])):
        feature_fields = _feature_fields(key)
        candidates: dict[tuple[object, ...], list[tuple[float, int]]] = {}
        for schedule, gain, count in samples:
            candidates.setdefault(schedule.key(), []).append((gain, count))
        best_key: tuple[object, ...] | None = None
        best_gain = 0.0
        best_samples = 0
        for schedule_key, values in sorted(
            candidates.items(), key=lambda item: repr(item[0])
        ):
            total_samples = sum(count for _, count in values)
            if total_samples < min_samples:
                continue
            median_gain = statistics.median(gain for gain, _ in values)
            if median_gain > best_gain or (
                median_gain == best_gain
                and best_key is not None
                and schedule_key < best_key
            ):
                best_key = schedule_key
                best_gain = median_gain
                best_samples = total_samples
        if best_key is None:
            continue
        schedule = Schedule(
            workgroup_threads=best_key[0],
            vector_width=best_key[1],
            unroll=best_key[2],
            pipeline_depth=best_key[3],
            prefetch_distance=best_key[4],
            split_k=best_key[5],
            tile_m=best_key[6],
            tile_n=best_key[7],
            tile_k=best_key[8],
            register_budget=best_key[9],
            collective=best_key[10],
            memory_space=best_key[11],
            memory_layout=best_key[12],
        )
        rows.append(
            {
                **feature_fields,
                "schedule": schedule.to_json(),
                "sample_count": best_samples,
                "median_gain_ns": best_gain,
                "confidence": best_samples / (best_samples + 2.0),
                "source": "measured",
            }
        )
    table = default_table()
    table["rows"] = [table["rows"][0], *rows]
    return validate_table(table)


def calibrate_cost_coefficients(
    observations: Iterable[Mapping[str, object]],
) -> dict[str, float]:
    """Fits a small linear cost model to measured kernel timings.

    The model is ``fixed + instruction_ns * instructions +
    memory_ns * bytes + sync_ns * synchronizations``. It uses deterministic
    least squares on the supplied observations and rejects singular or
    non-finite systems. The coefficients are hardware-derived from measured
    time, not compiler guesses.
    """
    rows: list[tuple[float, float, float, float]] = []
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise TuningError("cost observation: expected object")
        rows.append(
            (
                _positive_int(
                    observation.get("instruction_count", 1),
                    "instruction_count",
                ),
                _nonnegative_int(observation.get("memory_bytes", 0), "memory_bytes"),
                _nonnegative_int(
                    observation.get("synchronization_count", 0),
                    "synchronization_count",
                ),
                _positive_int(observation.get("measured_ns", 1), "measured_ns"),
            )
        )
    if len(rows) < 4:
        raise TuningError("cost calibration: expected at least four observations")
    # Normal equations for four coefficients. A small deterministic
    # Gauss-Jordan solve avoids a dependency on numerical libraries.
    matrix = [[0.0] * 5 for _ in range(4)]
    for instructions, memory, sync, measured in rows:
        features = (1.0, float(instructions), float(memory), float(sync))
        for i in range(4):
            for j in range(4):
                matrix[i][j] += features[i] * features[j]
            matrix[i][4] += features[i] * float(measured)
    for column in range(4):
        pivot = column
        for row in range(column + 1, 4):
            if abs(matrix[row][column]) > abs(matrix[pivot][column]):
                pivot = row
        if abs(matrix[pivot][column]) < 1e-12:
            raise TuningError("cost calibration: singular observation matrix")
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        divisor = matrix[column][column]
        for j in range(column, 5):
            matrix[column][j] /= divisor
        for row in range(4):
            if row == column:
                continue
            factor = matrix[row][column]
            for j in range(column, 5):
                matrix[row][j] -= factor * matrix[column][j]
    names = ("fixed_ns", "instruction_ns", "memory_ns", "sync_ns")
    coefficients = {name: matrix[i][4] for i, name in enumerate(names)}
    if any(not math.isfinite(value) for value in coefficients.values()):
        raise TuningError("cost calibration: non-finite coefficient")
    return coefficients


def _feature_key(features: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _identifier(features.get("target_family", "unknown")),
        _identifier(features.get("target_key", "unknown")),
        _identifier(features.get("idiom", "unknown")),
        _identifier(features.get("match", "unknown")),
        _identifier(features.get("shape_class", "unknown")),
    )


def _feature_fields(key: Sequence[object]) -> dict[str, str]:
    return {
        "target_family": str(key[0]),
        "target_key": str(key[1]),
        "idiom": str(key[2]),
        "match": str(key[3]),
        "shape_class": str(key[4]),
    }


def _row_specificity(
    row: Mapping[str, object],
    target_family: str,
    target_key: str,
    idiom: str,
    match: str,
    shape: str,
) -> tuple[int, ...] | None:
    fields = (
        ("target_family", target_family),
        ("target_key", target_key),
        ("idiom", idiom),
        ("match", match),
        ("shape_class", shape),
    )
    score = []
    for field, value in fields:
        selector = str(row[field])
        if selector == "*":
            score.append(0)
        elif selector == value:
            score.append(1)
        else:
            return None
    return tuple(score)


def _schedule_rank(
    schedule: Schedule, features: Mapping[str, object]
) -> tuple[object, ...]:
    threads = int(features.get("workgroup_threads", 64) or 64)
    vector_width = int(features.get("vector_width", 4) or 4)
    return (
        abs(schedule.workgroup_threads - threads),
        abs(schedule.vector_width - vector_width),
        schedule.unroll,
        -schedule.pipeline_depth,
        -schedule.prefetch_distance,
        schedule.split_k,
        -schedule.tile_m,
        -schedule.register_budget,
        schedule.memory_layout != "row_major",
        schedule.memory_space != "global",
        schedule.collective,
    )


def _infer_idiom(mix: Mapping[str, object], fusion_rows: Sequence[object]) -> str:
    for row in fusion_rows:
        if isinstance(row, Mapping) and row.get("fused") is True:
            idiom = row.get("first_idiom")
            if isinstance(idiom, str) and idiom not in IDLE_VALUES:
                return _identifier(idiom)
    if int(mix.get("mfma_count", 0) or 0) or int(mix.get("matrix_count", 0) or 0):
        return "matrix"
    if int(mix.get("dot_count", 0) or 0):
        return "dot"
    return "elementwise"


def _match_class(idiom: str, fusion_rows: Sequence[object]) -> str:
    for row in fusion_rows:
        if isinstance(row, Mapping) and row.get("fused") is True:
            match = row.get("match")
            if isinstance(match, str) and match not in IDLE_VALUES:
                return _identifier(match)
    return f"{idiom}-chain"


def _infer_quantization(
    entry: Mapping[str, object], fusion_rows: Sequence[object]
) -> str:
    for row in fusion_rows:
        if not isinstance(row, Mapping):
            continue
        text = " ".join(
            str(row.get(field, "")) for field in ("first_idiom", "second_idiom")
        )
        if "quant" in text:
            return "quantized"
    legalization = entry.get("legalizations", {})
    if isinstance(legalization, Sequence):
        for row in legalization:
            if isinstance(row, Mapping) and "quant" in str(row.get("kind", "")):
                return "quantized"
    return "none"


def _workgroup_threads(workload: Mapping[str, object]) -> int:
    size = workload.get("workgroup_size", {})
    if isinstance(size, Mapping) and "flat" in size:
        value = size["flat"]
        if isinstance(value, int) and value > 0:
            return value
    return 64


def _infer_vector_width(entry: Mapping[str, object]) -> int:
    mix = entry.get("static_instruction_mix", {})
    if not isinstance(mix, Mapping):
        return 4
    global_loads = int(mix.get("global_load_count", 0) or 0)
    if global_loads == 0:
        return 4
    bytes_per_load = int(mix.get("global_load_byte_count", 0) or 0) / global_loads
    if bytes_per_load >= 16:
        return 16
    if bytes_per_load >= 8:
        return 8
    if bytes_per_load >= 4:
        return 4
    return 1


def _shape_class(workload: Mapping[str, object]) -> str:
    count = workload.get("workgroup_count", {})
    if isinstance(count, Mapping) and "flat" in count:
        value = count["flat"]
        if isinstance(value, int) and value > 0:
            if value == 1:
                return "single-workgroup"
            return "row-small" if value <= 64 else "row-large"
    return "unknown"


def _element_type(entry: Mapping[str, object]) -> str:
    for field in ("element_type", "source_element_type"):
        value = entry.get(field)
        if isinstance(value, str) and value:
            return value
    return "unknown"


def _positive_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise TuningError(f"{field}: expected positive integer")
    return value


def _nonnegative_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TuningError(f"{field}: expected nonnegative integer")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TuningError(f"{field}: expected finite number")
    if not math.isfinite(value):
        raise TuningError(f"{field}: expected finite number")
    return float(value)


def _unit_interval(value: object, field: str) -> float:
    number = _finite(value, field)
    if not 0.0 <= number <= 1.0:
        raise TuningError(f"{field}: expected unit interval")
    return number


def _identifier(value: object, field: str = "identifier") -> str:
    if (
        not isinstance(value, str)
        or not value.replace("-", "").replace("_", "").isalnum()
    ):
        if value != "*":
            raise TuningError(f"{field}: expected identifier or '*'")
    return str(value)
