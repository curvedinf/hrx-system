# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Launch-fusion decision and cost views for Loom compile reports."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from loom.reporting.compile_report import CompileReportError

if TYPE_CHECKING:
    from loom.reporting.compile_report import CompileReportDocument

_KIND = "loom.compile_report.fusion"

_SUMMARY_COUNTS = (
    "sites_visited",
    "candidates_considered",
    "source_groups",
    "source_classes",
    "product_hits",
    "generated_products",
    "vertical_fused",
    "horizontal_fused",
    "rejected",
    "launches_saved",
)

_ROW_COUNTS = (
    "launches_saved",
    "forward_count",
    "expected_savings_ns",
    "elided_store_count",
    "estimated_register_pressure",
    "occupancy_tier_before",
    "occupancy_tier_after",
)

_ROW_BYTES = (
    "forwarded_bytes",
    "potential_load_bytes_saved",
    "workgroup_storage_bytes",
)

_ROW_SIGNED = (
    "launch_overhead_saved_ns",
    "instruction_delta_ns",
    "register_pressure_penalty_ns",
    "occupancy_penalty_ns",
    "memory_delta_ns",
    "synchronization_penalty_ns",
    "imbalance_penalty_ns",
    "calibration_adjustment_ns",
)

_ROW_STRINGS = (
    "kind",
    "reason",
    "first_idiom",
    "second_idiom",
    "match",
    "shape_class",
    "provider",
)


def build_fusion_show(document: CompileReportDocument) -> dict[str, object] | None:
    """Builds a deterministic fusion decision view.

    The view groups every candidate by outcome and provider, sums predicted
    savings and forwarded traffic, and retains the component cost model. It
    distinguishes an absent fusion section from a report with no candidates.
    """
    if "fusion" not in document.report or document.report["fusion"] is None:
        return None
    path = f"{document.source}.fusion"
    fusion = _object(document.report["fusion"], path)
    summary: dict[str, int] = {}
    for field in _SUMMARY_COUNTS:
        summary[field] = _unsigned(fusion.get(field), f"{path}.{field}")
    rows_value = fusion.get("rows")
    if rows_value is None:
        rows_value = []
    if not isinstance(rows_value, list):
        raise CompileReportError(f"{path}.rows: expected array")
    rows = [_row(row, f"{path}.rows[{index}]") for index, row in enumerate(rows_value)]
    by_reason: Counter[str] = Counter()
    by_provider: Counter[str] = Counter()
    by_match: Counter[str] = Counter()
    total_expected = 0
    total_forwarded = 0
    total_load = 0
    total_storage = 0
    cost_totals = {field: 0 for field in _ROW_SIGNED}
    for row in rows:
        by_reason[row["reason"]] += 1
        if row["provider"]:
            by_provider[row["provider"]] += 1
        by_match[row["match"]] += 1
        total_expected += row["expected_savings_ns"]
        total_forwarded += row["forwarded_bytes"]
        total_load += row["potential_load_bytes_saved"]
        if row["storage_known"]:
            total_storage += row["workgroup_storage_bytes"]
        for field in _ROW_SIGNED:
            cost_totals[field] += row[field]
    return {
        "kind": _KIND,
        "summary": summary,
        "row_count": len(rows),
        "rejected_by_reason": dict(sorted(by_reason.items())),
        "selected_by_provider": dict(sorted(by_provider.items())),
        "candidates_by_match": dict(sorted(by_match.items())),
        "totals": {
            "expected_savings_ns": total_expected,
            "forwarded_bytes": total_forwarded,
            "potential_load_bytes_saved": total_load,
            "workgroup_storage_bytes": total_storage,
        },
        "cost_totals": cost_totals,
        "rows": rows,
    }


def format_fusion_show_text(view: dict[str, object], *, indent: str = "") -> str:
    """Formats the fusion view for humans and agent prompts."""
    summary = view["summary"]
    assert isinstance(summary, dict)
    totals = view["totals"]
    assert isinstance(totals, dict)
    lines = [
        f"{indent}Launch fusion",
        f"{indent}  sites={summary['sites_visited']} "
        f"candidates={summary['candidates_considered']} "
        f"vertical={summary['vertical_fused']} "
        f"horizontal={summary['horizontal_fused']} "
        f"rejected={summary['rejected']}",
        f"{indent}  products={summary['generated_products']} "
        f"reused={summary['product_hits']} "
        f"launches_saved={summary['launches_saved']}",
        f"{indent}  predicted_savings_ns={totals['expected_savings_ns']} "
        f"forwarded_bytes={totals['forwarded_bytes']} "
        f"potential_load_bytes={totals['potential_load_bytes_saved']}",
    ]
    by_reason = view["rejected_by_reason"]
    if isinstance(by_reason, dict) and by_reason:
        rendered = ", ".join(f"{key}={value}" for key, value in by_reason.items())
        lines.append(f"{indent}  rejections: {rendered}")
    by_provider = view["selected_by_provider"]
    if isinstance(by_provider, dict) and by_provider:
        rendered = ", ".join(f"{key}={value}" for key, value in by_provider.items())
        lines.append(f"{indent}  providers: {rendered}")
    by_match = view["candidates_by_match"]
    if isinstance(by_match, dict) and by_match:
        rendered = ", ".join(f"{key}={value}" for key, value in by_match.items())
        lines.append(f"{indent}  matches: {rendered}")
    cost = view["cost_totals"]
    if isinstance(cost, dict):
        lines.append(
            f"{indent}  cost_ns: launch={cost['launch_overhead_saved_ns']} "
            f"instruction={cost['instruction_delta_ns']} "
            f"register={cost['register_pressure_penalty_ns']} "
            f"occupancy={cost['occupancy_penalty_ns']} "
            f"memory={cost['memory_delta_ns']} "
            f"sync={cost['synchronization_penalty_ns']} "
            f"imbalance={cost['imbalance_penalty_ns']} "
            f"calibration={cost['calibration_adjustment_ns']}"
        )
    return "\n".join(lines)


def _row(value: object, path: str) -> dict[str, object]:
    row = _object(value, path)
    parsed: dict[str, object] = {}
    for field in _ROW_STRINGS:
        parsed[field] = _string(row.get(field), f"{path}.{field}")
    for field in _ROW_COUNTS:
        parsed[field] = _unsigned(row.get(field, 0), f"{path}.{field}")
    for field in _ROW_BYTES:
        parsed[field] = _unsigned(row.get(field, 0), f"{path}.{field}")
    for field in _ROW_SIGNED:
        parsed[field] = _signed(row.get(field, 0), f"{path}.{field}")
    parsed["fused"] = _bool(row.get("fused"), f"{path}.fused")
    parsed["storage_known"] = _bool(row.get("storage_known"), f"{path}.storage_known")
    return parsed


def _object(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise CompileReportError(f"{path}: expected object")
    return value


def _string(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise CompileReportError(f"{path}: expected string")
    return value


def _unsigned(value: object, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CompileReportError(f"{path}: expected unsigned integer")
    return value


def _signed(value: object, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise CompileReportError(f"{path}: expected signed integer")
    return value


def _bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise CompileReportError(f"{path}: expected boolean")
    return value
