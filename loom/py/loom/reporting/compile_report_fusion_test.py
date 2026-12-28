# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for launch-fusion compile report views."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from loom.reporting.compile_report import CompileReportError
from loom.reporting.compile_report_fusion import (
    build_fusion_show,
    format_fusion_show_text,
)


def _document(fusion: object) -> SimpleNamespace:
    return SimpleNamespace(source="report.json", report={"fusion": fusion})


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "kind": "vertical",
        "reason": "none",
        "first_idiom": "row-elementwise",
        "second_idiom": "row-elementwise",
        "match": "row-elementwise-chain",
        "shape_class": "row-small",
        "provider": "portable-single-workgroup-vertical",
        "fused": True,
        "launches_saved": 1,
        "structural_hash": 1,
        "exchange": 1,
        "expected_savings_ns": 1500,
        "forward_count": 2,
        "forwarded_bytes": 8,
        "launch_overhead_saved_ns": 1200,
        "instruction_delta_ns": -2,
        "register_pressure_penalty_ns": 0,
        "occupancy_penalty_ns": 0,
        "memory_delta_ns": 700,
        "synchronization_penalty_ns": 0,
        "imbalance_penalty_ns": 0,
        "calibration_adjustment_ns": -398,
        "estimated_register_pressure": 21,
        "occupancy_tier_before": 0,
        "occupancy_tier_after": 0,
        "potential_load_bytes_saved": 0,
        "workgroup_storage_bytes": 0,
        "storage_known": True,
    }
    row.update(overrides)
    return row


def _summary(**overrides: object) -> dict[str, object]:
    summary: dict[str, object] = {
        "sites_visited": 3,
        "candidates_considered": 3,
        "source_groups": 2,
        "source_classes": 2,
        "product_hits": 1,
        "generated_products": 2,
        "vertical_fused": 2,
        "horizontal_fused": 0,
        "rejected": 1,
        "launches_saved": 2,
    }
    summary.update(overrides)
    return summary


def test_groups_decisions_and_sums_costs() -> None:
    fusion = {
        **_summary(),
        "rows": [
            _row(),
            _row(
                reason="overlap",
                provider="",
                fused=False,
                launches_saved=0,
                forward_count=0,
                forwarded_bytes=0,
                expected_savings_ns=0,
                launch_overhead_saved_ns=0,
                instruction_delta_ns=0,
                memory_delta_ns=0,
                calibration_adjustment_ns=0,
            ),
        ],
    }
    view = build_fusion_show(_document(fusion))
    assert view is not None
    assert view["row_count"] == 2
    assert view["rejected_by_reason"] == {"none": 1, "overlap": 1}
    assert view["selected_by_provider"] == {"portable-single-workgroup-vertical": 1}
    assert view["totals"]["expected_savings_ns"] == 1500
    assert view["totals"]["forwarded_bytes"] == 8
    assert view["cost_totals"]["memory_delta_ns"] == 700
    text = format_fusion_show_text(view)
    assert "sites=3" in text
    assert "rejections: none=1, overlap=1" in text
    assert "cost_ns:" in text


def test_absent_section_and_empty_rows() -> None:
    assert build_fusion_show(_document(None)) is None
    view = build_fusion_show(_document({**_summary(), "rows": []}))
    assert view is not None
    assert view["row_count"] == 0
    assert view["rejected_by_reason"] == {}


def test_rejects_malformed_row() -> None:
    bad = _row()
    bad["expected_savings_ns"] = -1
    with pytest.raises(CompileReportError):
        build_fusion_show(_document({**_summary(), "rows": [bad]}))
