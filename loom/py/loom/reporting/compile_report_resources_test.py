# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from copy import deepcopy

import pytest

from loom.reporting.compile_report import CompileReportError, parse_compile_report
from loom.reporting.compile_report_resources import (
    build_resource_accuracy_show,
    parse_resource_accuracy_inventory,
)
from loom.reporting.compile_report_view import (
    build_compile_report_diff,
    build_compile_report_show,
    format_compile_report_diff_text,
    format_compile_report_show_text,
)


def _report() -> dict:
    return {
        "kind": "loom.compile_report",
        "schema_version": 0,
        "mode": "details",
        "status": {"code": 0, "name": "OK"},
        "entries": {
            "count": 2,
            "rows": [
                {
                    "index": 0,
                    "function": "kernel",
                    "code_byte_count": 64,
                    "target_resources": {
                        "scalar": {
                            "register_class": "sgpr",
                            "final": {
                                "register_count": 32,
                                "overhead_units": 4,
                            },
                            "scheduled_pressure": {"peak_live_units": 28},
                        },
                        "vector": {
                            "register_class": "vgpr",
                            "final": {
                                "register_count": 96,
                                "overhead_units": 8,
                            },
                            "scheduled_pressure": {"peak_live_units": 88},
                        },
                    },
                    "allocation_spill_plan_count": 2,
                    "allocation_materialized_spill_storage_count": 3,
                    "allocation_materialized_spill_storage_bytes": 48,
                    "allocation_materialized_spill_store_count": 4,
                    "allocation_materialized_spill_store_bytes": 64,
                    "allocation_materialized_spill_reload_count": 5,
                    "allocation_materialized_spill_reload_bytes": 80,
                },
                {
                    "index": 1,
                    "function": "other",
                    "code_byte_count": 32,
                    "target_resources": {
                        "scalar": {
                            "final": {"register_count": 12},
                        },
                    },
                },
            ],
        },
        "spill_rows": {
            "count": 3,
            "rows": [
                {
                    "index": 0,
                    "function": "kernel",
                    "kind": "planned",
                    "byte_size": 16,
                    "byte_alignment": 4,
                    "store_count": 2,
                    "store_bytes": 32,
                    "reload_count": 3,
                    "reload_bytes": 48,
                },
                {
                    "index": 1,
                    "function": "kernel",
                    "kind": "materialized",
                    "byte_size": 16,
                    "byte_alignment": 4,
                    "store_count": 3,
                    "store_bytes": 48,
                    "reload_count": 2,
                    "reload_bytes": 32,
                },
                {
                    "index": 2,
                    "function": "other",
                    "kind": "planned",
                    "byte_size": 8,
                    "byte_alignment": 4,
                    "store_count": 1,
                    "store_bytes": 8,
                    "reload_count": 1,
                    "reload_bytes": 8,
                },
            ],
        },
    }


def test_show_reports_prediction_and_final_resources() -> None:
    document = parse_compile_report(_report(), source="report.json")
    show = build_compile_report_show(document)
    accuracy = show["entries"][0]["resource_accuracy"]

    assert accuracy["registers"]["scalar"] == {
        "register_class": "sgpr",
        "predicted_peak_live_units": 28,
        "final_register_count": 32,
        "final_overhead_units": 4,
        "final_minus_predicted_units": 4,
    }
    assert accuracy["registers"]["vector"]["final_minus_predicted_units"] == 8
    spills = accuracy["spills"]
    assert spills["planned"]["plan_count"] == 2
    assert spills["planned"]["rows"]["store_count"] == 2
    assert spills["planned"]["rows"]["reload_bytes"] == 48
    assert spills["materialized"]["storage_count"] == 3
    assert spills["materialized"]["store_bytes"] == 64
    assert spills["materialized"]["rows"]["count"] == 1
    assert spills["materialized_minus_planned"] == {
        "store_count": 2,
        "store_bytes": 32,
        "reload_count": 2,
        "reload_bytes": 32,
    }
    second = show["entries"][1]["resource_accuracy"]
    assert second == {
        "registers": {"scalar": {"final_register_count": 12}},
        "spills": {
            "planned": {
                "plan_count": 0,
                "rows": {
                    "count": 1,
                    "byte_size": 8,
                    "byte_alignment": 4,
                    "store_count": 1,
                    "store_bytes": 8,
                    "reload_count": 1,
                    "reload_bytes": 8,
                },
            },
            "materialized": {
                "storage_count": 0,
                "storage_bytes": 0,
                "store_count": 0,
                "store_bytes": 0,
                "reload_count": 0,
                "reload_bytes": 0,
            },
        },
    }

    text = format_compile_report_show_text(show)
    assert "Resource prediction vs final allocation" in text
    assert "scalar: class=sgpr predicted_peak=28 final=32 overhead=4" in text
    assert "final_minus_predicted=+8" in text
    assert "spill plans: count=2 rows=1 stores=2/32B reloads=3/48B" in text
    assert "materialized spills: storage=3/48B stores=4/64B reloads=5/80B" in text
    assert "materialized minus planned: stores=+2/+32B reloads=+2/+32B" in text


def test_diff_surfaces_predicted_vs_final_changes() -> None:
    baseline = parse_compile_report(_report(), source="baseline.json")
    candidate_report = deepcopy(_report())
    candidate_entry = candidate_report["entries"]["rows"][0]
    candidate_entry["target_resources"]["vector"]["final"]["register_count"] = 64
    candidate_entry["allocation_materialized_spill_store_count"] = 3
    candidate = parse_compile_report(candidate_report, source="candidate.json")
    diff = build_compile_report_diff(baseline, candidate)
    assert diff["changed_entry_count"] == 1
    accuracy = diff["entries"][0]["resource_accuracy"]
    assert accuracy["baseline"]["registers"]["vector"]["final_register_count"] == 96
    assert accuracy["candidate"]["registers"]["vector"]["final_register_count"] == 64
    assert accuracy["candidate"]["spills"]["materialized"]["store_count"] == 3
    text = format_compile_report_diff_text(diff)
    assert "Resource prediction vs final allocation" in text
    assert "baseline:" in text
    assert "candidate:" in text
    assert "stores=3/64B" in text


def test_rejects_malformed_spill_rows() -> None:
    report = _report()
    report["spill_rows"]["rows"][0]["kind"] = "guessed"
    with pytest.raises(CompileReportError):
        parse_compile_report(report, source="report.json")

    report = _report()
    report["spill_rows"]["count"] = 4
    with pytest.raises(CompileReportError):
        parse_compile_report(report, source="report.json")

    report = _report()
    del report["spill_rows"]["rows"]
    del report["spill_rows"]["count"]
    report["spill_rows"]["count"] = 1
    with pytest.raises(CompileReportError):
        parse_compile_report(report, source="report.json")


def test_missing_resources_omits_view() -> None:
    report = {
        "kind": "loom.compile_report",
        "schema_version": 0,
        "mode": "summary",
        "status": {"code": 0, "name": "OK"},
        "entries": {"count": 1, "rows": [{"index": 0, "function": "plain"}]},
    }
    document = parse_compile_report(report, source="plain.json")
    inventory = parse_resource_accuracy_inventory(document.report, document.source)
    entry = document.entries[0]
    assert build_resource_accuracy_show(entry, inventory, "plain") is None
    assert "resource_accuracy" not in build_compile_report_show(document)["entries"][0]
