# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.reporting.compile_report import CompileReportError
from loom.reporting.compile_report_fallbacks import (
    append_fallback_show_text,
    build_fallback_show,
)


def _report():
    return {
        "fusion": {
            "rows": [
                {"fused": True, "reason": "none"},
                {"fused": False, "reason": "occupancy-cliff"},
                {"fused": False, "reason": "overlap"},
                {"fused": False, "reason": "overlap"},
            ]
        },
        "source_low": {
            "boundary_projections": {
                "rows": [
                    {"outcome": "rejected", "reason": "static_component_accesses"},
                    {"outcome": "selected", "reason": "none"},
                ]
            },
            "memory": {
                "argument_packets": [{"fallback_reason": "unsupported-address-form"}],
                "bank_service_groups": [
                    {"unknown_evidence": {"reason": "packet-wave-model-unavailable"}}
                ],
            },
        },
        "residency_constraints": {
            "rows": [{"unavailable_reasons": ["incomplete_resource_counts"]}]
        },
        "scalarization": {
            "rows": [
                {"strategy": "reference-fallback", "reason": "unsupported-packed-type"}
            ]
        },
        "economics": {"reason": "missing-dispatch-geometry"},
        "suggestions": {"unavailable_reason": "no-target-interpretation"},
        "subgroup_access": {
            "rows": [{"unknown_reason": "active-lane-control-not-uniform"}]
        },
        "target_legalization": {
            "rows": [
                {
                    "legalizer_strategy": "reference",
                    "contract_outcome": "unhandled",
                    "reason": "unhandled-source-op",
                },
                {"legalizer_strategy": "target", "contract_outcome": "handled"},
            ]
        },
        "wait_reason_summary_rows": {"rows": [{"reason": "amdgpu.ssa_use"}]},
    }


def test_aggregates_fallbacks_by_family_and_reason():
    view = build_fallback_show(_report())
    assert view["kind"] == "loom.compile_report.fallbacks"
    assert view["family_count"] == 9
    families = {family["family"]: family for family in view["families"]}
    assert set(families) == {
        "fusion",
        "boundary-projection",
        "memory",
        "residency",
        "scalarization",
        "economics",
        "suggestions",
        "subgroup-access",
        "target-legalization",
    }
    assert "wait" not in families
    fusion = families["fusion"]
    assert fusion["evidence_count"] == 3
    assert fusion["reasons"] == [
        {"reason": "occupancy-cliff", "count": 1, "paths": ["fusion.rows[1].reason"]},
        {
            "reason": "overlap",
            "count": 2,
            "paths": ["fusion.rows[2].reason", "fusion.rows[3].reason"],
        },
    ]
    assert families["boundary-projection"]["reasons"] == [
        {
            "reason": "static_component_accesses",
            "count": 1,
            "paths": ["source_low.boundary_projections.rows[0].reason"],
        }
    ]
    assert families["memory"]["evidence_count"] == 2
    assert families["residency"]["reasons"][0]["reason"] == "incomplete_resource_counts"
    assert (
        families["scalarization"]["reasons"][0]["reason"] == "unsupported-packed-type"
    )
    assert families["economics"]["reasons"][0]["reason"] == "missing-dispatch-geometry"
    assert families["suggestions"]["reasons"][0]["reason"] == "no-target-interpretation"
    assert (
        families["subgroup-access"]["reasons"][0]["reason"]
        == "active-lane-control-not-uniform"
    )
    assert families["target-legalization"]["evidence_count"] == 3


def test_empty_report_has_no_evidence():
    view = build_fallback_show({"entries": {"rows": []}})
    assert view == {
        "kind": "loom.compile_report.fallbacks",
        "evidence_count": 0,
        "family_count": 0,
        "families": [],
    }


def test_rejects_non_object_report():
    try:
        build_fallback_show([])
    except CompileReportError as error:
        message = str(error)
    else:
        raise AssertionError("expected CompileReportError")
    assert "expected object" in message


def test_renders_fallback_summary():
    lines: list[str] = []
    append_fallback_show_text(lines, build_fallback_show(_report()))
    text = "\n".join(lines)
    assert "Fallbacks: evidence=" in text
    assert "  fusion: evidence=3" in text
    assert "    overlap: 2 [fusion.rows[2].reason, fusion.rows[3].reason]" in text
    assert "  boundary-projection: evidence=1" in text
    assert "amdgpu.ssa_use" not in text
