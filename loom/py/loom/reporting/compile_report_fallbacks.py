# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Aggregate fallback and rejection reasons across compile-report families.

Individual report views explain one optimization family at a time. This module
joins the fallback evidence already present in a report so a reader can see
which families fell back, why, and where the evidence lives. It never invents a
reason: every row points at a report path and retains the producer's string.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from loom.reporting.compile_report import CompileReportError

FALLBACK_SHOW_KIND = "loom.compile_report.fallbacks"

_FAMILY_BY_PATH = (
    ("source_low.boundary_projections", "boundary-projection"),
    ("source_low.memory", "memory"),
    ("residency", "residency"),
    ("scalarization", "scalarization"),
    ("economics", "economics"),
    ("suggestions", "suggestions"),
    ("subgroup_access", "subgroup-access"),
    ("bank_service", "bank-service"),
    ("native_layout", "native-layout"),
    ("target_legalization", "target-legalization"),
    ("target_insertions", "target-insertion"),
    ("target_capability", "target-capability"),
    ("fusion", "fusion"),
)

_FALLBACK_KEYS = (
    "fallback_reason",
    "unavailable_reason",
    "unknown_reason",
    "target_unavailable_reason",
)


def _family(path: str) -> str | None:
    # Wait reasons explain scheduling, not a fallback. They already have a
    # dedicated view and would otherwise dominate every summary.
    if "wait_reason" in path or "wait_action" in path or "wait_counter" in path:
        return None
    for token, family in _FAMILY_BY_PATH:
        if token in path:
            return family
    return "other"


def _add(
    evidence: dict[str, dict[str, set[str]]],
    family: str | None,
    path: str,
    reason: str,
) -> None:
    if family is None or not reason:
        return
    evidence.setdefault(family, {}).setdefault(reason, set()).add(path)


def _reason_is_fallback(path: str, mapping: Mapping[str, object]) -> bool:
    if "fusion" in path:
        return mapping.get("fused") is False
    if "boundary_projections" in path:
        return mapping.get("outcome") == "rejected"
    if "scalarization" in path:
        return mapping.get("strategy") == "reference-fallback"
    if "target_legalization" in path:
        return (
            mapping.get("legalizer_strategy") == "reference"
            or mapping.get("contract_outcome") == "unhandled"
        )
    if "unknown_evidence" in path:
        return True
    return any(token in path for token in ("economics", "bank_service", "suggestions"))


def _walk(
    value: object,
    path: str,
    evidence: dict[str, dict[str, set[str]]],
) -> None:
    if isinstance(value, Mapping):
        family = _family(path)
        for key in _FALLBACK_KEYS:
            reason = value.get(key)
            if isinstance(reason, str):
                _add(evidence, family, f"{path}.{key}" if path else key, reason)
        unavailable = value.get("unavailable_reasons")
        if isinstance(unavailable, Sequence) and not isinstance(unavailable, str):
            for index, reason in enumerate(unavailable):
                if isinstance(reason, str):
                    _add(
                        evidence,
                        family,
                        f"{path}.unavailable_reasons[{index}]",
                        reason,
                    )
        reason = value.get("reason")
        if isinstance(reason, str) and _reason_is_fallback(path, value):
            _add(evidence, family, f"{path}.reason" if path else "reason", reason)
        if "target_legalization" in path:
            if value.get("legalizer_strategy") == "reference":
                _add(
                    evidence,
                    family,
                    f"{path}.legalizer_strategy",
                    "reference",
                )
            if value.get("contract_outcome") == "unhandled":
                _add(
                    evidence,
                    family,
                    f"{path}.contract_outcome",
                    "unhandled",
                )
        for key, child in value.items():
            _walk(child, f"{path}.{key}" if path else str(key), evidence)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk(child, f"{path}[{index}]", evidence)


def build_fallback_show(report: object) -> dict[str, object]:
    """Aggregates every fallback reason found in |report| by family."""
    if not isinstance(report, Mapping):
        raise CompileReportError("report: expected object")
    evidence: dict[str, dict[str, set[str]]] = {}
    _walk(report, "", evidence)
    families: list[dict[str, object]] = []
    total = 0
    for family in sorted(evidence):
        reasons: list[dict[str, object]] = []
        family_count = 0
        for reason in sorted(evidence[family]):
            paths = sorted(evidence[family][reason])
            family_count += len(paths)
            reasons.append({"reason": reason, "count": len(paths), "paths": paths})
        total += family_count
        families.append(
            {
                "family": family,
                "evidence_count": family_count,
                "reasons": reasons,
            }
        )
    return {
        "kind": FALLBACK_SHOW_KIND,
        "evidence_count": total,
        "family_count": len(families),
        "families": families,
    }


def append_fallback_show_text(lines: list[str], view: Mapping[str, object]) -> None:
    """Renders a compact fallback summary."""
    lines.append("")
    lines.append(
        f"Fallbacks: evidence={view['evidence_count']} families={view['family_count']}"
    )
    families = view.get("families")
    if not isinstance(families, list):
        return
    for family_value in families:
        if not isinstance(family_value, Mapping):
            continue
        lines.append(
            f"  {family_value['family']}: evidence={family_value['evidence_count']}"
        )
        reasons = family_value.get("reasons")
        if not isinstance(reasons, list):
            continue
        for reason_value in reasons:
            if not isinstance(reason_value, Mapping):
                continue
            paths = reason_value.get("paths")
            shown: Iterable[object] = paths if isinstance(paths, list) else []
            rendered = ", ".join(str(path) for path in list(shown)[:3])
            if isinstance(paths, list) and len(paths) > 3:
                rendered += ", ..."
            lines.append(
                f"    {reason_value['reason']}: {reason_value['count']} [{rendered}]"
            )
