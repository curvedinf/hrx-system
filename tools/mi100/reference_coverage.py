# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Audit comparable external references for the major MI100 kernel families.

Each family names its standalone reference implementation and a recorded
hardware result. The gate checks that both exist, that the result has the
expected columns, and that it contains at least one measurement row. It does
not rerun the reference; it protects the evidence trail from silent loss.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceFamily:
    """One computational family and its external reference evidence."""

    name: str
    reference: str
    results: str
    columns: tuple[str, ...]


FAMILIES = (
    ReferenceFamily(
        name="quantized-gemv",
        reference="tools/mi100/q8_reference.hip",
        results="tools/mi100/results/2026-12-28-q8-matched.csv",
        columns=(
            "implementation",
            "K",
            "N",
            "rows",
            "waves",
            "matrices",
            "median_us",
            "weight_GB_s",
        ),
    ),
    ReferenceFamily(
        name="grouped-int8-gemm",
        reference="tools/mi100/aiter_reference.hip",
        results="tools/mi100/results/2026-12-28-aiter.csv",
        columns=(
            "implementation",
            "M",
            "K",
            "N",
            "tile_m",
            "tile_n",
            "split_k",
            "matrices",
            "batch",
            "median_us",
            "max_abs_vs_q8",
            "relative_l2_vs_q8",
        ),
    ),
    ReferenceFamily(
        name="moe",
        reference="tools/mi100/moe_reference.py",
        results="tools/mi100/results/2026-12-28-moe.csv",
        columns=(
            "tokens",
            "expert_pool",
            "active_experts",
            "routes",
            "padded",
            "strategy",
            "median_us",
            "different_from_fused",
            "max_abs_cpu",
            "relative_l2_cpu",
        ),
    ),
    ReferenceFamily(
        name="attention",
        reference="tools/mi100/attention_reference.hip",
        results="tools/mi100/results/2026-12-28-attention-max.csv",
        columns=(
            "context",
            "query_tokens",
            "kv_heads",
            "q_heads",
            "head_dim",
            "segments",
            "batch",
            "nonfinite",
            "unstable",
            "median_us",
            "max_abs",
            "rms",
            "relative_l2",
        ),
    ),
    ReferenceFamily(
        name="paged-attention",
        reference="tools/mi100/attention_reference.hip",
        results="tools/mi100/results/2026-12-28-attention-source.csv",
        columns=(
            "context",
            "query_tokens",
            "kv_heads",
            "q_heads",
            "head_dim",
            "segments",
            "batch",
            "nonfinite",
            "unstable",
            "median_us",
            "max_abs",
            "rms",
            "relative_l2",
        ),
    ),
    ReferenceFamily(
        name="collective-allreduce",
        reference="tools/mi100/vllm_reference.hip",
        results="tools/mi100/results/2026-12-28-allreduce.csv",
        columns=(
            "elements",
            "implementation",
            "leg",
            "blocks",
            "threads",
            "batch",
            "rank0_us",
            "rank1_us",
            "rank2_us",
            "rank3_us",
            "slowest_us",
        ),
    ),
)


def _check_results(path: Path, columns: Sequence[str]) -> list[str]:
    failures: list[str] = []
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                return ["missing CSV header"]
            missing = [name for name in columns if name not in reader.fieldnames]
            if missing:
                failures.append("missing columns " + ", ".join(missing))
            rows = sum(1 for _ in reader)
            if rows == 0:
                failures.append("no measurement rows")
    except OSError as error:
        failures.append(f"cannot read results: {error}")
    return failures


def check_coverage(root: Path) -> dict[str, object]:
    """Checks every reference family below |root|."""
    families = []
    for family in FAMILIES:
        failures: list[str] = []
        reference = root / family.reference
        results = root / family.results
        if not reference.is_file():
            failures.append(f"missing reference {family.reference}")
        if not results.is_file():
            failures.append(f"missing results {family.results}")
        else:
            failures.extend(_check_results(results, family.columns))
        families.append(
            {
                "family": family.name,
                "reference": family.reference,
                "results": family.results,
                "passed": not failures,
                "failures": failures,
            }
        )
    return {
        "format": "loom.mi100.reference_coverage.v0",
        "root": str(root),
        "family_count": len(families),
        "passed_family_count": sum(1 for row in families if row["passed"]),
        "families": families,
        "passed": all(row["passed"] for row in families),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = check_coverage(args.root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for row in report["families"]:
            status = "ok" if row["passed"] else "FAIL"
            print(f"{status:4s} {row['family']:20s} {row['results']}")
            for failure in row["failures"]:
                print(f"       {failure}")
        print(
            f"covered {report['passed_family_count']} of "
            f"{report['family_count']} families"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
