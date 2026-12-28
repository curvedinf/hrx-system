# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Align two decode dispatch JSONL traces by session, submission and launch.

Input is iree-profile dispatch --dispatch_events --format=jsonl output.
Report device busy time for transformed pairs separately from elapsed spans.
"""

import argparse
import collections
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import NamedTuple


class Event(NamedTuple):
    name: str
    grid: tuple
    size: tuple
    start: int
    end: int
    ns: int
    index: int


def traces(lines, steps):
    buffers = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in lines:
        r = json.loads(line)
        if r.get("type") != "dispatch_event":
            continue
        key = (r["session_id"], r["command_buffer_id"])
        sub = buffers[key][r["submission_id"]]
        if not r["valid"] or not r["duration_scale_available"]:
            sub.append(None)
            continue
        sub.append(
            Event(
                r["key"],
                tuple(r["workgroup_count"]),
                tuple(r["workgroup_size"]),
                r["start_tick"],
                r["end_tick"],
                r["duration_ns"],
                r["command_index"],
            )
        )
    sessions = {}
    for (session, buf), submissions in buffers.items():
        if len(submissions) < steps:
            continue
        if session in sessions:
            raise ValueError(
                f"ambiguous repeated command buffers in session {session}, including {buf}"
            )
        rows = []
        for _, events in sorted(submissions.items())[:steps]:
            if None in events or len(set(e.index for e in events)) != len(events):
                raise ValueError("invalid or duplicate event in sampled window")
            rows.append(sorted(events, key=lambda e: e.index))
        if len(set(map(len, rows))) != 1:
            raise ValueError("partial submission in sampled window")
        sessions[session] = rows
    if not sessions:
        raise ValueError("no repeated dispatch sequence")
    return sessions


def unchanged(a, b):
    return (
        a.grid == b.grid
        and a.size == b.size
        and (
            a.name == b.name
            or (
                a.name.startswith("__command_launch")
                and b.name.startswith("__command_launch")
            )
        )
    )


def geometry(a, b, event):
    # Host selection follows loom_kernel_fusion_select_host_size. An equal
    # thread count keeps the first shape, including coordinate remaps.
    if math.prod(a.size) == math.prod(b.size):
        host = a.size
    elif all(x >= y for x, y in zip(a.size, b.size)):
        host = a.size
    elif all(x <= y for x, y in zip(a.size, b.size)):
        host = b.size
    else:
        return None
    if host != event.size:
        return None
    if a.grid == b.grid == event.grid:
        # Shared-input horizontal and vertical products have the same grid.
        return "same-grid"
    if (math.prod(a.grid) + math.prod(b.grid), 1, 1) == event.grid:
        return "horizontal"
    return None


def decisions(report):
    """Index selected nonoverlapping pairs for one complete command program."""
    selected = {}
    for row in report["fusion"]["rows"]:
        if not row["fused"]:
            continue
        end = row["second_site"]
        if end in selected or row["kind"] not in ("horizontal", "vertical"):
            raise ValueError("ambiguous compiler site")
        selected[end] = row
    if len(selected) != report["fusion"]["launches_saved"]:
        raise ValueError("incomplete compiler decision rows")
    return selected


def align(before, after, selected=None, distance=3):
    # Realization erases the first launch and emits the product at the
    # second. The product fixes the right endpoint regardless of distance.
    # Enumerate only the left endpoints permitted by the planning window.
    base = start = 0
    seen = set()
    for j, event in enumerate(after):
        if not event.name.startswith("__launch_fusion_"):
            continue
        end = base + (j - start) + 1
        if end >= len(before):
            raise ValueError("truncated pair")
        row = None if selected is None else selected.get(end)
        if selected is not None and row is None:
            raise ValueError("fused dispatch absent from compiler decisions")
        b = before[end]
        matches = []
        for k in range(max(base, end - distance), end):
            a = before[k]
            kind = geometry(a, b, event)
            if not kind:
                continue
            if row is not None:
                if row["first_site"] != k:
                    continue
                if any(
                    tuple(row[f"{prefix}_grid_{axis}"] for axis in "xyz") != source.grid
                    for prefix, source in (("first", a), ("second", b))
                ):
                    raise ValueError("compiler grid differs from trace")
                single = row["kind"] == "vertical" or row["exchange"] == 4
                if (kind == "same-grid") != single:
                    raise ValueError("compiler exchange differs from trace")
                kind = row["kind"]
            # Remove only this hypothetical first site. Every intermediary
            # must remain in its original order before the fused dispatch.
            kept = itertools.chain(before[base:k], before[k + 1 : end])
            if all(unchanged(x, y) for x, y in zip(kept, after[start:j], strict=True)):
                matches.append((k, kind))
        if len(matches) != 1:
            raise ValueError(f"{len(matches)} possible alignments ending at site {end}")
        k, kind = matches[0]
        a = before[k]
        seen.add(end)
        key = (
            kind,
            a.name,
            b.name,
            a.grid,
            b.grid,
            event.size,
            a.size,
            b.size,
            end - k,
            row["exchange"] if row else None,
        )
        yield key, a.ns + b.ns, event.ns
        base, start = end + 1, j + 1
    if len(before) - base != len(after) - start or not all(
        unchanged(x, y) for x, y in zip(before[base:], after[start:])
    ):
        raise ValueError("unmatched trailing launches")
    if selected is not None and selected.keys() != seen:
        raise ValueError("missing compiler-selected dispatch")


def timing(events):
    if any(e.ns <= 0 or not math.isfinite(e.ns) or e.end <= e.start for e in events):
        raise ValueError("invalid dispatch duration")
    ticks = sum(e.end - e.start for e in events)
    busy = sum(e.ns for e in events)
    if ticks <= 0 or busy <= 0:
        raise ValueError("invalid sample clock")
    span = (max(e.end for e in events) - min(e.start for e in events)) * busy / ticks
    return {
        "dispatches": len(events),
        "busy_ns": busy,
        "span_ns": span,
        "gap_minus_overlap_ns": span - busy,
    }


def compare(a, b, selected=None, distance=3):
    if not a or a.keys() != b.keys():
        raise ValueError("session mismatch")
    groups = collections.defaultdict(list)
    totals = [[], []]
    for rank in a:
        for before, after in zip(a[rank], b[rank], strict=True):
            for key, x, y in align(before, after, selected, distance):
                groups[key].append((x, y))
            for total, events in zip(totals, (before, after)):
                total.append(timing(events))
    rows = []
    count = len(totals[0])
    for key, pairs in groups.items():
        x, y = map(sum, zip(*pairs))
        rows.append(
            dict(
                zip(
                    (
                        "kind",
                        "first",
                        "second",
                        "grid_a",
                        "grid_b",
                        "size",
                        "size_a",
                        "size_b",
                        "distance",
                        "exchange",
                    ),
                    key,
                    strict=True,
                ),
                occurrences=len(pairs),
                base_ns=x / len(pairs),
                candidate_ns=y / len(pairs),
                delta_ns_per_rank_step=(y - x) / count,
            )
        )
    summary = [
        {k: statistics.mean(r[k] for r in total) for k in total[0]} for total in totals
    ]
    return {
        "rank_steps": count,
        "baseline": summary[0],
        "candidate": summary[1],
        "pairs": sorted(rows, key=lambda row: -abs(row["delta_ns_per_rank_step"])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument(
        "--compile-report",
        type=Path,
        help="one command program with detailed fusion rows",
    )
    ap.add_argument(
        "--max-distance",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="use 1 for traces from the original adjacent planner",
    )
    args = ap.parse_args()
    selected = (
        decisions(json.loads(args.compile_report.read_text()))
        if args.compile_report
        else None
    )
    if args.steps < 2:
        ap.error("specify at least two repeated decode steps")
    with args.baseline.open() as a, args.candidate.open() as b:
        data = traces(a, args.steps)
        if len(data) != args.ranks:
            ap.error("missing or extra ranks")
        print(
            json.dumps(
                compare(data, traces(b, args.steps), selected, args.max_distance),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
