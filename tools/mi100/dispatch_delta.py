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


def align(before, after):
    i = 0
    for event in after:
        if i >= len(before):
            raise ValueError("unexpected extra dispatch")
        a = before[i]
        i += 1
        if event.name.startswith("__launch_fusion_"):
            if i >= len(before):
                raise ValueError("truncated pair")
            b = before[i]
            i += 1
            if not a.size == b.size == event.size:
                raise ValueError("incompatible workgroup sizes")
            if a.grid == b.grid == event.grid:
                kind = "vertical"
            elif (math.prod(a.grid) + math.prod(b.grid), 1, 1) == event.grid:
                kind = "horizontal"
            else:
                raise ValueError("incompatible fused geometry")
            yield (kind, a.name, b.name, a.grid, b.grid, a.size), a.ns + b.ns, event.ns
        elif (event.grid, event.size) != (a.grid, a.size) or (
            event.name != a.name
            and not (
                a.name.startswith("__command_launch")
                and event.name.startswith("__command_launch")
            )
        ):
            raise ValueError(f"unaligned dispatch at {i - 1}: {a.name} to {event.name}")
    if i != len(before):
        raise ValueError("unmatched trailing launches")


def timing(events):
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


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("session mismatch")
    groups = collections.defaultdict(list)
    totals = [[], []]
    for rank in a:
        for before, after in zip(a[rank], b[rank], strict=True):
            for key, x, y in align(before, after):
                groups[key].append((x, y))
            for total, events in zip(totals, (before, after)):
                total.append(timing(events))
    rows = []
    count = len(totals[0])
    for key, pairs in groups.items():
        x, y = map(sum, zip(*pairs))
        rows.append(
            dict(
                zip(("kind", "first", "second", "grid_a", "grid_b", "size"), key),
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
    args = ap.parse_args()
    if args.steps < 2:
        ap.error("specify at least two repeated decode steps")
    with args.baseline.open() as a, args.candidate.open() as b:
        data = traces(a, args.steps)
        if len(data) != args.ranks:
            ap.error("missing or extra ranks")
        print(json.dumps(compare(data, traces(b, args.steps)), indent=2))


if __name__ == "__main__":
    main()
