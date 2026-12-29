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

INDIRECT_PARAMETERS_FLAG = 1 << 1
COMMAND_BUFFER_FLAG = 1 << 0


class Event(NamedTuple):
    name: str
    grid: tuple
    size: tuple
    start: int
    end: int
    ns: int
    index: int
    flags: int = 0
    executable_id: int | None = None
    function_ordinal: int | None = None


def parse_buffers(lines):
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
        flags = r.get("flags", 0)
        executable_id = r.get("executable_id")
        function_ordinal = r.get("function_ordinal")
        sub.append(
            Event(
                r["key"],
                tuple(r["workgroup_count"]),
                tuple(r["workgroup_size"]),
                r["start_tick"],
                r["end_tick"],
                r["duration_ns"],
                r["command_index"],
                int(flags) if flags is not None else 0,
                int(executable_id)
                if isinstance(executable_id, int)
                and not isinstance(executable_id, bool)
                else None,
                int(function_ordinal)
                if isinstance(function_ordinal, int)
                and not isinstance(function_ordinal, bool)
                else None,
            )
        )
    return buffers


def traces(lines, steps, minimum_dispatches=1):
    buffers = parse_buffers(lines)
    sessions = {}
    for (session, buf), submissions in buffers.items():
        if len(submissions) < steps or all(
            len(events) < minimum_dispatches for events in submissions.values()
        ):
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


def _geometry_dimension(value, *, axes=("x", "y", "z"), path="geometry"):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError(f"{path}: expected three dimensions")
        result = tuple(value)
    elif isinstance(value, dict):
        try:
            result = tuple(value[axis] for axis in axes)
        except KeyError as error:
            raise ValueError(f"{path}: missing dimension {error.args[0]}") from None
    else:
        raise ValueError(f"{path}: expected object or three-element array")
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in result
    ):
        raise ValueError(f"{path}: dimensions must be non-negative integers")
    return result


def static_geometry_index(report):
    """Indexes compiled launch geometry from native or command reports.

    Native entries supply both workgroup size and grid keyed by every source,
    export, and emitted function alias. Command programs supply direct grid
    geometry keyed by dispatch entry name and retain indirect dispatches as
    dynamically sized.
    """
    if not isinstance(report, dict):
        raise ValueError("compile report: expected object")
    root_workload = report.get("workload")
    entries = {}
    entry_rows = report.get("entries", {})
    if isinstance(entry_rows, dict):
        entry_rows = entry_rows.get("rows", [])
    if not isinstance(entry_rows, list):
        raise ValueError("compile report.entries.rows: expected array")
    for index, row in enumerate(entry_rows):
        if not isinstance(row, dict):
            raise ValueError(f"compile report.entries.rows[{index}]: expected object")
        workload = row.get("workload", root_workload)
        if workload is None:
            workload = {}
        if not isinstance(workload, dict):
            raise ValueError(
                f"compile report.entries.rows[{index}].workload: expected object"
            )
        grid = _geometry_dimension(
            workload.get("workgroup_count"),
            path=f"entries.rows[{index}].workload.workgroup_count",
        )
        size = _geometry_dimension(
            workload.get("workgroup_size"),
            path=f"entries.rows[{index}].workload.workgroup_size",
        )
        names = []
        for field in (
            "function",
            "source_function",
            "target_export",
            "target_export_symbol",
        ):
            name = row.get(field)
            if isinstance(name, str) and name and name not in names:
                names.append(name)
        record = {
            "entry": row.get("function") or row.get("source_function"),
            "grid": grid,
            "size": size,
        }
        for name in names:
            entries.setdefault(name, []).append(record)
    command_entries = {}
    command_plans = []
    programs = report.get("command_programs", [])
    if programs is None:
        programs = []
    if not isinstance(programs, list):
        raise ValueError("compile report.command_programs: expected array")
    for plan_index, plan in enumerate(programs):
        if not isinstance(plan, dict):
            raise ValueError(
                f"compile report.command_programs[{plan_index}]: expected object"
            )
        root = plan.get("root")
        commands = plan.get("commands", [])
        if commands is None:
            commands = []
        if not isinstance(commands, list):
            raise ValueError(
                f"compile report.command_programs[{plan_index}].commands: expected array"
            )
        dispatches = []
        for command_index, command in enumerate(commands):
            if not isinstance(command, dict):
                raise ValueError(
                    f"command_programs[{plan_index}].commands[{command_index}]: "
                    "expected object"
                )
            kind = command.get("kind")
            if kind not in ("dispatch_direct", "dispatch_indirect"):
                continue
            record = {
                "plan": root,
                "plan_index": plan_index,
                "command_index": command_index,
                "entry": command.get("entry"),
                "grid": (
                    _geometry_dimension(
                        command.get("workgroups"),
                        path=f"command_programs[{plan_index}].commands"
                        f"[{command_index}].workgroups",
                    )
                    if kind == "dispatch_direct"
                    else None
                ),
                "size": None,
                "indirect": kind == "dispatch_indirect",
            }
            dispatches.append(record)
            entry = record["entry"]
            if isinstance(entry, str) and entry:
                command_entries.setdefault(entry, []).append(record)
        command_plans.append({"root": root, "dispatches": dispatches})
    return {
        "entries": {
            name: _deduplicate_geometry_candidates(candidates)
            for name, candidates in sorted(entries.items())
        },
        "command_entries": {
            name: _deduplicate_geometry_candidates(candidates)
            for name, candidates in sorted(command_entries.items())
        },
        "command_plans": command_plans,
    }


def _deduplicate_geometry_candidates(candidates):
    unique = []
    seen = set()
    for candidate in candidates:
        key = (
            candidate.get("entry"),
            candidate.get("grid"),
            candidate.get("size"),
            candidate.get("indirect", False),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _geometry_result(event, status, static=None, **details):
    result = {
        "name": event.name,
        "status": status,
        "observed": {"grid": list(event.grid), "size": list(event.size)},
        "flags": event.flags,
        "executable_id": event.executable_id,
        "function_ordinal": event.function_ordinal,
        "command_index": event.index,
    }
    if static is not None:
        result["static"] = {
            "entry": static.get("entry") or static.get("plan"),
            "grid": list(static["grid"]) if static.get("grid") is not None else None,
            "size": list(static["size"]) if static.get("size") is not None else None,
        }
    result.update(details)
    return result


def _classify_event_geometry(event, index):
    if event.flags & INDIRECT_PARAMETERS_FLAG:
        return _geometry_result(event, "indirect-dynamic")
    if event.name.startswith("__launch_fusion_"):
        return _geometry_result(event, "synthetic-fusion-entry")
    candidates = index["entries"].get(event.name)
    source = "entry"
    if not candidates:
        candidates = index["command_entries"].get(event.name)
        source = "command"
    if not candidates:
        return _geometry_result(event, "unknown-entry")
    if len(candidates) != 1:
        return _geometry_result(
            event,
            "ambiguous-entry",
            candidates=[
                {
                    "source": source,
                    "entry": candidate.get("entry") or candidate.get("plan"),
                    "grid": list(candidate["grid"])
                    if candidate.get("grid") is not None
                    else None,
                    "size": list(candidate["size"])
                    if candidate.get("size") is not None
                    else None,
                    "indirect": candidate.get("indirect", False),
                }
                for candidate in candidates
            ],
        )
    candidate = candidates[0]
    if candidate.get("indirect"):
        return _geometry_result(
            event,
            "command-indirect-entry",
            static=candidate,
        )
    mismatches = {}
    if candidate.get("grid") is not None and tuple(candidate["grid"]) != event.grid:
        mismatches["grid"] = {
            "static": list(candidate["grid"]),
            "observed": list(event.grid),
        }
    if candidate.get("size") is not None and tuple(candidate["size"]) != event.size:
        mismatches["size"] = {
            "static": list(candidate["size"]),
            "observed": list(event.size),
        }
    if mismatches:
        return _geometry_result(
            event,
            "geometry-mismatch",
            static=candidate,
            mismatches=mismatches,
        )
    # A command program is authoritative on the grid alone; its records carry
    # no workgroup size, which comes from the entry instead.
    has_grid = candidate.get("grid") is not None
    has_size = candidate.get("size") is not None
    if has_grid and (source == "command" or has_size):
        status = "exact" if source == "entry" else "command-direct-exact"
    elif has_grid or has_size:
        status = "partial-static"
    else:
        status = "static-geometry-unavailable"
    return _geometry_result(event, status, static=candidate)


def attribute_geometry(events, index):
    """Attributes observed dispatch geometry to static compiled entries.

    The result preserves every event's observed workgroup grid and size, marks
    indirect or synthetic entries explicitly, and reports mismatches against
    native or command-program geometry without guessing when an alias maps to
    multiple distinct static shapes.
    """
    attributed = [_classify_event_geometry(event, index) for event in events]
    groups = {}
    by_status = collections.Counter()
    mismatches = []
    for event, row in zip(events, attributed, strict=True):
        by_status[row["status"]] += 1
        key = row["name"], row["status"]
        group = groups.setdefault(
            key,
            {
                "name": row["name"],
                "status": row["status"],
                "calls": 0,
                "total_ns": 0,
                "observed_grids": collections.Counter(),
                "observed_sizes": collections.Counter(),
                "static_entries": set(),
            },
        )
        group["calls"] += 1
        group["total_ns"] += event.ns
        group["observed_grids"][tuple(row["observed"]["grid"])] += 1
        group["observed_sizes"][tuple(row["observed"]["size"])] += 1
        static = row.get("static")
        if isinstance(static, dict):
            group["static_entries"].add(str(static.get("entry")))
        if row["status"] == "geometry-mismatch":
            mismatches.append(row)
    rows = []
    for group in sorted(
        groups.values(), key=lambda item: (item["name"], item["status"])
    ):
        calls = group["calls"]
        rows.append(
            {
                "name": group["name"],
                "status": group["status"],
                "calls": calls,
                "total_ns": group["total_ns"],
                "mean_ns": group["total_ns"] / calls if calls else 0.0,
                "observed_grids": [
                    {"grid": list(grid), "calls": count}
                    for grid, count in sorted(group["observed_grids"].items())
                ],
                "observed_sizes": [
                    {"size": list(size), "calls": count}
                    for size, count in sorted(group["observed_sizes"].items())
                ],
                "static_entries": sorted(group["static_entries"]),
            }
        )
    return {
        "event_count": len(events),
        "by_status": dict(sorted(by_status.items())),
        "rows": rows,
        "mismatches": mismatches,
        "events": attributed,
    }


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
    """Index endpoint-disjoint pairs for one complete command program."""
    selected = {}
    used = set()
    for row in report["fusion"]["rows"]:
        if not row["fused"]:
            continue
        first, end = row["first_site"], row["second_site"]
        if (
            not 0 <= first < end
            or used.intersection((first, end))
            or row["kind"] not in ("horizontal", "vertical")
        ):
            raise ValueError("ambiguous compiler site")
        used.update((first, end))
        selected[end] = row
    if len(selected) != report["fusion"]["launches_saved"]:
        raise ValueError("incomplete compiler decision rows")
    return selected


def infer_pairs(before, after, distance):
    # A first site disappears before the corresponding product arrives.
    # Keep all possible pending sets within the compiler window. Equal
    # states share a suffix, so only their path count and one witness matter.
    states = {(0, ()): (1, None)}
    for site, source in enumerate(before):
        next_states = {}

        def advance(j, pending, count, path):
            if pending and site - pending[0] >= distance:
                return
            prior = next_states.get((j, pending))
            next_states[j, pending] = (count + (prior[0] if prior else 0), path)

        for (j, pending), (count, path) in states.items():
            # An already fused baseline entry cannot be fused a second
            # time. Treat matching names and geometry as anchors and reject
            # any comparison that would have to split or rename a product.
            if source.name.startswith("__launch_fusion_"):
                if j < len(after) and unchanged(source, after[j]):
                    advance(j + 1, pending, count, path)
                continue
            if len(before) - site > len(after) - j:
                advance(j, pending + (site,), count, path)
            if j >= len(after):
                continue
            event = after[j]
            if event.name.startswith("__launch_fusion_"):
                for k, first in enumerate(pending):
                    if geometry(before[first], source, event):
                        advance(
                            j + 1,
                            pending[:k] + pending[k + 1 :],
                            count,
                            (site, first, path),
                        )
            elif unchanged(source, event):
                advance(j + 1, pending, count, path)
        states = next_states
    count, path = states.get((len(after), ()), (0, None))
    if count != 1:
        raise ValueError(f"{count} possible alignments, provide compiler decisions")
    pairs = {}
    while path is not None:
        site, first, path = path
        pairs[site] = first
    return pairs


def align(before, after, selected=None, distance=3, include_decisions=False):
    pairs = (
        infer_pairs(before, after, distance)
        if selected is None
        else {end: row["first_site"] for end, row in selected.items()}
    )
    erased = set(pairs.values())
    if (
        len(erased) != len(pairs)
        or erased.intersection(pairs)
        or any(
            not (0 <= first < end < len(before) and end - first <= distance)
            for end, first in pairs.items()
        )
    ):
        raise ValueError("invalid compiler endpoints")
    j = 0
    for end, b in enumerate(before):
        if end in erased:
            continue
        if j >= len(after):
            raise ValueError("missing dispatch")
        event = after[j]
        j += 1
        if end not in pairs:
            if event.name.startswith("__launch_fusion_") and not (
                selected is None and unchanged(b, event)
            ):
                raise ValueError("fused dispatch absent from compiler decisions")
            if not unchanged(b, event):
                raise ValueError("unmatched dispatch")
            continue
        first = pairs[end]
        a = before[first]
        kind = geometry(a, b, event)
        if not kind or not event.name.startswith("__launch_fusion_"):
            raise ValueError("missing compiler-selected dispatch")
        row = None if selected is None else selected[end]
        if row is not None:
            if any(
                tuple(row[f"{prefix}_grid_{axis}"] for axis in "xyz") != source.grid
                for prefix, source in (("first", a), ("second", b))
            ):
                raise ValueError("compiler grid differs from trace")
            single = row["kind"] == "vertical" or row["exchange"] == 4
            if (kind == "same-grid") != single:
                raise ValueError("compiler exchange differs from trace")
            kind = row["kind"]
        key = (
            kind,
            a.name,
            b.name,
            a.grid,
            b.grid,
            event.size,
            a.size,
            b.size,
            end - first,
            row["exchange"] if row else None,
        )
        if include_decisions:
            yield key, a.ns + b.ns, event.ns, row
        else:
            yield key, a.ns + b.ns, event.ns
    if j != len(after):
        raise ValueError("unmatched trailing launches")


def timing(events, *, exclusive_ns=None):
    """Sweep one device clock and optionally attribute unshared intervals."""
    if any(e.ns <= 0 or not math.isfinite(e.ns) or e.end <= e.start for e in events):
        raise ValueError("invalid dispatch duration")
    ticks = sum(e.end - e.start for e in events)
    busy = sum(e.ns for e in events)
    if ticks <= 0 or busy <= 0 or not math.isfinite(ticks + busy):
        raise ValueError("invalid sample clock")
    # A workgroup schedule can start out of command order. A three-way
    # overlap contributes one tick of concurrent wall time and two extra
    # ticks to the sum of dispatch durations.
    boundaries = [(e.start, 1, i) for i, e in enumerate(events)]
    boundaries.extend((e.end, -1, i) for i, e in enumerate(events))
    boundaries.sort()
    last = boundaries[0][0]
    active = idle = concurrent = active_index_sum = 0
    for tick, delta, index in boundaries:
        if not active:
            idle += tick - last
        elif active > 1:
            concurrent += tick - last
        elif exclusive_ns is not None:
            # With exactly one active interval, the sum of active indices
            # identifies its owner. No timestamp comparison across ranks.
            owner = events[active_index_sum]
            exclusive_ns[owner.name, owner.grid, owner.size] += (
                (tick - last) * busy / ticks
            )
        active += delta
        active_index_sum += delta * index
        last = tick
    span_ticks = last - boundaries[0][0]
    covered = span_ticks - idle
    span = span_ticks * busy / ticks
    return {
        "dispatches": len(events),
        "busy_ns": busy,
        "span_ns": span,
        "covered_ns": covered * busy / ticks,
        "idle_ns": idle * busy / ticks,
        "concurrent_ns": concurrent * busy / ticks,
        "extra_busy_ns": (ticks - covered) * busy / ticks,
        "gap_minus_overlap_ns": span - busy,
    }


def prediction_accuracy(observations):
    """Joins predicted fusion savings with observed pair deltas.

    Each observation is ``(decision_row, base_ns, candidate_ns)``. Positive
    predicted savings mean the compiler expected the fused product to be
    faster. The signed error is ``predicted_savings - observed_savings``.
    """
    grouped = collections.defaultdict(list)
    for row, base, candidate in observations:
        if row is None:
            continue
        expected = float(row.get("expected_savings_ns", 0))
        observed = float(base) - float(candidate)
        key = (
            row.get("kind", "none"),
            row.get("provider", ""),
            row.get("match", ""),
            row.get("shape_class", ""),
            row.get("exchange", 0),
        )
        grouped[key].append((expected, observed))
    rows = []
    total_error = 0.0
    total_absolute = 0.0
    count = 0
    for key, values in sorted(grouped.items(), key=lambda item: repr(item[0])):
        expected = statistics.mean(value[0] for value in values)
        observed = statistics.mean(value[1] for value in values)
        error = expected - observed
        absolute = abs(error)
        total_error += error * len(values)
        total_absolute += absolute * len(values)
        count += len(values)
        rows.append(
            {
                "kind": key[0],
                "provider": key[1],
                "match": key[2],
                "shape_class": key[3],
                "exchange": key[4],
                "occurrences": len(values),
                "predicted_savings_ns": expected,
                "observed_savings_ns": observed,
                "error_ns": error,
                "absolute_error_ns": absolute,
            }
        )
    return {
        "occurrence_count": count,
        "mean_error_ns": total_error / count if count else 0.0,
        "mean_absolute_error_ns": total_absolute / count if count else 0.0,
        "rows": sorted(
            rows,
            key=lambda row: (-row["absolute_error_ns"], row["kind"], row["provider"]),
        ),
    }


def compare(a, b, selected=None, distance=3, *, same_graph=False):
    if not a or a.keys() != b.keys():
        raise ValueError("session mismatch")
    groups = collections.defaultdict(list)
    identical = collections.defaultdict(list)
    predictions = []
    totals = [[], []]
    for rank in a:
        for before, after in zip(a[rank], b[rank], strict=True):
            if same_graph:
                for left, right in zip(before, after, strict=True):
                    key = left.name, left.grid, left.size
                    if key != (right.name, right.grid, right.size):
                        raise ValueError("dispatch sequence or geometry changed")
                    identical[key].append((left.ns, right.ns))
            elif selected is None:
                for key, x, y in align(before, after, selected, distance):
                    groups[key].append((x, y))
            else:
                for key, x, y, row in align(
                    before, after, selected, distance, include_decisions=True
                ):
                    groups[key].append((x, y))
                    predictions.append((row, x, y))
            for total, events in zip(totals, (before, after)):
                total.append(timing(events))
    rows = []
    count = len(totals[0])
    if not count:
        raise ValueError("missing submissions")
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
    unchanged_rows = []
    for (name, grid, size), values in identical.items():
        x, y = map(sum, zip(*values))
        unchanged_rows.append(
            {
                "name": name,
                "grid": grid,
                "workgroup": size,
                "occurrences": len(values),
                "base_ns": x / len(values),
                "candidate_ns": y / len(values),
                "delta_ns_per_rank_step": (y - x) / count,
            }
        )
    return {
        "rank_steps": count,
        "same_graph": sorted(
            unchanged_rows, key=lambda row: -abs(row["delta_ns_per_rank_step"])
        ),
        "baseline": summary[0],
        "candidate": summary[1],
        "pairs": sorted(rows, key=lambda row: -abs(row["delta_ns_per_rank_step"])),
        "prediction": prediction_accuracy(predictions),
    }


def summarize(lines, ranks, compile_report=None):
    """Report complete command graphs without comparing independent clocks."""
    geometry_index = (
        static_geometry_index(compile_report) if compile_report is not None else None
    )
    groups = collections.defaultdict(list)
    sessions = set()
    for (session, buffer), submissions in parse_buffers(lines).items():
        sessions.add(session)
        for submission, events in sorted(submissions.items()):
            if None in events or len({e.index for e in events}) != len(events):
                raise ValueError("invalid or duplicate event in command graph")
            # Buffer IDs and submission counters are session-local. Group by
            # the command sequence; preserve the original IDs for audit.
            events.sort(key=lambda e: e.index)
            signature = tuple((e.index, e.name, e.grid, e.size) for e in events)
            groups[signature].append((session, buffer, submission, events))
    if ranks < 1 or len(sessions) != ranks:
        raise ValueError("missing or extra ranks")
    graphs = []
    for signature, runs in sorted(
        groups.items(), key=lambda item: (-len(item[0]), item[0])
    ):
        per_rank = collections.Counter(row[0] for row in runs)
        # Different ranks may have legitimate asymmetric work. Mark it
        # separately so a truncated trace cannot qualify as a full replay.
        complete = set(per_rank) == sessions and len(set(per_rank.values())) == 1
        totals = collections.Counter()
        calls = collections.Counter()
        kernel_times = collections.defaultdict(collections.Counter)
        shape_times = collections.defaultdict(list)
        shape_totals = collections.defaultdict(collections.Counter)
        exclusive = collections.Counter()
        by_rank = collections.defaultdict(list)
        details = []
        for session, buffer, submission, events in runs:
            stats = timing(events, exclusive_ns=exclusive)
            by_rank[session].append(stats)
            details.append(
                {
                    "session": session,
                    "buffer": buffer,
                    "submission": submission,
                    **stats,
                }
            )
            for e in events:
                totals[e.name] += e.ns
                kernel_times[e.name][session] += e.ns
                calls[e.name] += 1
                shape = (e.name, e.grid, e.size)
                shape_times[shape].append(e.ns)
                shape_totals[shape][session] += e.ns

        # No cross-device timestamp differences. A spread of mean durations
        # reveals imbalance, without needing host clock fits or pairing
        # submission IDs between devices.
        def means(samples):
            return {
                f"mean_{key}": statistics.mean(row[key] for row in samples)
                for key in samples[0]
                if key.endswith("_ns")
            }

        def spread(values):
            return max(values) - min(values) if complete else None

        ranks_summary = [
            {"session": rank, "submissions": len(samples), **means(samples)}
            for rank, samples in sorted(by_rank.items())
        ]
        shapes = []
        for shape, durations in shape_times.items():
            durations.sort()
            ns = sum(durations)
            shapes.append(
                {
                    "name": shape[0],
                    "grid": shape[1],
                    "workgroup_size": shape[2],
                    "calls_per_submission": len(durations) // len(runs),
                    "mean_total_ns": ns / len(runs),
                    "mean_exclusive_ns": exclusive[shape] / len(runs),
                    "median_call_ns": statistics.median(durations),
                    "p95_call_ns": durations[math.ceil(0.95 * len(durations)) - 1],
                    "rank_mean_total_range_ns": spread(
                        [
                            total / per_rank[rank]
                            for rank, total in shape_totals[shape].items()
                        ]
                    ),
                }
            )
        geometry = (
            attribute_geometry(runs[0][3], geometry_index)
            if geometry_index is not None and runs
            else None
        )
        graph_entry = {
            "dispatches": len(signature),
            "rank_submissions": len(runs),
            "balanced_ranks": complete,
            **means(details),
            "ranks": ranks_summary,
            "rank_mean_span_range_ns": spread(
                [row["mean_span_ns"] for row in ranks_summary]
            ),
            "shapes": sorted(
                shapes,
                key=lambda s: (
                    -s["mean_total_ns"],
                    s["name"],
                    s["grid"],
                    s["workgroup_size"],
                ),
            ),
            "kernels": [
                {
                    "name": name,
                    "calls_per_submission": calls[name] // len(runs),
                    "mean_total_ns": ns / len(runs),
                    "mean_per_call_ns": ns / calls[name],
                    "rank_mean_total_range_ns": spread(
                        [
                            total / per_rank[rank]
                            for rank, total in kernel_times[name].items()
                        ]
                    ),
                }
                for name, ns in totals.most_common()
            ],
            "submissions": details,
        }
        if geometry is not None:
            graph_entry["geometry_attribution"] = geometry
        graphs.append(graph_entry)
    return {"sessions": sorted(sessions), "graphs": graphs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path, nargs="?")
    ap.add_argument(
        "--summarize",
        action="store_true",
        help="report all graphs and per-kernel durations for one capture",
    )
    ap.add_argument("--steps", type=int)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument(
        "--minimum-dispatches",
        type=int,
        default=1,
        help="ignore repeated small buffers such as individual weight copies",
    )
    ap.add_argument(
        "--same-graph",
        action="store_true",
        help="require the same sequence and compare each kernel by name and geometry",
    )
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
    if args.minimum_dispatches < 1 or (args.same_graph and args.compile_report):
        ap.error("invalid dispatch threshold or incompatible graph comparison")
    if args.summarize:
        if (
            args.candidate
            or args.steps is not None
            or args.same_graph
            or args.minimum_dispatches != 1
        ):
            ap.error(
                "single-capture summary takes one trace and an optional rank count"
            )
        compile_report = None
        if args.compile_report:
            with args.compile_report.open() as report_file:
                compile_report = json.load(report_file)
        with args.baseline.open() as lines:
            print(
                json.dumps(
                    summarize(lines, args.ranks, compile_report=compile_report),
                    indent=2,
                )
            )
        return
    if args.candidate is None or args.steps is None:
        ap.error("comparison needs two traces and --steps")
    selected = (
        decisions(json.loads(args.compile_report.read_text()))
        if args.compile_report
        else None
    )
    if args.steps < 2:
        ap.error("specify at least two repeated decode steps")
    with args.baseline.open() as a, args.candidate.open() as b:
        data = traces(a, args.steps, args.minimum_dispatches)
        if len(data) != args.ranks:
            ap.error("missing or extra ranks")
        print(
            json.dumps(
                compare(
                    data,
                    traces(b, args.steps, args.minimum_dispatches),
                    selected,
                    args.max_distance,
                    same_graph=args.same_graph,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
