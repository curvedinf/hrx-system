# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Parse iree-profile JSONL captures and gate NemoChonk/MI100 changes.

This tool deliberately operates on already-recorded profiler captures. It does
not launch a GPU, submit kernels, or produce benchmark measurements. Use it to
extract stable per-function dispatch accounting, per-step normalization, and
slowest-rank straggler evidence from an existing capture.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class FunctionStats:
  """Dispatch accounting for one executable function."""

  dispatches: int = 0
  total_ns: float = 0.0
  min_ns: float | None = None
  max_ns: float | None = None

  def add(self, count: int, total_ns: float, min_ns: float | None,
          max_ns: float | None) -> None:
    self.dispatches += count
    self.total_ns += total_ns
    if min_ns is not None:
      self.min_ns = min_ns if self.min_ns is None else min(self.min_ns, min_ns)
    if max_ns is not None:
      self.max_ns = max_ns if self.max_ns is None else max(self.max_ns, max_ns)


@dataclass
class ProfileSummary:
  """Device dispatch summary from one or more rank captures."""

  source: str
  rank: int | None = None
  session_id: int | None = None
  row_count: int = 0
  dropped_records: int = 0
  command_buffer_count: int = 0
  command_buffer_ns: float = 0.0
  functions: dict[str, FunctionStats] = field(default_factory=dict)

  @property
  def dispatch_count(self) -> int:
    return sum(stats.dispatches for stats in self.functions.values())

  @property
  def total_dispatch_ns(self) -> float:
    return sum(stats.total_ns for stats in self.functions.values())

  def to_dict(self, steps: int | None = None, top: int | None = None) -> dict[str, Any]:
    functions = []
    total_ns = self.total_dispatch_ns
    for name, stats in sorted(
        self.functions.items(), key=lambda item: (-item[1].total_ns, item[0])
    ):
      functions.append(
          {
              "function": name,
              "dispatches": stats.dispatches,
              "total_ms": stats.total_ns / 1e6,
              "mean_us": (
                  stats.total_ns / stats.dispatches / 1e3
                  if stats.dispatches
                  else 0.0
              ),
              "share": stats.total_ns / total_ns if total_ns else 0.0,
              "min_us": (
                  stats.min_ns / 1e3 if stats.min_ns is not None else None
              ),
              "max_us": (
                  stats.max_ns / 1e3 if stats.max_ns is not None else None
              ),
              "dispatches_per_step": (
                  stats.dispatches / steps if steps else None
              ),
              "ms_per_step": stats.total_ns / 1e6 / steps if steps else None,
          }
      )
    if top is not None:
      functions = functions[:top]
    result: dict[str, Any] = {
        "source": self.source,
        "rank": self.rank,
        "session_id": self.session_id,
        "row_count": self.row_count,
        "dropped_records": self.dropped_records,
        "command_buffers": self.command_buffer_count,
        "command_buffer_ms": self.command_buffer_ns / 1e6,
        "dispatch_count": self.dispatch_count,
        "total_dispatch_ms": total_ns / 1e6,
        "dispatches_per_step": self.dispatch_count / steps if steps else None,
        "ms_per_step": total_ns / 1e6 / steps if steps else None,
        "functions": functions,
    }
    return result


def _numeric(row: dict[str, Any], key: str, fallback: str | None = None) -> float:
  value = row.get(key)
  if value is None and fallback is not None:
    value = row.get(fallback)
  if value is None:
    return 0.0
  return float(value)


def summarize_rows(
    rows: Iterable[dict[str, Any]],
    *,
    source: str = "<rows>",
    rank: int | None = None,
    session_id: int | None = None,
) -> ProfileSummary:
  """Aggregates jsonl statistics rows into a :class:`ProfileSummary`."""
  summary = ProfileSummary(source=source, rank=rank, session_id=session_id)
  for row in rows:
    if row.get("type") == "statistics_summary":
      summary.row_count += int(row.get("row_count") or 0)
      summary.dropped_records += int(row.get("dropped_record_count") or 0)
      continue
    if row.get("type") != "statistics_row":
      continue
    row_type = row.get("row_type")
    if rank is not None:
      ordinal = row.get("physical_device_ordinal")
      if ordinal is not None and int(ordinal) != rank:
        continue
    if session_id is not None:
      row_session = row.get("session_id")
      if row_session is not None and int(row_session) != session_id:
        continue
    if row_type == "dispatch_function":
      name = row.get("function_name") or "<unnamed>"
      stats = summary.functions.setdefault(str(name), FunctionStats())
      count = int(row.get("sample_count") or 0)
      total_ns = _numeric(row, "total_duration_ns")
      min_ns = row.get("minimum_duration_ns")
      max_ns = row.get("maximum_duration_ns")
      stats.add(
          count,
          total_ns,
          float(min_ns) if min_ns is not None else None,
          float(max_ns) if max_ns is not None else None,
      )
    elif row_type == "dispatch_command_buffer":
      summary.command_buffer_count += int(row.get("sample_count") or 0)
      summary.command_buffer_ns += _numeric(row, "total_duration_ns")
  return summary


def load_profile(
    path: str | Path,
    *,
    rank: int | None = None,
    session_id: int | None = None,
) -> ProfileSummary:
  """Loads a jsonl statistics capture from disk."""
  path = Path(path)
  rows = []
  with path.open("r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, 1):
      line = line.strip()
      if not line:
        continue
      try:
        row = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}:{line_number}: invalid JSON: {exc.msg}"
        ) from exc
      if isinstance(row, dict):
        rows.append(row)
  return summarize_rows(
      rows, source=str(path), rank=rank, session_id=session_id
  )


def _pct(candidate: float, baseline: float) -> float | None:
  if baseline == 0:
    return None
  return (candidate - baseline) / baseline * 100.0


def compare_summaries(
    baseline: ProfileSummary,
    candidate: ProfileSummary,
    *,
    steps: int | None = None,
    max_dispatch_growth: float = 0.0,
    max_time_regression_pct: float = 0.0,
) -> dict[str, Any]:
  """Compares two captures and returns acceptance facts without GPU runs."""
  base_ms = baseline.total_dispatch_ns / 1e6
  cand_ms = candidate.total_dispatch_ns / 1e6
  dispatch_delta = candidate.dispatch_count - baseline.dispatch_count
  dispatch_pct = _pct(candidate.dispatch_count, baseline.dispatch_count)
  time_pct = _pct(cand_ms, base_ms)
  per_function = []
  all_names = sorted(set(baseline.functions) | set(candidate.functions))
  for name in all_names:
    base = baseline.functions.get(name, FunctionStats())
    cand = candidate.functions.get(name, FunctionStats())
    per_function.append(
        {
            "function": name,
            "baseline_dispatches": base.dispatches,
            "candidate_dispatches": cand.dispatches,
            "dispatch_delta": cand.dispatches - base.dispatches,
            "baseline_ms": base.total_ns / 1e6,
            "candidate_ms": cand.total_ns / 1e6,
            "ms_delta": (cand.total_ns - base.total_ns) / 1e6,
            "ms_delta_pct": _pct(cand.total_ns, base.total_ns),
        }
    )
  accepted = (
      candidate.dropped_records == 0
      and dispatch_delta <= max_dispatch_growth
      and (time_pct is None or time_pct <= max_time_regression_pct)
  )
  return {
      "accepted": accepted,
      "baseline": baseline.to_dict(steps=steps),
      "candidate": candidate.to_dict(steps=steps),
      "dispatch_delta": dispatch_delta,
      "dispatch_delta_pct": dispatch_pct,
      "time_delta_ms": cand_ms - base_ms,
      "time_delta_pct": time_pct,
      "per_function": per_function,
  }


def _format_summary(summary: dict[str, Any]) -> str:
  lines = [
      f"source: {summary['source']}",
      f"dispatch_count: {summary['dispatch_count']}",
      f"total_dispatch_ms: {summary['total_dispatch_ms']:.3f}",
  ]
  if summary.get("dispatches_per_step") is not None:
    lines.append(f"dispatches_per_step: {summary['dispatches_per_step']:.2f}")
    lines.append(f"ms_per_step: {summary['ms_per_step']:.3f}")
  lines.append(f"dropped_records: {summary['dropped_records']}")
  for entry in summary["functions"]:
    lines.append(
        "  {function}: {dispatches} dispatches, {total_ms:.3f} ms"
        " ({share:.1%}), mean {mean_us:.2f} us".format(**entry)
    )
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest="command", required=True)

  summary_parser = subparsers.add_parser("summary")
  summary_parser.add_argument("profile")
  summary_parser.add_argument("--steps", type=int)
  summary_parser.add_argument("--top", type=int)
  summary_parser.add_argument("--rank", type=int)
  summary_parser.add_argument("--session-id", type=int)
  summary_parser.add_argument("--json", action="store_true")

  compare_parser = subparsers.add_parser("compare")
  compare_parser.add_argument("baseline")
  compare_parser.add_argument("candidate")
  compare_parser.add_argument("--steps", type=int)
  compare_parser.add_argument("--rank", type=int)
  compare_parser.add_argument("--session-id", type=int)
  compare_parser.add_argument("--json", action="store_true")

  args = parser.parse_args(argv)
  if args.command == "summary":
    summary = load_profile(
        args.profile, rank=args.rank, session_id=args.session_id
    )
    payload = summary.to_dict(steps=args.steps, top=args.top)
    if args.json:
      print(json.dumps(payload, indent=2, sort_keys=True))
    else:
      print(_format_summary(payload))
    return 0
  if args.command == "compare":
    baseline = load_profile(
        args.baseline, rank=args.rank, session_id=args.session_id
    )
    candidate = load_profile(
        args.candidate, rank=args.rank, session_id=args.session_id
    )
    payload = compare_summaries(baseline, candidate, steps=args.steps)
    if args.json:
      print(json.dumps(payload, indent=2, sort_keys=True))
    else:
      print(
          f"accepted: {payload['accepted']} | dispatches "
          f"{payload['dispatch_delta']:+d}"
          f" ({payload['dispatch_delta_pct'] or 0.0:+.2f}%) | device ms "
          f"{payload['time_delta_ms']:+.3f}"
          f" ({payload['time_delta_pct'] or 0.0:+.2f}%)"
      )
      for entry in payload["per_function"]:
        if entry["dispatch_delta"] or entry["ms_delta"]:
          print(
              "  {function}: {dispatch_delta:+d} dispatches,"
              " {ms_delta:+.3f} ms".format(**entry)
          )
    return 0 if payload["accepted"] else 1
  return 2


if __name__ == "__main__":
  raise SystemExit(main())
