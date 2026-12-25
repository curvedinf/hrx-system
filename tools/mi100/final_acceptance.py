# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Combine recorded W1-W5 and profile evidence into a final gate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.mi100 import acceptance, w1_w5_gate


def evaluate(
    result_paths: list[str],
    *,
    allow_greedy_diagnostic: bool = False,
    baseline_profile: str | None = None,
    candidate_profile: str | None = None,
    steps: int | None = None,
) -> dict:
  errors: list[str] = []
  captures = []
  expected_hashes: set[str] = set()
  corpus_hashes: set[str] = set()
  for path in result_paths:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    report = w1_w5_gate.validate_recorded_w1_w5(
        data, allow_greedy_diagnostic=allow_greedy_diagnostic
    )
    capture = {"path": path, **report}
    captures.append(capture)
    corpus_hashes.add(str(data.get("corpus_sha256", "")))
    for group in ("w5_cold", "w1_warmed"):
      for row in data.get(group, []):
        if isinstance(row, dict) and row.get("content_sha256"):
          expected_hashes.add(str(row["content_sha256"]))
    warm = data.get("w1_warm_prefix")
    if isinstance(warm, dict) and warm.get("content_sha256"):
      expected_hashes.add(str(warm["content_sha256"]))
    if not report["accepted"]:
      errors.extend(f"{path}: {error}" for error in report["errors"])
  if len(corpus_hashes) > 1:
    errors.append("captures disagree on corpus_sha256")
  if len(result_paths) > 1 and len(expected_hashes) == 0:
    errors.append("captures contain no content hashes")
  profile_report = None
  if bool(baseline_profile) != bool(candidate_profile):
    errors.append("both --profile-baseline and --profile-candidate are required")
  elif baseline_profile and candidate_profile:
    baseline = acceptance.load_profile(baseline_profile)
    candidate = acceptance.load_profile(candidate_profile)
    profile_report = acceptance.compare_summaries(
        baseline, candidate, steps=steps
    )
    # Profile evidence is reported for review when comparing recorded runs
    # produced with matching package/config; do not make it mandatory for a
    # single-arm diagnostic capture.
  recipe_ready = all(c["recipe_sampling_present"] for c in captures) if captures else False
  diagnostic_only = all(c["diagnostic_only"] for c in captures) if captures else False
  accepted = not errors and bool(captures) and (
      recipe_ready or (allow_greedy_diagnostic and diagnostic_only)
  )
  return {
      "accepted": accepted,
      "recipe_sampling_present": recipe_ready,
      "diagnostic_only": diagnostic_only,
      "errors": errors,
      "captures": captures,
      "profile_compare": profile_report,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("results", nargs="+")
  parser.add_argument("--allow-greedy-diagnostic", action="store_true")
  parser.add_argument("--profile-baseline")
  parser.add_argument("--profile-candidate")
  parser.add_argument("--steps", type=int)
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args(argv)
  report = evaluate(
      args.results,
      allow_greedy_diagnostic=args.allow_greedy_diagnostic,
      baseline_profile=args.profile_baseline,
      candidate_profile=args.profile_candidate,
      steps=args.steps,
  )
  if args.json:
    print(json.dumps(report, indent=2, sort_keys=True))
  else:
    print(
        f"accepted: {report['accepted']} | recipe_sampling: "
        f"{report['recipe_sampling_present']} | diagnostic_only: "
        f"{report['diagnostic_only']} | captures: {len(report['captures'])}"
    )
    for error in report["errors"]:
      print(f"error: {error}")
  return 0 if report["accepted"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
