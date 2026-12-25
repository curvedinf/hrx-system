# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate recorded W1-W5 shaped NemoChonk probe JSON without running tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _check_rows(rows: list[dict[str, Any]], name: str, errors: list[str]) -> None:
  for index, row in enumerate(rows):
    ranks = row.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != 4:
      errors.append(f"{name}[{index}]: expected four rank results")
      continue
    hashes = {rank.get("content_sha256") or row.get("content_sha256") for rank in ranks}
    if len(hashes) != 1:
      errors.append(f"{name}[{index}]: ranks disagree on content")
    prompt_tokens = {
        rank.get("usage", {}).get("prompt_tokens") for rank in ranks
    }
    completion_tokens = {
        rank.get("usage", {}).get("completion_tokens") for rank in ranks
    }
    if len(prompt_tokens) != 1 or len(completion_tokens) != 1:
      errors.append(f"{name}[{index}]: rank usage counters disagree")
    if not isinstance(row.get("fanout_wall_s"), (int, float)):
      errors.append(f"{name}[{index}]: missing fanout wall time")
    if not isinstance(row.get("median_ms_per_step"), (int, float)):
      errors.append(f"{name}[{index}]: missing ms/step diagnostic")


def validate_recorded_w1_w5(
    data: dict[str, Any], *, allow_greedy_diagnostic: bool = False
) -> dict[str, Any]:
  errors: list[str] = []
  for key in ("corpus_sha256", "models", "sampling", "w5_cold", "w1_warm_prefix", "w1_warmed"):
    if key not in data:
      errors.append(f"missing required field: {key}")
  models = data.get("models", [])
  if len(models) != 4:
    errors.append("expected four shard models")
  w5 = data.get("w5_cold", [])
  if not isinstance(w5, list) or len(w5) != 3:
    errors.append("expected three W5-shaped cold rows")
  else:
    _check_rows(w5, "w5_cold", errors)
    if any(row.get("cache_n", [None] * 4) != [0, 0, 0, 0] for row in w5):
      errors.append("W5 cold rows must report empty prefix cache on all ranks")
  warm_prefix = data.get("w1_warm_prefix", {})
  if not isinstance(warm_prefix, dict) or not warm_prefix:
    errors.append("missing W1 warm-prefix row")
  else:
    _check_rows([warm_prefix], "w1_warm_prefix", errors)
  warmed = data.get("w1_warmed", [])
  if not isinstance(warmed, list) or len(warmed) != 3:
    errors.append("expected three W1 warmed rows")
  else:
    _check_rows(warmed, "w1_warmed", errors)
    cached = [min(row.get("cache_n", [0] * 4)) for row in warmed]
    if any(value < 16384 for value in cached):
      errors.append("W1 warmed rows must show retained prefix-cache hits")
  sampling = data.get("sampling", {})
  recipe_sampling = (
      isinstance(sampling, dict)
      and sampling.get("temperature", 0) > 0
      and isinstance(sampling.get("top_p"), (int, float))
      and 0 < sampling["top_p"] <= 1
      and int(sampling.get("top_k", 0)) > 1
  )
  diagnostic_only = str(data.get("label", "")).lower().find("greedy diagnostic") >= 0
  if not recipe_sampling and not allow_greedy_diagnostic:
    errors.append(
        "recorded capture is greedy-only; pass --allow-greedy-diagnostic for "
        "explicit diagnostic acceptance, not recipe sampling acceptance"
    )
  if diagnostic_only and recipe_sampling:
    errors.append("diagnostic capture cannot claim recipe sampling")
  measurements = {}
  for name, rows in (("w5_cold", w5), ("w1_warmed", warmed)):
    if isinstance(rows, list) and rows:
      measurements[name] = {
          "ms_per_step_median": sorted(
              row.get("median_ms_per_step", 0.0) for row in rows
          )[len(rows) // 2],
          "fanout_wall_s_median": sorted(
              row.get("fanout_wall_s", 0.0) for row in rows
          )[len(rows) // 2],
      }
  return {
      "accepted": not errors,
      "recipe_sampling_present": recipe_sampling,
      "diagnostic_only": diagnostic_only,
      "errors": errors,
      "measurements": measurements,
      "corpus_sha256": data.get("corpus_sha256"),
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("results")
  parser.add_argument("--allow-greedy-diagnostic", action="store_true")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args(argv)
  data = json.loads(Path(args.results).read_text(encoding="utf-8"))
  report = validate_recorded_w1_w5(
      data, allow_greedy_diagnostic=args.allow_greedy_diagnostic
  )
  if args.json:
    print(json.dumps(report, indent=2, sort_keys=True))
  else:
    print(
        f"accepted: {report['accepted']} | recipe_sampling: "
        f"{report['recipe_sampling_present']} | diagnostic_only: "
        f"{report['diagnostic_only']}"
    )
    for error in report["errors"]:
      print(f"error: {error}")
  return 0 if report["accepted"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
