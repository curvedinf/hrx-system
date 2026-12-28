# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate recorded W1-W5 shaped NemoChonk probe JSON without running tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
  from .fusion_evidence import positive, sha256
else:
  from fusion_evidence import positive, sha256


def _check_rows(rows, name, models, errors, digests):
  for index, row in enumerate(rows):
    label = f"{name}[{index}]"
    if not isinstance(row, dict):
      errors.append(f"{label}: expected a request")
      continue
    ranks = row.get("ranks")
    if (not isinstance(ranks, list) or len(ranks) != 4 or
        any(not isinstance(rank, dict) for rank in ranks)):
      errors.append(f"{label}: expected four rank results")
      continue
    if any("model" in r for r in ranks) and [r.get("model") for r in ranks] != models:
      errors.append(f"{label}: rank order disagrees with models")

    # A row digest alone is not four observations. C1 includes the text of
    # each response. An anonymized capture must retain a digest per rank.
    hashes = []
    for rank in ranks:
      digest = rank.get("content_sha256")
      if "content" in rank:
        if not isinstance(rank["content"], str):
          errors.append(f"{label}: invalid rank content")
          continue
        actual = hashlib.sha256(rank["content"].encode()).hexdigest()
        if "content_sha256" in rank and digest != actual:
          errors.append(f"{label}: rank digest disagrees with content")
        digest = actual
      if not sha256(digest):
        errors.append(f"{label}: missing or invalid rank content digest")
        continue
      hashes.append(digest)
    if len(hashes) != 4 or len(set(hashes)) != 1:
      errors.append(f"{label}: ranks disagree on content")
    else:
      digests[label] = hashes[0]
      if row.get("content_sha256", hashes[0]) != hashes[0]:
        errors.append(f"{label}: row digest disagrees with ranks")

    for field, summary in (("prompt_tokens", "prompt_tokens"),
                           ("completion_tokens", "output_tokens")):
      counts = [r["usage"].get(field) for r in ranks if isinstance(r.get("usage"), dict)]
      if (len(counts) != 4 or any(type(n) is not int or n < 1 for n in counts)
          or len(set(counts)) != 1 or row.get(summary, counts[0]) != counts[0]):
        errors.append(f"{label}: invalid or disagreeing {field}")
    if not positive(row.get("fanout_wall_s")) or not positive(row.get("median_ms_per_step")):
      errors.append(f"{label}: invalid fanout or step time")
    cached = row.get("cache_n")
    if (not isinstance(cached, list) or len(cached) != 4 or
        any(type(n) is not int or n < 0 for n in cached) or len(set(cached)) != 1):
      errors.append(f"{label}: invalid per-rank prefix-cache counts")
    elif name == "w5_cold" and cached[0]:
      errors.append(f"{label}: W5 cold rows must report empty prefix cache on all ranks")
    elif name == "w1_warmed" and cached[0] < 16384:
      errors.append(f"{label}: W1 warmed rows must show retained prefix-cache hits")


def validate_recorded_w1_w5(
    data: dict[str, Any], *, allow_greedy_diagnostic: bool = False
) -> dict[str, Any]:
  errors: list[str] = []
  for key in ("corpus_sha256", "models", "sampling", "w5_cold", "w1_warm_prefix", "w1_warmed"):
    if key not in data:
      errors.append(f"missing required field: {key}")
  if not sha256(data.get("corpus_sha256")):
    errors.append("invalid corpus_sha256")
  models = data.get("models", [])
  if (not isinstance(models, list) or len(models) != 4 or
      any(not isinstance(m, str) or not m for m in models) or len(set(models)) != 4):
    errors.append("expected four distinct shard models")
  digests = {}
  w5 = data.get("w5_cold", [])
  warmed = data.get("w1_warmed", [])
  for name, rows in (("w5_cold", w5), ("w1_warmed", warmed)):
    if not isinstance(rows, list) or len(rows) != 3:
      errors.append(f"expected three {name} rows")
    else:
      _check_rows(rows, name, models, errors, digests)
  _check_rows([data.get("w1_warm_prefix")], "w1_warm_prefix", models, errors, digests)
  if "warmup_short" in data:
    _check_rows([data["warmup_short"]], "warmup_short", models, errors, digests)

  sampling = data.get("sampling")
  recipe_sampling = (
      isinstance(sampling, dict)
      and type(sampling.get("temperature")) in (float, int)
      and sampling.get("temperature") == 1.0
      and sampling.get("top_p") == 0.95
      and sampling.get("top_k") == 20
  )
  diagnostic_only = sampling == {"temperature": 0, "top_p": 1, "top_k": 1}
  if not recipe_sampling and not (allow_greedy_diagnostic and diagnostic_only):
    errors.append("expected recipe sampling or explicit greedy diagnostic opt-in")
  if recipe_sampling and "greedy diagnostic" in str(data.get("label", "")).lower():
    errors.append("diagnostic capture cannot claim recipe sampling")
  measurements = {}
  for name, rows in (("w5_cold", w5), ("w1_warmed", warmed)):
    if not errors:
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
      "output_digests": digests,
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
