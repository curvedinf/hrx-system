# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import w1_w5_gate as gate


def _row(cache=0):
  return {
      "cache_n": [cache] * 4,
      "median_ms_per_step": 50.0,
      "fanout_wall_s": 2.0,
      "ranks": [
          {
              "content_sha256": "a" * 64,
              "usage": {"prompt_tokens": cache + 10, "completion_tokens": 8},
          }
          for _ in range(4)
      ],
  }


def _recorded(sampling, label="recipe W1-W5"):
  return {
      "label": label,
      "corpus_sha256": "d" * 64,
      "models": [f"m{i}" for i in range(4)],
      "sampling": sampling,
      "w5_cold": [_row() for _ in range(3)],
      "w1_warm_prefix": _row(17500),
      "w1_warmed": [_row(17408) for _ in range(3)],
  }


class GateTest(unittest.TestCase):
  def test_accepts_recipe_sampling_capture(self):
    report = gate.validate_recorded_w1_w5(
        _recorded({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    )
    self.assertTrue(report["accepted"])
    self.assertTrue(report["recipe_sampling_present"])

  def test_greedy_capture_requires_diagnostic_opt_in(self):
    data = _recorded(
        {"temperature": 0, "top_p": 1, "top_k": 1},
        "greedy diagnostic; not a recipe W1-W5 accepted arm",
    )
    self.assertFalse(gate.validate_recorded_w1_w5(data)["accepted"])
    report = gate.validate_recorded_w1_w5(
        data, allow_greedy_diagnostic=True
    )
    self.assertTrue(report["accepted"])
    self.assertFalse(report["recipe_sampling_present"])

  def test_row_digest_cannot_replace_missing_rank_evidence(self):
    data = _recorded({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    row = data["w5_cold"][0]
    row["content_sha256"] = "a" * 64
    del row["ranks"][2]["content_sha256"]
    self.assertFalse(gate.validate_recorded_w1_w5(data)["accepted"])
    row["ranks"][2]["content"] = "different"
    self.assertFalse(gate.validate_recorded_w1_w5(data)["accepted"])

  def test_invalid_recipe_and_bad_measurements(self):
    for field, value in (("cache_n", []), ("median_ms_per_step", float("nan")),
                         ("fanout_wall_s", 0), ("content_sha256", "a")):
      data = _recorded({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
      data["w1_warmed"][1][field] = value
      self.assertFalse(gate.validate_recorded_w1_w5(data)["accepted"])
    data = _recorded({"temperature": 0.4, "top_p": 0.95, "top_k": 5})
    self.assertFalse(gate.validate_recorded_w1_w5(data, allow_greedy_diagnostic=True)["accepted"])

  def test_rejects_rank_disagreement_and_cache_miss(self):
    data = _recorded({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    data["w5_cold"][0]["ranks"][1]["content_sha256"] = "different"
    data["w1_warmed"][0]["cache_n"] = [0, 0, 0, 0]
    report = gate.validate_recorded_w1_w5(data)
    self.assertFalse(report["accepted"])
    self.assertTrue(any("disagree" in error for error in report["errors"]))
    self.assertTrue(any("prefix-cache" in error for error in report["errors"]))


if __name__ == "__main__":
  unittest.main()
