# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import hashlib
import json
import pathlib
import tempfile
import unittest

from tools.mi100 import final_acceptance


def _row(cache=0, content="abc"):
  content = hashlib.sha256(content.encode()).hexdigest()
  return {
      "cache_n": [cache] * 4,
      "median_ms_per_step": 50.0,
      "fanout_wall_s": 2.0,
      "content_sha256": content,
      "ranks": [
          {
              "content_sha256": content,
              "usage": {"prompt_tokens": cache + 10, "completion_tokens": 8},
          }
          for _ in range(4)
      ],
  }


def _data(sampling, content="abc"):
  return {
      "label": "recipe W1-W5" if sampling["temperature"] > 0 else "greedy diagnostic; not a recipe W1-W5 accepted arm",
      "corpus_sha256": "d" * 64,
      "models": [f"m{i}" for i in range(4)],
      "sampling": sampling,
      "w5_cold": [_row(content=content) for _ in range(3)],
      "w1_warm_prefix": _row(17500, content),
      "w1_warmed": [_row(17408, content) for _ in range(3)],
  }


class FinalAcceptanceTest(unittest.TestCase):
  def _write(self, root, name, data):
    path = pathlib.Path(root) / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)

  def test_recipe_capture_accepted(self):
    with tempfile.TemporaryDirectory() as root:
      path = self._write(root, "a.json", _data({"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
      report = final_acceptance.evaluate([path])
    self.assertTrue(report["accepted"])
    self.assertTrue(report["recipe_sampling_present"])

  def test_greedy_diagnostic_requires_opt_in(self):
    with tempfile.TemporaryDirectory() as root:
      path = self._write(root, "a.json", _data({"temperature": 0, "top_p": 1, "top_k": 1}))
      self.assertFalse(final_acceptance.evaluate([path])["accepted"])
      report = final_acceptance.evaluate([path], allow_greedy_diagnostic=True)
    self.assertTrue(report["accepted"])

  def test_checks_greedy_output_at_each_position(self):
    with tempfile.TemporaryDirectory() as root:
      data = _data({"temperature": 0, "top_p": 1, "top_k": 1})
      data["w5_cold"][0] = _row(content="second")
      first = self._write(root, "a.json", data)
      data["w5_cold"].reverse()
      second = self._write(root, "b.json", data)
      report = final_acceptance.evaluate([first, second], allow_greedy_diagnostic=True)
    self.assertFalse(report["accepted"])
    self.assertTrue(any("greedy outputs disagree" in e for e in report["errors"]))

  def test_rejects_disagreeing_content_and_corpus(self):
    with tempfile.TemporaryDirectory() as root:
      first = self._write(root, "a.json", _data({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "abc"))
      second_data = _data({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xyz")
      second_data["corpus_sha256"] = "other"
      second = self._write(root, "b.json", second_data)
      report = final_acceptance.evaluate([first, second])
    self.assertFalse(report["accepted"])
    self.assertTrue(any("corpus_sha256" in error for error in report["errors"]))


if __name__ == "__main__":
  unittest.main()
