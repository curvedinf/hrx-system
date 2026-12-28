# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Offline gate for the untouched upstream-definition fusion fixture.

The checked-in fixture package is compiled twice through the real command
program path while its bytes are hashed, then a generated fused kernel source
product is compiled for gfx908 and checked against target resource ceilings
from the structured compile report.
"""

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

LOOM_CHECK = pathlib.Path(sys.argv.pop(1)).resolve()
LOOM_COMPILE = pathlib.Path(sys.argv.pop(1)).resolve()
FIXTURE = pathlib.Path(sys.argv.pop(1)).resolve()


def _file_digest(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_kernel_product_output(actual_output: str) -> str:
  lines = actual_output.splitlines()
  start = 0
  for index, line in enumerate(lines):
    if "low.func.def" in line:
      for closing in range(index + 1, len(lines)):
        if lines[closing].strip() == "}":
          start = closing + 1
          break
      break
  module_lines = lines[start:]
  while module_lines and not module_lines[0].strip():
    module_lines.pop(0)
  return "\n".join(module_lines) + "\n"


class UpstreamFixtureGateTest(unittest.TestCase):

  def test_fixture_is_compiled_without_mutation_and_contained(self):
    before = _file_digest(FIXTURE)
    result = subprocess.run(
        [str(LOOM_CHECK), str(FIXTURE)],
        capture_output=True,
        text=True,
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    self.assertEqual(_file_digest(FIXTURE), before)

  def test_generated_fused_kernel_contained_on_gfx908(self):
    fixture_text = FIXTURE.read_text(encoding="utf-8")
    cases = fixture_text.split("// ====")
    guarded_case = None
    for case in cases:
      if "@guarded_geometry" in case:
        guarded_case = case
        break
    self.assertIsNotNone(guarded_case)
    run_index = guarded_case.index("// RUN:")
    body_start = guarded_case.index("\n", run_index) + 1
    golden_index = guarded_case.index("// ----")
    package_ir = guarded_case[body_start:golden_index]
    with tempfile.TemporaryDirectory() as directory:
      root = pathlib.Path(directory)
      probe = root / "guarded.loom-test"
      probe.write_text(
          "// RUN: emit command-program @guarded_geometry kernels\n"
          + package_ir
          + "// ----\n"
          + "placeholder\n",
          encoding="utf-8",
      )
      result = subprocess.run(
          [str(LOOM_CHECK), str(probe)],
          capture_output=True,
          text=True,
      )
      self.assertNotEqual(result.returncode, 0)
      actual_lines = []
      in_actual = False
      combined = result.stdout + "\n" + result.stderr
      for line in combined.splitlines():
        if line.startswith("+++ actual"):
          in_actual = True
          continue
        if line.startswith("--- expected"):
          in_actual = False
          continue
        if in_actual and line.startswith("+"):
          actual_lines.append(line[1:])
      self.assertTrue(actual_lines, combined)
      module_text = _extract_kernel_product_output("\n".join(actual_lines))
      self.assertIn("kernel.def", module_text)
      module_path = root / "fused.loom"
      module_path.write_text(module_text, encoding="utf-8")
      report_path = root / "report.json"
      output_path = root / "fused.o"
      compile_result = subprocess.run(
          [
              str(LOOM_COMPILE),
              str(module_path),
              "--target=amdgpu:gfx908",
              "--compile-report=details",
              f"--compile-report-output={report_path}",
              f"--output={output_path}",
          ],
          capture_output=True,
          text=True,
      )
      self.assertEqual(compile_result.returncode, 0,
                       compile_result.stdout + compile_result.stderr)
      report = json.loads(report_path.read_text(encoding="utf-8"))
      self.assertEqual(report["status"]["code"], 0)
      self.assertGreaterEqual(report["entries"]["count"], 1)
      for entry in report["entries"]["rows"]:
        resources = entry["target_resources"]
        self.assertTrue(resources["residency"]["launchable"])
        self.assertGreater(resources["occupancy_percent"], 0)
        self.assertLessEqual(resources["scalar"]["final"]["register_count"], 102)
        self.assertLessEqual(resources["vector"]["final"]["register_count"], 256)
        self.assertLessEqual(entry["local_memory_bytes"], 65536)
        self.assertEqual(entry["allocation_spill_count"], 0)


if __name__ == "__main__":
  unittest.main()
