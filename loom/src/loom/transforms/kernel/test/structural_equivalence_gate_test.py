# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

"""Equivalent fusion opportunities for independently authored programs.

Run with the paths to loom-check and the structural-equivalence fixture.
Each program in the fixture is compiled on its own and the fusion decision
the compiler reports is compared across programs: the same canonical structure
must receive the same opportunity, down to the structural identity, however
it was authored, while a different dataflow or a different constant must
produce a different identity.
"""

import argparse
import json
import pathlib
import re
import subprocess
import tempfile
import unittest

RUN = re.compile(r"(?m)^// RUN: with-checks emit command-program @(\w+) report\n")
SEPARATOR = "// ----\n"
ROW = re.compile(r"(?m)^COMPILE-REPORT: fusion_row\[0\] (.*)$")


def programs(fixture):
    """Yields (root, program text) for every case in the fixture."""
    cases = []
    for chunk in fixture.read_text().split("// ====\n"):
        match = RUN.search(chunk)
        if match is None:
            continue
        program = chunk[match.end() : chunk.index(SEPARATOR)]
        cases.append((match.group(1), program))
    if not cases:
        raise AssertionError("no programs found in the fixture")
    return cases


def fusion_row(check, directory, root, program):
    """Compiles one program and returns its fusion decision as a mapping."""
    path = directory / f"{root}.loom-test"
    path.write_text(
        f"// RUN: emit command-program @{root} report\n{program}{SEPARATOR}capture\n"
    )
    result = subprocess.run([check, "--json=all", path], capture_output=True, text=True)
    # An empty expectation always asks for replacement; that text is the
    # compiler's actual output.
    if result.returncode != 1:
        raise AssertionError(result.stdout + result.stderr)
    (case,) = json.loads(result.stdout)["cases"]
    if case["diagnostics"] or case["update_edit"]["kind"] != "replace_expected_output":
        raise AssertionError(case)
    output = case["update_edit"]["text"]
    match = ROW.search(output)
    if match is None:
        raise AssertionError(output)
    return dict(field.split("=", 1) for field in match.group(1).split(" "))


class StructuralEquivalenceGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        with tempfile.TemporaryDirectory() as directory:
            directory = pathlib.Path(directory)
            for root, program in programs(ARGS.fixture):
                cls.rows[root] = fusion_row(ARGS.check, directory, root, program)

    def test_independent_authoring_gets_the_same_opportunity(self):
        # Another spelling of the reference program, and a commuted addition.
        self.assertEqual(self.rows["lane_pair"], self.rows["independent_pair"])
        self.assertEqual(self.rows["two_operand"], self.rows["commuted"])

    def test_equivalent_programs_all_fuse_the_same_way(self):
        for name, row in self.rows.items():
            self.assertEqual(row["kind"], "vertical", name)
            self.assertEqual(row["reason"], "none", name)
            self.assertEqual(row["match"], "row-elementwise-chain", name)
            self.assertEqual(row["fused"], "true", name)
            self.assertEqual(
                row["provider"], "portable-single-workgroup-vertical", name
            )

    def test_different_structure_keeps_a_different_identity(self):
        hashes = {name: row["structural_hash"] for name, row in self.rows.items()}
        # An added operation, a distinct second operand and a changed constant.
        self.assertNotEqual(hashes["two_operand"], hashes["extra_scale"])
        self.assertNotEqual(hashes["lane_pair"], hashes["two_operand"])
        self.assertNotEqual(hashes["lane_pair"], hashes["offset_consumer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("check", "fixture"):
        parser.add_argument(key, type=pathlib.Path)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__, *remaining])
