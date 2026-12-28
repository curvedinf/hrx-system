# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Qualify every command in the unchanged upstream-style fixture on gfx908.

Run with the paths to loom-check, loom-compile and the fixture. Pass --report
to write the compiler decisions and resource evidence as a JSON document.
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import unittest

# Minimum occupancy is the measured gfx908 tier for each specialized product.
# Rejected pairs retain their two original dispatches.
EXPECTED = {
    "vertical_row": ("vertical", "none", 100),
    "horizontal_row": ("horizontal", "none", 100),
    "guarded_geometry": ("horizontal", "none", 80),
    "unmatched_fallback": ("none", "barrier-conflict", 0),
    "unproven_alias": ("none", "alias-conflict", 0),
}


def run(*command, expected=0):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != expected:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


def emit(check, root, name, package, target):
    # Ask for the structured replacement of an empty expectation, then run
    # that exact product through the checker again. Never update the fixture.
    path = root / f"{name}-{target}.loom-test"
    source = f"// RUN: emit command-program @{name} {target}\n{package}// ----\n"
    path.write_text(source + "capture\n")
    document = json.loads(run(check, "--json=all", path, expected=1))
    (case,) = document["cases"]
    if case["diagnostics"] or case["update_edit"]["kind"] != "replace_expected_output":
        raise AssertionError(document)
    output = case["update_edit"]["text"]
    path.write_text(source + output)
    run(check, path)
    return output


class UpstreamFixtureGateTest(unittest.TestCase):
    def compile_product(self, root, name, product, floor):
        # A single planned product follows the command-program function.
        match = re.search(r"(?m)^kernel.def retain @__launch_fusion_kernel_", product)
        self.assertIsNotNone(match, product)
        self.assertEqual(product.count("kernel.def "), 1)
        source = root / f"{name}.loom"
        source.write_text(product[match.start() :])
        report_path = root / f"{name}.json"
        artifact = root / f"{name}.o"
        run(
            ARGS.compiler,
            source,
            "--target=amdgpu:gfx908",
            "--compile-report=details",
            f"--compile-report-output={report_path}",
            f"--output={artifact}",
        )
        self.assertGreater(artifact.stat().st_size, 0)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["status"]["code"], 0)
        self.assertEqual(report["target_family"], "amdgpu")
        self.assertEqual(report["target_key"], "gfx908")
        self.assertEqual(report["entries"]["count"], 1)
        (entry,) = report["entries"]["rows"]
        resources = entry["target_resources"]
        self.assertTrue(resources["residency"]["launchable"])
        self.assertGreaterEqual(resources["occupancy_percent"], floor)
        self.assertIn(resources["scalar"]["final"]["register_count"], range(1, 103))
        self.assertIn(resources["vector"]["final"]["register_count"], range(1, 257))
        self.assertIn(entry["local_memory_bytes"], range(65537))
        self.assertGreater(entry["instruction_count"], 0)
        for key in (
            "allocation_spill_count",
            "allocation_spill_plan_count",
            "allocation_materialized_spill_storage_bytes",
            "allocation_materialized_spill_store_count",
            "allocation_materialized_reload_count",
        ):
            self.assertEqual(entry[key], 0, key)
        return {
            "target": report["target_key"],
            "occupancy_percent": resources["occupancy_percent"],
            "limiting_resource": resources["limiting_resource"],
            "sgpr": resources["scalar"]["final"]["register_count"],
            "vgpr": resources["vector"]["final"]["register_count"],
            "lds_bytes": entry["local_memory_bytes"],
            "spills": entry["allocation_spill_count"],
            "instructions": entry["instruction_count"],
            "instruction_mix": entry["static_instruction_mix"],
        }

    def test_unchanged_fixture_and_every_decision(self):
        original = ARGS.fixture.read_bytes()
        run(ARGS.check, ARGS.fixture)
        rows = {}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for case in original.decode().split("// ===="):
                directive, _, rest = case.partition(
                    "// RUN: with-checks emit command-program @"
                )
                name, _, body = rest.partition(" report\n")
                self.assertIn(name, EXPECTED, directive)
                self.assertNotIn(name, rows)
                package, separator, _ = body.partition("// ----")
                self.assertTrue(separator)
                kind, reason, floor = EXPECTED[name]
                report = emit(ARGS.check, root, name, package, "report")
                (line,) = re.findall(
                    r"(?m)^COMPILE-REPORT: fusion_row\[0\] (.*)$", report
                )
                decision = dict(field.split("=", 1) for field in line.split())
                self.assertEqual(decision["kind"], kind)
                self.assertEqual(decision["reason"], reason)
                self.assertEqual(decision["fused"], "true" if floor else "false")
                self.assertEqual(int(decision["launches_saved"]), int(bool(floor)))
                self.assertEqual(report.count(": dispatch_direct "), 1 if floor else 2)
                self.assertEqual(int(decision["product_id"]), int(bool(floor)))
                self.assertEqual(decision["product_reused"], "false")
                self.assertEqual(decision["same_wave"], "false")
                if floor:
                    self.assertEqual(decision["storage_known"], "true")
                rows[name] = {"decision": decision}
                if floor:
                    self.assertGreater(int(decision["expected_savings_ns"]), 0)
                    product = emit(ARGS.check, root, name, package, "kernels")
                    rows[name]["resources"] = self.compile_product(
                        root, name, product, floor
                    )
        self.assertEqual(rows.keys(), EXPECTED.keys())
        self.assertEqual(ARGS.fixture.read_bytes(), original)
        if ARGS.report:
            ARGS.report.write_text(
                json.dumps(
                    {
                        "fixture_sha256": hashlib.sha256(original).hexdigest(),
                        "cases": rows,
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("check", "compiler", "fixture"):
        parser.add_argument(key, type=pathlib.Path)
    parser.add_argument("--report", type=pathlib.Path)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__, *remaining])
