# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Cross-body reuse of pure ops in a fused kernel.

Run with the path to loom-check. Each test authors a pair of kernels that
read the same element of one buffer, fuses them with the launch-fusion pass
and inspects the fused kernel: the consumer's pure ops that the producer
already computed from the same inputs disappear, and everything else is
cloned. The programs are generated because the reuse table's capacity is
beyond what a maintained fixture should spell out by hand.
"""

import argparse
import json
import pathlib
import re
import subprocess
import tempfile
import unittest

# LOOM_KERNEL_FUSION_REUSE_CAPACITY and its limit in fusion_builder.c.
CAPACITY = 128
LIMIT = CAPACITY - 1
# Each chain step offers a constant and an add. Before the chain, the
# producer's zero offset and lane id take two slots of their own.
STEPS = 160
REUSED_STEPS = (LIMIT - 2) // 2

FUSED = re.compile(r"kernel\.def @__launch_fusion_0\(\) \{.*?\n\}\n", re.S)
RUN = "// RUN: pass launch-fusion\n"
SEPARATOR = "// ----\n"


def kernel(name, tag, body):
    """One kernel that loads its lane of a row and reduces what |body|
    computes from the load. |tag| keeps the two bodies' names apart."""
    return f"""kernel.def @{name}() {{
  %one = index.constant 1 : index
  %size = index.constant 64 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%size, %one, %one) : index
}} launch(%input: buffer, %output: buffer) {{
  %zero = index.constant 0 : offset
  %lane = kernel.workitem.id<x> : index
  %in = buffer.view %input[%zero] : buffer -> view<64xf32>
  %out_{tag} = buffer.view %output[%zero] : buffer -> view<1xf32>
  %v_{tag} = view.load %in[%lane] : view<64xf32> -> f32
{body}
  kernel.return
}}
"""


def chain(tag, count):
    """A decode-like chain: |count| distinct steps, each adding a new
    constant to the previous step's value, then a reduction of the last."""
    lines = []
    value = f"%v_{tag}"
    for step in range(1, count + 1):
        lines.append(f"  %c_{tag}{step} = scalar.constant {step}.0 : f32")
        lines.append(
            f"  %d_{tag}{step} = scalar.addf {value}, %c_{tag}{step} : f32"
        )
        value = f"%d_{tag}{step}"
    lines.append(f"  %r_{tag} = kernel.workgroup.reduce<addf> {value} : f32")
    lines.append(f"  view.store %r_{tag}, %out_{tag}[0] : f32, view<1xf32>")
    return "\n".join(lines)


def fused_kernel(check, directory, producer, consumer):
    """Fuses the two kernels through the module pass and returns the fused
    kernel's text."""
    path = directory / "reuse.loom-test"
    path.write_text(
        RUN
        + kernel("producer", "a", producer)
        + "\n"
        + kernel("consumer", "b", consumer)
        + f"""
command.def @pair() launch(%x: buffer, %y: buffer, %z: buffer) {{
  %a, %b, %c = buffer.assume.noalias %x, %y, %z : buffer, buffer, buffer
  kernel.launch @producer(%a, %b) : (buffer, buffer)
  kernel.launch @consumer(%a, %c) : (buffer, buffer)
  command.return
}}
{SEPARATOR}capture
"""
    )
    result = subprocess.run(
        [check, "--json=all", path], capture_output=True, text=True, timeout=120
    )
    # An empty expectation always asks for replacement; that text is the
    # compiler's actual output.
    if result.returncode != 1:
        raise AssertionError(result.stdout + result.stderr)
    (case,) = json.loads(result.stdout)["cases"]
    edit = case["update_edit"]
    if case["diagnostics"] or edit is None:
        raise AssertionError(case)
    if edit["kind"] != "replace_expected_output":
        raise AssertionError(case)
    output = edit["text"]
    match = FUSED.search(output)
    if match is None:
        raise AssertionError(output)
    return match.group(0)


def spelled(name):
    """Matches |name| as printed, with or without the $NN disambiguator a
    name takes when the fused kernel holds it more than once."""
    return re.escape(name) + r"(\$\d+)?"


def defined(fused, name):
    """True when |name| is a value of the fused kernel."""
    return re.search(rf"(?m)^\s*{spelled(name)} = ", fused) is not None


def used(fused, *operands):
    """True when some op of the fused kernel reads exactly |operands|."""
    operands_text = ", ".join(spelled(operand) for operand in operands)
    return re.search(r"(?m)^[^\n]* " + operands_text + r" :", fused)


class LaunchFusionReuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fused = {}
        with tempfile.TemporaryDirectory() as directory:
            directory = pathlib.Path(directory)
            cls.fused["short"] = fused_kernel(
                ARGS.check, directory, chain("a", 5), chain("b", 5)
            )
            # Well past what the table holds: every constant and every add
            # of the producer is a candidate, two per step.
            cls.fused["long"] = fused_kernel(
                ARGS.check, directory, chain("a", STEPS), chain("b", STEPS)
            )
            cls.fused["twins"] = fused_kernel(
                ARGS.check,
                directory,
                "\n".join(
                    [
                        "  %c_a = scalar.constant 3.0 : f32",
                        "  %p_a = scalar.addf %v_a, %c_a : f32",
                        "  %q_a = scalar.addf %v_a, %c_a : f32",
                        "  %sum_a = scalar.addf %p_a, %q_a : f32",
                        "  %r_a = kernel.workgroup.reduce<addf> %sum_a : f32",
                        "  view.store %r_a, %out_a[0] : f32, view<1xf32>",
                    ]
                ),
                "\n".join(
                    [
                        "  %c_b = scalar.constant 3.0 : f32",
                        "  %p_b = scalar.addf %v_b, %c_b : f32",
                        "  %sum_b = scalar.addf %p_b, %v_b : f32",
                        "  %r_b = kernel.workgroup.reduce<addf> %sum_b : f32",
                        "  view.store %r_b, %out_b[0] : f32, view<1xf32>",
                    ]
                ),
            )

    def test_short_chain_is_computed_once(self):
        fused = self.fused["short"]
        for step in range(1, 6):
            self.assertFalse(defined(fused, f"%c_b{step}"), step)
            self.assertFalse(defined(fused, f"%d_b{step}"), step)
        self.assertTrue(defined(fused, f"%d_a5"))
        # The consumer's reduction consumes the producer's last value, and
        # the row is loaded once.
        self.assertTrue(used(fused, "kernel.workgroup.reduce<addf> %d_a5"))
        self.assertEqual(fused.count("view.load"), 1)
        self.assertNotIn("%v_b", fused)

    def test_collectives_are_never_reused(self):
        # Both reductions and both stores stay.
        fused = self.fused["short"]
        self.assertEqual(fused.count("kernel.workgroup.reduce<addf>"), 2)
        self.assertEqual(fused.count("view.store"), 2)

    def test_table_saturation_stops_reusing_without_hanging(self):
        fused = self.fused["long"]
        # The producer's lane id and zero offset take two slots; the next 125
        # hold 62 constant-and-add pairs and one more constant. The
        # consumer's matching ops reuse those, and its next add finds no
        # entry for the producer's.
        for step in range(1, REUSED_STEPS + 1):
            self.assertFalse(defined(fused, f"%d_b{step}"), step)
        for step in range(REUSED_STEPS + 1, STEPS + 1):
            self.assertTrue(defined(fused, f"%d_b{step}"), step)
        self.assertFalse(defined(fused, f"%c_b{REUSED_STEPS + 1}"))
        self.assertTrue(defined(fused, f"%c_b{REUSED_STEPS + 2}"))
        self.assertTrue(used(fused, "kernel.workgroup.reduce<addf> %d_b160"))

    def test_duplicates_inside_one_body_are_left_alone(self):
        fused = self.fused["twins"]
        # The producer's two identical adds both remain.
        self.assertTrue(defined(fused, "%p_a"))
        self.assertTrue(defined(fused, "%q_a"))
        # The consumer's first add matches one of them; its second, which
        # adds the load again instead, is its own.
        self.assertFalse(defined(fused, "%p_b"))
        self.assertTrue(defined(fused, "%sum_b"))
        self.assertTrue(used(fused, "scalar.addf %p_a", "%v_a"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=pathlib.Path)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__, *remaining])
