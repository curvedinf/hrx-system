# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.q8_products import SHAPES, commands, metadata, projection

PROGRAM = """
%0 = resource<command_input> {index = 0, source_type = buffer}
%1 = resource<command_input> {index = 1, source_type = buffer}
%2 = resource<command_input> {index = 2, source_type = buffer}
%3 = resource<command_input> {index = 3, source_type = buffer}
%4 = cmd.constant.u64 0
%5 = cmd.constant.u64 -1
%6 = cmd.constant.u32 6
%7 = cmd.constant.u32 1
%8 = cmd.constant.index 3072
%9 = cmd.constant.index 24
%10 = cmd.constant.index 78336
cmd.dispatch.direct<%e, %f>[%6, %7, %7](%8, %9, %10, %0, %4, %5, %1, %4, %5, %2, %4, %10, %3, %4, %5)
}
amdgpu.target<gfx908> @target
kernel.def retain @product
"""


class ProductTest(unittest.TestCase):
    def test_template_calls_match_the_packed_payload(self):
        text = commands()
        self.assertEqual(len(SHAPES), len(set(SHAPES)))
        self.assertEqual(text.count("template.apply"), len(SHAPES))
        for k, n in SHAPES:
            self.assertEqual(k % 32, 0)
            body = text.split(f"@bench_k{k}_n{n}.actual", 1)[1].split("}", 1)[0]
            self.assertIn(f"%bytes = index.constant {k // 32 * 34 * n} :", body)
            self.assertNotIn("kernel.def", body)

    def test_projection(self):
        x, body = projection(PROGRAM, 3072, 24)
        self.assertEqual(x, 6)
        self.assertTrue(body.startswith("amdgpu.target"))
        self.assertNotIn("dispatch", body)

    def test_reject_shifted_buffers_dimensions_and_additional_launches(self):
        for src, dst in [
            ("%1, %4, %5", "%1, %7, %5"),
            ("%1, %4, %5", "%1, %4, %6"),
            ("%1, %4, %5", "%0, %4, %5"),
            ("78336", "78335"),
            ("3072", "3073"),
            ("%6, %7, %7", "%6, %7, %6"),
            ("cmd.dispatch.direct", "cmd.dispatch.indirect\ncmd.dispatch.direct"),
            ("kernel.def", "kernel.def @another\nkernel.def"),
        ]:
            with self.subTest(src=src, dst=dst), self.assertRaises(ValueError):
                projection(PROGRAM.replace(src, dst), 3072, 24)

    def test_module_abi(self):
        data = """
.kernarg_segment_size: 48
.private_segment_fixed_size: 0
.wavefront_size: 64
.reqd_workgroup_size:
  - 256
  - 1
  - 1
.vgpr_count: 41
.sgpr_count: 23
.group_segment_fixed_size: 128
amdhsa.target: amdgcn-amd-amdhsa--gfx908
"""
        for i, offset in enumerate([0, 4, 8, 16, 24, 32, 40]):
            data += f".offset: {offset}\n.size: {4 if i < 3 else 8}\n"
            data += ".value_kind: " + ("by_value" if i < 3 else "global_buffer") + "\n"
        data += ".name: project\n"
        self.assertEqual(metadata(data, "project")["vgpr_count"], 41)
        for src, dst in [
            ("gfx908", "gfx90a"),
            ("256", "128"),
            ("project", "other"),
            (".offset: 16", ".offset: 12"),
            ("global_buffer", "by_value"),
        ]:
            with self.subTest(src=src), self.assertRaises(ValueError):
                metadata(data.replace(src, dst), "project")


if __name__ == "__main__":
    unittest.main()
