# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.dispatch_delta import Event, align, compare


class DeltaTest(unittest.TestCase):
    def setUp(self):
        self.a = Event("first", (2, 1, 2), (64, 1, 1), 10, 17, 70, 1)
        self.b = Event("second", (3, 1, 1), (64, 1, 1), 21, 34, 130, 2)
        self.f = Event("__launch_fusion_4", (7, 1, 1), (64, 1, 1), 10, 29, 190, 1)

    def test_attribution_and_aggregate_gap(self):
        report = compare({1: [[self.a, self.b]]}, {1: [[self.f]]})
        self.assertEqual(report["pairs"][0]["delta_ns_per_rank_step"], -10)
        self.assertEqual(report["baseline"]["gap_minus_overlap_ns"], 40)
        self.assertEqual(report["candidate"]["span_ns"], 190)

    def test_vertical(self):
        fused = self.f._replace(grid=self.a.grid)
        rows = list(align([self.a, self.b._replace(grid=self.a.grid)], [fused]))
        self.assertEqual(rows[0][0][0], "vertical")

    def test_misalignment_fails_closed(self):
        for seq in ([self.a], [self.b, self.a], [self.f._replace(grid=(6, 1, 1))]):
            with self.assertRaises(ValueError):
                list(align([self.a, self.b], seq))
        with self.assertRaises(ValueError):
            compare({1: [[self.a]]}, {2: [[self.a]]})


if __name__ == "__main__":
    unittest.main()
