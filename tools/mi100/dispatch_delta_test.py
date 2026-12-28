# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import unittest

from tools.mi100.dispatch_delta import Event, align, compare, decisions, summarize


class DeltaTest(unittest.TestCase):
    def setUp(self):
        self.a = Event("first", (2, 1, 2), (64, 1, 1), 10, 17, 70, 1)
        self.b = Event("second", (3, 1, 1), (64, 1, 1), 21, 34, 130, 2)
        self.f = Event("__launch_fusion_4", (7, 1, 1), (64, 1, 1), 10, 29, 190, 1)

    def test_single_capture_preserves_local_clocks_and_asymmetry(self):
        def record(session, buffer, step, start, name):
            return json.dumps(
                dict(
                    type="dispatch_event",
                    session_id=session,
                    command_buffer_id=buffer,
                    submission_id=step,
                    valid=True,
                    duration_scale_available=True,
                    key=name,
                    workgroup_count=[8, 1, 1],
                    workgroup_size=[64, 1, 1],
                    start_tick=start,
                    end_tick=start + 10,
                    duration_ns=400,
                    command_index=0,
                )
            )

        rows = [
            record(1, 1, 9, 20, "left"),
            record(2, 4, 12, 5000, "left"),
            record(2, 4, 13, 5050, "right"),
        ]
        paired, single = summarize(rows, 2)["graphs"]
        self.assertTrue(paired["balanced_ranks"])
        self.assertEqual(paired["mean_span_ns"], 400)
        self.assertEqual(paired["kernels"][0]["calls_per_submission"], 1)
        self.assertFalse(single["balanced_ranks"])
        with self.assertRaisesRegex(ValueError, "ranks"):
            summarize(rows, 4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(rows + [rows[0]], 2)

    def test_same_graph_reports_per_kernel_regressions(self):
        before = {1: [[self.a, self.b]]}
        after = {1: [[self.a._replace(ns=80, end=18), self.b._replace(ns=110, end=32)]]}
        rows = compare(before, after, same_graph=True)["same_graph"]
        self.assertEqual([r["delta_ns_per_rank_step"] for r in rows], [-20, 10])
        with self.assertRaisesRegex(ValueError, "geometry"):
            compare(
                before,
                {1: [[self.a, self.b._replace(size=(32, 1, 1))]]},
                same_graph=True,
            )

    def test_existing_fusion_is_an_anchor_for_incremental_changes(self):
        other = self.f._replace(name="__launch_fusion_5")
        self.assertEqual(len(list(align([self.f, self.a, self.b], [self.f, other]))), 1)
        with self.assertRaisesRegex(ValueError, "alignments"):
            list(align([self.f, self.a, self.b], [other, other]))

    def test_attribution_and_aggregate_gap(self):
        report = compare({1: [[self.a, self.b]]}, {1: [[self.f]]})
        self.assertEqual(report["pairs"][0]["delta_ns_per_rank_step"], -10)
        self.assertEqual(report["baseline"]["gap_minus_overlap_ns"], 40)
        self.assertEqual(report["candidate"]["span_ns"], 190)

    def report(self, first, second, kind, exchange):
        row = {
            "first_site": first,
            "second_site": second,
            "kind": kind,
            "exchange": exchange,
            "fused": True,
        }
        for prefix in ("first", "second"):
            for axis, value in zip("xyz", self.a.grid):
                row[f"{prefix}_grid_{axis}"] = value
        return {"fusion": {"launches_saved": 1, "rows": [row]}}

    def test_equal_grids_require_a_report_for_attribution(self):
        fused = self.f._replace(grid=self.a.grid)
        before = [self.a, self.b._replace(grid=self.a.grid)]
        self.assertEqual(list(align(before, [fused]))[0][0][0], "same-grid")
        for kind, exchange in (("vertical", 1), ("horizontal", 4)):
            selected = decisions(self.report(0, 1, kind, exchange))
            (row,) = list(align(before, [fused], selected))
            self.assertEqual(row[0][0], kind)
            self.assertEqual(row[0][-1], exchange)
        with self.assertRaisesRegex(ValueError, "exchange differs"):
            list(align(before, [fused], decisions(self.report(0, 1, "horizontal", 0))))

    def test_fusion_at_right_endpoint_keeps_intervening_work_separate(self):
        a, b = self.a, self.b._replace(size=(128, 1, 1))
        extra = a._replace(name="independent", ns=900)
        other = extra._replace(name="other", grid=(1, 1, 1))
        f = self.f._replace(size=b.size)
        result = compare({1: [[a, extra, other, b]]}, {1: [[extra, other, f]]})
        (pair,) = result["pairs"]
        self.assertEqual(
            (pair["distance"], pair["base_ns"], pair["candidate_ns"]), (3, 200, 190)
        )
        self.assertEqual(
            (pair["size_a"], pair["size_b"], pair["size"]), (a.size, b.size, b.size)
        )
        with self.assertRaises(ValueError):
            list(align([a, extra, other, b], [extra, other, f], distance=2))
        with self.assertRaises(ValueError):
            list(align([a, extra, other, b], [other, extra, f]))

    def test_repeated_operations_fail_closed_without_selected_sites(self):
        fused = self.f._replace(grid=self.a.grid)
        before = [self.a, self.a, self.a]
        after = [self.a, fused]
        with self.assertRaisesRegex(ValueError, "2 possible"):
            list(align(before, after))
        selected = decisions(self.report(0, 2, "horizontal", 4))
        (row,) = list(align(before, after, selected))
        self.assertEqual(row[0][-2], 2)
        with self.assertRaisesRegex(ValueError, "absent"):
            list(align(before, after, {}))
        selected[2]["first_grid_x"] = 13
        with self.assertRaisesRegex(ValueError, "grid differs"):
            list(align(before, after, selected))

    def test_crossing_and_nested_products(self):
        fused = self.f._replace(grid=self.a.grid)
        before = [self.a._replace(ns=x) for x in (1, 2, 4, 8)]
        after = [fused, fused]
        with self.assertRaisesRegex(ValueError, "3 possible"):
            list(align(before, after))
        for first, last, totals in ((0, 1, [5, 10]), (1, 0, [6, 9])):
            report = self.report(first, 2, "horizontal", 4)
            report["fusion"]["launches_saved"] = 2
            report["fusion"]["rows"] += self.report(last, 3, "vertical", 1)["fusion"][
                "rows"
            ]
            rows = list(align(before, after, decisions(report)))
            self.assertEqual([row[1] for row in rows], totals)
            report["fusion"]["rows"][1]["first_site"] = 2
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                decisions(report)

    def test_crossing_without_report_requires_unique_geometry(self):
        a, b = self.a, self.b
        actual = [self.f._replace(grid=x.grid) for x in (a, b)]
        result = list(align([a, b, a, b], actual))
        self.assertEqual([row[1] for row in result], [140, 260])

    def test_incomplete_or_ambiguous_decisions(self):
        report = self.report(0, 1, "vertical", 1)
        report["fusion"]["launches_saved"] = 2
        with self.assertRaisesRegex(ValueError, "incomplete"):
            decisions(report)
        report["fusion"]["rows"] *= 2
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            decisions(report)

    def test_invalid_interval_cannot_hide_in_the_sum(self):
        for event in (self.a._replace(ns=float("nan")), self.a._replace(end=1)):
            with self.assertRaisesRegex(ValueError, "invalid dispatch duration"):
                compare({1: [[event, self.b]]}, {1: [[self.f]]})

    def test_misalignment_fails_closed(self):
        for seq in ([self.a], [self.b, self.a], [self.f._replace(grid=(6, 1, 1))]):
            with self.assertRaises(ValueError):
                list(align([self.a, self.b], seq))
        with self.assertRaises(ValueError):
            compare({1: [[self.a]]}, {2: [[self.a]]})


if __name__ == "__main__":
    unittest.main()
