# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import collections
import json
import unittest

from tools.mi100.dispatch_delta import (
    COMMAND_BUFFER_FLAG,
    INDIRECT_PARAMETERS_FLAG,
    Event,
    align,
    attribute_geometry,
    compare,
    decisions,
    parse_buffers,
    prediction_accuracy,
    static_geometry_index,
    summarize,
    timing,
)


class DeltaTest(unittest.TestCase):
    def setUp(self):
        self.a = Event("first", (2, 1, 2), (64, 1, 1), 10, 17, 70, 1)
        self.b = Event("second", (3, 1, 1), (64, 1, 1), 21, 34, 130, 2)
        self.f = Event("__launch_fusion_4", (7, 1, 1), (64, 1, 1), 10, 29, 190, 1)

    def test_single_capture_preserves_local_clocks_and_asymmetry(self):
        def record(session, buffer, step, start, name, ticks=10):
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
                    end_tick=start + ticks,
                    duration_ns=40 * ticks,
                    command_index=0,
                )
            )

        rows = [
            record(1, 1, 9, 20, "left"),
            record(2, 4, 12, 5000, "left", 12),
            record(2, 4, 13, 5050, "right"),
        ]
        paired, single = summarize(rows, 2)["graphs"]
        self.assertTrue(paired["balanced_ranks"])
        self.assertEqual(paired["mean_span_ns"], 440)
        self.assertEqual(paired["rank_mean_span_range_ns"], 80)
        self.assertEqual([r["mean_span_ns"] for r in paired["ranks"]], [400, 480])
        self.assertEqual(paired["kernels"][0]["rank_mean_total_range_ns"], 80)
        self.assertEqual(paired["kernels"][0]["calls_per_submission"], 1)
        (shape,) = paired["shapes"]
        self.assertEqual(shape["mean_exclusive_ns"], 440)
        self.assertEqual(shape["median_call_ns"], 440)
        self.assertEqual(shape["p95_call_ns"], 480)
        self.assertEqual(shape["rank_mean_total_range_ns"], 80)
        self.assertIsNone(single["shapes"][0]["rank_mean_total_range_ns"])
        self.assertFalse(single["balanced_ranks"])
        self.assertIsNone(single["rank_mean_span_range_ns"])
        self.assertIsNone(single["kernels"][0]["rank_mean_total_range_ns"])
        # Different replay counts cannot qualify for a rank-to-rank spread.
        replay = summarize(rows + [record(1, 1, 15, 50, "left", 14)], 2)
        paired = replay["graphs"][0]
        self.assertEqual(paired["ranks"][0]["mean_span_ns"], 480)
        self.assertIsNone(paired["rank_mean_span_range_ns"])
        with self.assertRaisesRegex(ValueError, "ranks"):
            summarize(rows, 4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(rows + [rows[0]], 2)

    def test_same_name_different_launch_shapes_and_partial_overlap(self):
        def record(index, grid, begin, end):
            return json.dumps(
                dict(
                    type="dispatch_event",
                    session_id=1,
                    command_buffer_id=1,
                    submission_id=2,
                    valid=True,
                    duration_scale_available=True,
                    key="projection",
                    workgroup_count=[grid, 1, 1],
                    workgroup_size=[64, 1, 1],
                    start_tick=begin,
                    end_tick=end,
                    duration_ns=40 * (end - begin),
                    command_index=index,
                )
            )

        rows = [record(0, 1, 6, 10), record(1, 2, 2, 7), record(2, 1, 0, 3)]
        (graph,) = summarize(rows, 1)["graphs"]
        self.assertEqual(len(graph["kernels"]), 1)
        first, second = graph["shapes"]
        self.assertEqual(first["calls_per_submission"], 2)
        self.assertEqual(first["mean_total_ns"], 280)
        self.assertEqual(first["mean_exclusive_ns"], 200)
        self.assertEqual(second["mean_exclusive_ns"], 120)
        self.assertEqual(graph["mean_covered_ns"], 400)
        self.assertEqual(graph["mean_concurrent_ns"], 80)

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

    def test_intervals_with_idle_time_and_three_way_overlap(self):
        def interval(begin, end):
            return self.a._replace(start=begin, end=end, ns=40 * (end - begin))

        slots = collections.Counter()
        stats = timing(
            [
                interval(8, 13),
                interval(10, 11),
                interval(0, 4),
                interval(9, 12),
                interval(13, 14),
            ],
            exclusive_ns=slots,
        )
        # The gap [4, 8) cancels out the extra busy ticks, even though
        # three distinct ticks have concurrent dispatches.
        self.assertEqual(stats["gap_minus_overlap_ns"], 0)
        self.assertEqual(stats["idle_ns"], 160)
        self.assertEqual(stats["extra_busy_ns"], 160)
        self.assertEqual(stats["concurrent_ns"], 120)
        self.assertEqual(stats["covered_ns"], 400)
        self.assertEqual(sum(slots.values()), 280)
        self.assertEqual(stats["span_ns"], 560)
        self.assertEqual(stats["busy_ns"], 560)
        with self.assertRaisesRegex(ValueError, "clock"):
            timing([self.a._replace(start=float("nan"))])
        with self.assertRaisesRegex(ValueError, "missing submissions"):
            compare({1: []}, {1: []})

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

    def test_prediction_accuracy_groups_decisions(self):
        row = {
            "kind": "vertical",
            "provider": "portable",
            "match": "row-elementwise-chain",
            "shape_class": "row-small",
            "exchange": 1,
            "expected_savings_ns": 150,
        }
        result = prediction_accuracy(
            [
                (row, 100, 50),
                (row, 120, 60),
                (dict(row, match="other-chain", expected_savings_ns=20), 100, 90),
            ]
        )
        self.assertEqual(result["occurrence_count"], 3)
        self.assertAlmostEqual(result["mean_error_ns"], 200.0 / 3.0)
        vertical = next(
            item for item in result["rows"] if item["predicted_savings_ns"] == 150
        )
        self.assertEqual(vertical["occurrences"], 2)
        self.assertEqual(vertical["observed_savings_ns"], 55.0)
        self.assertEqual(vertical["error_ns"], 95.0)
        self.assertEqual(prediction_accuracy([])["occurrence_count"], 0)

    def test_compare_with_decisions_reports_prediction_error(self):
        fused = self.f._replace(grid=self.a.grid)
        before = [self.a, self.b._replace(grid=self.a.grid)]
        report = self.report(0, 1, "vertical", 1)
        report["fusion"]["rows"][0].update(
            provider="portable", match="row-elementwise-chain", shape_class="row-small"
        )
        result = compare({1: [before]}, {1: [[fused]]}, decisions(report))
        self.assertIn("prediction", result)
        self.assertEqual(result["prediction"]["occurrence_count"], 1)
        self.assertEqual(result["prediction"]["rows"][0]["kind"], "vertical")
        self.assertEqual(result["prediction"]["rows"][0]["error_ns"], -10.0)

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


class GeometryAttributionTest(unittest.TestCase):
    def _report(self):
        workload = {
            "workgroup_size": {"x": 64, "y": 1, "z": 1},
            "workgroup_count": {"x": 2, "y": 1, "z": 1},
        }
        return {
            "workload": workload,
            "entries": {
                "rows": [
                    {
                        "function": "kernel",
                        "source_function": "source",
                        "target_export": "export",
                        "target_export_symbol": "sym",
                        "workload": workload,
                    },
                    {
                        "function": "other",
                        "source_function": "shared_alias",
                        "workload": workload,
                    },
                    {
                        "function": "shadow",
                        "source_function": "shared_alias",
                        "workload": {
                            "workgroup_size": {"x": 32, "y": 1, "z": 1},
                            "workgroup_count": {"x": 2, "y": 1, "z": 1},
                        },
                    },
                ]
            },
            "command_programs": [
                {
                    "root": "dispatch",
                    "commands": [
                        {
                            "kind": "dispatch_direct",
                            "entry": "command_entry",
                            "workgroups": [4, 1, 1],
                        },
                        {
                            "kind": "dispatch_indirect",
                            "entry": "dynamic_entry",
                            "count_buffer": {
                                "role": "fixed",
                                "root_index": 0,
                                "byte_offset": 0,
                                "byte_length": 12,
                            },
                        },
                        {
                            "kind": "dispatch_direct",
                            "entry": "command_entry",
                            "workgroups": [4, 1, 1],
                        },
                    ],
                }
            ],
        }

    def test_indexes_aliases_deduplicates_and_attributes_events(self):
        index = static_geometry_index(self._report())
        self.assertEqual(len(index["entries"]["kernel"]), 1)
        self.assertEqual(len(index["command_entries"]["command_entry"]), 1)
        self.assertTrue(index["command_entries"]["dynamic_entry"][0]["indirect"])

        def event(name, grid, size, flags=0, index=0):
            return Event(name, grid, size, 0, 10, 100, index, flags, 7, 2)

        events = [
            event("kernel", (2, 1, 1), (64, 1, 1)),
            event("source", (4, 1, 1), (64, 1, 1)),
            event("export", (2, 1, 1), (64, 1, 1)),
            event("sym", (2, 1, 1), (32, 1, 1)),
            event(
                "kernel",
                (9, 1, 1),
                (32, 1, 1),
                flags=INDIRECT_PARAMETERS_FLAG,
            ),
            event("__launch_fusion_12", (6, 1, 1), (64, 1, 1)),
            event("missing", (1, 1, 1), (64, 1, 1)),
            event("command_entry", (4, 1, 1), (128, 1, 1)),
            event("command_entry", (8, 1, 1), (128, 1, 1)),
            event("dynamic_entry", (3, 1, 1), (128, 1, 1)),
            event("shared_alias", (2, 1, 1), (64, 1, 1)),
        ]
        attribution = attribute_geometry(events, index)
        self.assertEqual(attribution["event_count"], len(events))
        self.assertEqual(
            attribution["by_status"],
            {
                "ambiguous-entry": 1,
                "command-direct-exact": 1,
                "command-indirect-entry": 1,
                "exact": 2,
                "geometry-mismatch": 3,
                "indirect-dynamic": 1,
                "synthetic-fusion-entry": 1,
                "unknown-entry": 1,
            },
        )
        self.assertEqual(len(attribution["mismatches"]), 3)
        grid_mismatch = attribution["mismatches"][0]
        self.assertEqual(grid_mismatch["name"], "source")
        self.assertEqual(
            grid_mismatch["mismatches"],
            {"grid": {"static": [2, 1, 1], "observed": [4, 1, 1]}},
        )
        self.assertEqual(grid_mismatch["static"]["entry"], "kernel")
        # Mismatches keep event order: the grid, size and command mismatches.
        size_mismatch = attribution["mismatches"][1]
        self.assertEqual(size_mismatch["name"], "sym")
        self.assertEqual(size_mismatch["static"]["entry"], "kernel")
        self.assertEqual(size_mismatch["mismatches"]["size"]["static"], [64, 1, 1])
        command_mismatch = attribution["mismatches"][2]
        self.assertEqual(command_mismatch["name"], "command_entry")
        self.assertEqual(command_mismatch["static"]["entry"], "command_entry")
        self.assertEqual(
            command_mismatch["mismatches"],
            {"grid": {"static": [4, 1, 1], "observed": [8, 1, 1]}},
        )
        rows = {(row["name"], row["status"]): row for row in attribution["rows"]}
        kernel_row = rows[("kernel", "exact")]
        self.assertEqual(kernel_row["calls"], 1)
        self.assertEqual(kernel_row["static_entries"], ["kernel"])
        self.assertEqual(
            kernel_row["observed_grids"], [{"grid": [2, 1, 1], "calls": 1}]
        )
        self.assertNotIn(
            ("kernel", "geometry-mismatch"),
            rows,
        )
        ambiguous = next(
            row for row in attribution["rows"] if row["status"] == "ambiguous-entry"
        )
        self.assertEqual(ambiguous["name"], "shared_alias")
        self.assertEqual(
            ambiguous["observed_sizes"], [{"size": [64, 1, 1], "calls": 1}]
        )

    def test_parse_buffers_preserves_dispatch_identity_flags(self):
        rows = [
            json.dumps(
                {
                    "type": "dispatch_event",
                    "session_id": 1,
                    "command_buffer_id": 2,
                    "submission_id": 3,
                    "valid": True,
                    "duration_scale_available": True,
                    "key": "kernel",
                    "workgroup_count": [2, 1, 1],
                    "workgroup_size": [64, 1, 1],
                    "start_tick": 10,
                    "end_tick": 20,
                    "duration_ns": 100,
                    "command_index": 4,
                    "flags": INDIRECT_PARAMETERS_FLAG | COMMAND_BUFFER_FLAG,
                    "executable_id": 9,
                    "function_ordinal": 6,
                }
            )
        ]
        buffers = parse_buffers(rows)
        event = buffers[(1, 2)][3][0]
        self.assertEqual(event.flags, 3)
        self.assertEqual(event.executable_id, 9)
        self.assertEqual(event.function_ordinal, 6)
        self.assertEqual(event.index, 4)

    def test_summarize_with_compile_report_attributes_geometry(self):
        def record(index, grid, size, name, flags=0):
            return json.dumps(
                {
                    "type": "dispatch_event",
                    "session_id": 1,
                    "command_buffer_id": 1,
                    "submission_id": 1,
                    "valid": True,
                    "duration_scale_available": True,
                    "key": name,
                    "workgroup_count": list(grid),
                    "workgroup_size": list(size),
                    "start_tick": index * 10,
                    "end_tick": index * 10 + 5,
                    "duration_ns": 50,
                    "command_index": index,
                    "flags": flags,
                }
            )

        rows = [
            record(0, (2, 1, 1), (64, 1, 1), "kernel"),
            record(1, (4, 1, 1), (64, 1, 1), "source"),
            record(2, (4, 1, 1), (64, 1, 1), "command_entry"),
            record(
                3,
                (7, 1, 1),
                (64, 1, 1),
                "kernel",
                flags=INDIRECT_PARAMETERS_FLAG,
            ),
        ]
        result = summarize(rows, 1, compile_report=self._report())
        geometry = result["graphs"][0]["geometry_attribution"]
        self.assertEqual(geometry["event_count"], 4)
        self.assertEqual(
            geometry["by_status"],
            {
                "command-direct-exact": 1,
                "exact": 1,
                "geometry-mismatch": 1,
                "indirect-dynamic": 1,
            },
        )
        self.assertEqual(
            summarize(rows, 1)["graphs"][0].get("geometry_attribution"), None
        )


if __name__ == "__main__":
    unittest.main()
