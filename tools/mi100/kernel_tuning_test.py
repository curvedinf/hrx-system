# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import kernel_tuning
from tools.mi100.kernel_tuning import Schedule, TuningError


def _report(*, matrix=False, fusion_rows=None, workload=None):
    mix = {
        "matrix_count": 4 if matrix else 0,
        "mfma_count": 4 if matrix else 0,
        "dot_count": 0 if matrix else 2,
        "global_load_count": 8,
        "global_load_byte_count": 32,
    }
    return {
        "kind": "loom.compile_report",
        "target_family": "amdgpu",
        "target_key": "gfx908",
        "entries": {
            "rows": [
                {
                    "static_instruction_mix": mix,
                    "workload": workload
                    or {
                        "workgroup_size": {"flat": 128},
                        "workgroup_count": {"flat": 8},
                    },
                    "element_type": "f16",
                }
            ]
        },
        "fusion": {"rows": fusion_rows or []},
    }


class KernelTuningTest(unittest.TestCase):
    def test_extracts_features_and_prefers_fused_idiom(self):
        features = kernel_tuning.extract_features(
            _report(
                fusion_rows=[
                    {
                        "fused": True,
                        "first_idiom": "quantized-contraction",
                        "match": "quantized-chain",
                    }
                ]
            )
        )
        self.assertEqual(features["target_family"], "amdgpu")
        self.assertEqual(features["target_key"], "gfx908")
        self.assertEqual(features["idiom"], "quantized-contraction")
        self.assertEqual(features["match"], "quantized-chain")
        self.assertEqual(features["shape_class"], "row-small")
        self.assertEqual(features["element"], "f16")
        self.assertEqual(features["workgroup_threads"], 128)
        self.assertEqual(features["vector_width"], 4)
        self.assertTrue(features["collective"] is False)

    def test_matrix_candidate_space_is_bounded_and_deterministic(self):
        features = kernel_tuning.extract_features(_report(matrix=True))
        first = kernel_tuning.generate_candidates(features, max_candidates=32)
        second = kernel_tuning.generate_candidates(features, max_candidates=32)
        self.assertEqual(
            [schedule.key() for schedule in first],
            [schedule.key() for schedule in second],
        )
        self.assertEqual(len(first), 32)
        self.assertTrue(all(schedule.split_k in (1, 2, 4, 8) for schedule in first))
        self.assertTrue(all(schedule.tile_m > 0 for schedule in first))
        self.assertLessEqual(max(schedule.workgroup_threads for schedule in first), 128)

    def test_non_matrix_space_excludes_split_and_tiles(self):
        features = kernel_tuning.extract_features(_report())
        candidates = kernel_tuning.generate_candidates(features, max_candidates=16)
        self.assertTrue(candidates)
        self.assertTrue(all(schedule.split_k == 1 for schedule in candidates))
        self.assertTrue(all(schedule.tile_m == 0 for schedule in candidates))

    def test_table_validation_and_specificity(self):
        table = kernel_tuning.default_table()
        table["rows"].insert(
            0,
            {
                "target_family": "amdgpu",
                "target_key": "gfx908",
                "idiom": "matrix",
                "match": "gemm-chain",
                "shape_class": "row-large",
                "schedule": Schedule(workgroup_threads=256, split_k=4).to_json(),
                "sample_count": 7,
                "median_gain_ns": 12.5,
                "confidence": 0.7,
                "source": "measured",
            },
        )
        features = kernel_tuning.extract_features(_report(matrix=True))
        features["shape_class"] = "row-large"
        features["match"] = "gemm-chain"
        schedule, row = kernel_tuning.select_schedule(table, features)
        self.assertEqual(schedule.split_k, 4)
        self.assertEqual(row["source"], "measured")
        unseen = dict(features, idiom="unknown", match="unknown", shape_class="unknown")
        schedule, row = kernel_tuning.select_schedule(table, unseen)
        self.assertEqual(schedule, Schedule())
        self.assertEqual(row["source"], "default")

    def test_table_rejects_missing_fallback_and_bad_schedule(self):
        table = kernel_tuning.default_table()
        table["rows"] = []
        with self.assertRaises(TuningError):
            kernel_tuning.validate_table(table)
        table = kernel_tuning.default_table()
        table["rows"][0]["schedule"]["vector_width"] = 3
        with self.assertRaises(TuningError):
            kernel_tuning.validate_table(table)

    def test_calibration_ignores_under_sampled_and_ties_deterministically(self):
        features = {
            "target_family": "amdgpu",
            "target_key": "gfx908",
            "idiom": "row-elementwise",
            "match": "row-elementwise-chain",
            "shape_class": "row-small",
        }
        observations = [
            {
                "features": features,
                "schedule": Schedule(vector_width=8, unroll=2).to_json(),
                "sample_count": 3,
                "median_gain_ns": 20.0,
            },
            {
                "features": features,
                "schedule": Schedule(vector_width=4, unroll=1).to_json(),
                "sample_count": 1,
                "median_gain_ns": 100.0,
            },
            {
                "features": features,
                "schedule": Schedule(vector_width=8, unroll=2).to_json(),
                "sample_count": 2,
                "median_gain_ns": 10.0,
            },
        ]
        table = kernel_tuning.calibrate(observations, min_samples=3)
        schedule, row = kernel_tuning.select_schedule(table, features)
        self.assertEqual(schedule.vector_width, 8)
        self.assertEqual(row["sample_count"], 5)
        self.assertEqual(row["median_gain_ns"], 15.0)
        self.assertEqual(row["source"], "measured")

    def test_calibration_rejects_zero_min_samples(self):
        with self.assertRaises(TuningError):
            kernel_tuning.calibrate([], min_samples=0)

    def test_matrix_tile_enumeration_is_bounded_and_ranked(self):
        tiles = kernel_tuning.matrix_tiles(128, 128, 256, max_candidates=16)
        self.assertEqual(len(tiles), 16)
        self.assertEqual(tiles[0], kernel_tuning.MatrixTile(8, 32, 32, 1, 3))
        self.assertTrue(all(tile.m * tile.n <= 256 for tile in tiles))
        self.assertTrue(all(tile.split_k * tile.k <= 256 for tile in tiles))
        again = kernel_tuning.matrix_tiles(128, 128, 256, max_candidates=16)
        self.assertEqual([tile.key() for tile in tiles], [tile.key() for tile in again])
        with self.assertRaises(TuningError):
            kernel_tuning.matrix_tiles(0, 128, 256)
        with self.assertRaises(TuningError):
            kernel_tuning.matrix_tiles(128, 128, 256, max_candidates=0)

    def test_schedule_axes_cover_registers_prefetch_and_layout(self):
        features = kernel_tuning.extract_features(_report(matrix=True))
        candidates = kernel_tuning.generate_candidates(features, max_candidates=64)
        self.assertTrue(all(32 <= s.register_budget <= 256 for s in candidates))
        self.assertTrue(all(1 <= s.prefetch_distance <= 2 for s in candidates))
        self.assertTrue(
            all(s.memory_layout in ("row_major", "column_major") for s in candidates)
        )
        schedule = Schedule(
            prefetch_distance=2, register_budget=256, memory_layout="blocked"
        )
        self.assertEqual(schedule.key()[-3:], ("none", "global", "blocked"))
        self.assertEqual(Schedule.from_json(schedule.to_json()), schedule)
        with self.assertRaises(TuningError):
            Schedule.from_json({"prefetch_distance": 0})

    def test_cost_coefficient_calibration(self):
        observations = [
            {"instruction_count": 10, "memory_bytes": 0,
             "synchronization_count": 0, "measured_ns": 20},
            {"instruction_count": 20, "memory_bytes": 0,
             "synchronization_count": 0, "measured_ns": 40},
            {"instruction_count": 10, "memory_bytes": 100,
             "synchronization_count": 0, "measured_ns": 30},
            {"instruction_count": 10, "memory_bytes": 0,
             "synchronization_count": 1, "measured_ns": 25},
        ]
        coefficients = kernel_tuning.calibrate_cost_coefficients(observations)
        self.assertAlmostEqual(coefficients["fixed_ns"], 0.0)
        self.assertAlmostEqual(coefficients["instruction_ns"], 2.0)
        self.assertAlmostEqual(coefficients["memory_ns"], 0.1)
        self.assertAlmostEqual(coefficients["sync_ns"], 5.0)
        with self.assertRaises(TuningError):
            kernel_tuning.calibrate_cost_coefficients(observations[:3])
        with self.assertRaises(TuningError):
            kernel_tuning.calibrate_cost_coefficients(
                [{"instruction_count": 1, "measured_ns": 1}] * 4
            )


if __name__ == "__main__":
    unittest.main()
