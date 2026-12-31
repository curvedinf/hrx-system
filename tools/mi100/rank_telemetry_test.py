# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import rank_telemetry


class RankTelemetryTest(unittest.TestCase):
    def test_maps_rank_monitor_and_phase_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            devices = root / "devices.json"
            devices.write_text(
                json.dumps(
                    {
                        "devices": {
                            "gpu0": {"uri": "amdgpu://GPU-aaaa"},
                            "gpu1": {"uri": "amdgpu://GPU-bbbb"},
                        }
                    }
                )
            )
            models = []
            for rank, name in enumerate(("gpu0", "gpu1")):
                model = root / f"model{rank}.json"
                model.write_text(
                    json.dumps(
                        {
                            "device": name,
                            "definition": {"options": {"loom_rank": rank}},
                        }
                    )
                )
                models.append(model)
            ranks = rank_telemetry.rank_devices(devices, models)
            self.assertEqual(
                ranks,
                [
                    {
                        "rank": 0,
                        "ordinal": 0,
                        "device": "gpu0",
                        "monitor": "aaaa",
                    },
                    {
                        "rank": 1,
                        "ordinal": 1,
                        "device": "gpu1",
                        "monitor": "bbbb",
                    },
                ],
            )
            samples = root / "samples.jsonl"
            rows = [
                {
                    "seconds": 0.1,
                    "gpus": {
                        "aaaa": {
                            "core_hz": 900_000_000,
                            "power_uw": 40_000_000,
                            "cap_uw": 100_000_000,
                            "temperature_mc": 50000,
                        }
                    },
                },
                {
                    "seconds": 0.6,
                    "gpus": {
                        "aaaa": {
                            "core_hz": 800_000_000,
                            "power_uw": 60_000_000,
                            "cap_uw": 100_000_000,
                            "temperature_mc": 52000,
                        }
                    },
                },
            ]
            # Keep the fixture compact while covering rank fields used below.
            for row in rows:
                row["gpus"]["bbbb"] = dict(row["gpus"]["aaaa"])
            samples.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            result = rank_telemetry.summarize(
                samples, [("phase", 0.0, 1.0)], ["aaaa", "bbbb"]
            )
            self.assertEqual(result["phase"]["aaaa"]["samples"], 2)
            self.assertAlmostEqual(result["phase"]["aaaa"]["core_mhz_mean"], 850)
            self.assertAlmostEqual(result["phase"]["aaaa"]["power_w_mean"], 50)
            ranks = [
                {"rank": 0, "device": "gpu0", "monitor": "aaaa"},
                {"rank": 1, "device": "gpu1", "monitor": "bbbb"},
            ]
            balanced = rank_telemetry.balance(
                result,
                ranks,
                {"aaaa": {"pci": "0000:01:00.0", "path": "pci/01"}},
            )
            self.assertEqual(balanced["phase"]["slowest_rank"], 0)
            self.assertEqual(balanced["phase"]["ranks"][0]["pci"], "0000:01:00.0")
            self.assertAlmostEqual(balanced["phase"]["core_mhz_ratio"], 1.0)
            self.assertTrue(balanced["phase"]["balanced"])

    def test_plan_owner_uses_clock_then_power_topology_and_ordinal(self):
        # Config order gives gpu1 ordinal 0 and gpu0 ordinal 1, while model
        # rank order is the reverse. The planner must return the group ordinal,
        # not the model rank, and ignore the idle warm-up phase.
        ranks = [
            {
                "rank": 0,
                "ordinal": 1,
                "device": "gpu0",
                "monitor": "aaaa",
            },
            {
                "rank": 1,
                "ordinal": 0,
                "device": "gpu1",
                "monitor": "bbbb",
            },
        ]
        rows = {
            "idle": [(300.0, 30.0, "pci0000:80/a/b"), (300.0, 35.0, "pci0000:00/c/d")],
            "compute-a": [(900.0, 80.0, "pci0000:80/a/b"), (950.0, 84.0, "pci0000:00/c/d")],
            "compute-b": [(1000.0, 90.0, "pci0000:80/a/b"), (990.0, 88.0, "pci0000:00/c/d")],
        }
        balance = {}
        for tag, pair in rows.items():
            balance[tag] = {
                "ranks": [
                    {
                        **ranks[0],
                        "path": pair[0][2],
                        "core_mhz_mean": pair[0][0],
                        "power_w_mean": pair[0][1],
                        "cap_w": 100.0,
                        "temperature_c_mean": 50.0,
                    },
                    {
                        **ranks[1],
                        "path": pair[1][2],
                        "core_mhz_mean": pair[1][0],
                        "power_w_mean": pair[1][1],
                        "cap_w": 100.0,
                        "temperature_c_mean": 49.0,
                    },
                ]
            }
        analysis = {"ranks": ranks, "balance": balance}
        plan = rank_telemetry.plan_owner(analysis)
        # Active mean clocks are 950 and 970 MHz, so gpu1 wins; the returned
        # ordinal is gpu1's group ordinal (0), not its model rank (1).
        self.assertEqual(plan["rank"], 1)
        self.assertEqual(plan["owner_ordinal"], 0)
        self.assertEqual(plan["phases"], ["compute-a", "compute-b"])
        self.assertAlmostEqual(plan["core_mhz_mean"], 970.0)
        self.assertAlmostEqual(plan["power_fraction_mean"], 0.86)
        self.assertEqual(plan["root_complex"], "pci0000:00")

        # Equal clocks tie on power fraction (gpu0 0.85 against gpu1 0.86).
        balance["compute-b"]["ranks"][1]["core_mhz_mean"] = 950.0
        plan = rank_telemetry.plan_owner(analysis)
        self.assertEqual(plan["rank"], 0)
        self.assertEqual(plan["owner_ordinal"], 1)
        self.assertAlmostEqual(plan["power_fraction_mean"], 0.85)

        # Equal clocks and power tie on root-complex sharing; give both the
        # same active power, then make gpu0 share its root with other ranks by
        # inserting a third rank in the analysis.
        balance["compute-b"]["ranks"][1]["power_w_mean"] = 90.0
        balance["compute-a"]["ranks"][1]["power_w_mean"] = 80.0
        ranks3 = ranks + [
            {"rank": 2, "ordinal": 2, "device": "gpu2", "monitor": "cccc"}
        ]
        for tag in balance:
            balance[tag]["ranks"].append(
                {
                    "rank": 2,
                    "ordinal": 2,
                    "device": "gpu2",
                    "monitor": "cccc",
                    "path": "pci0000:80/x/y",
                    "core_mhz_mean": 100.0,
                    "power_w_mean": 30.0,
                    "cap_w": 100.0,
                    "temperature_c_mean": 49.0,
                }
            )
        # Both gpu0 (rank0) and gpu1 (rank1) now average 950 MHz and 85 W.
        # gpu0 shares its PCIe root with rank2 while gpu1's root is unique.
        balance["compute-a"]["ranks"][0]["core_mhz_mean"] = 950.0
        balance["compute-b"]["ranks"][0]["core_mhz_mean"] = 950.0
        balance["compute-a"]["ranks"][1]["core_mhz_mean"] = 950.0
        balance["compute-b"]["ranks"][1]["core_mhz_mean"] = 950.0
        analysis = {"ranks": ranks3, "balance": balance}
        plan = rank_telemetry.plan_owner(analysis)
        self.assertEqual(plan["rank"], 1)
        self.assertEqual(plan["root_peers"], 1)
        plan_roots = {c["rank"]: c["root_peers"] for c in plan["candidates"]}
        self.assertEqual(plan_roots[0], 2)


if __name__ == "__main__":
    unittest.main()
