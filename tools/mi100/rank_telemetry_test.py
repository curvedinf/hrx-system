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
                    {"rank": 0, "device": "gpu0", "monitor": "aaaa"},
                    {"rank": 1, "device": "gpu1", "monitor": "bbbb"},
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


if __name__ == "__main__":
    unittest.main()
