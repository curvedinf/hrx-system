# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from tools.mi100.served_experiment import (
    devices,
    experiment_order,
    input_hashes,
    orders,
    placement_flags,
    snapshot,
    stop,
)


class ExperimentTest(unittest.TestCase):
    def test_balanced_crossover(self):
        self.assertEqual(orders(2), "ABBABAAB")
        with self.assertRaises(ValueError):
            orders(0)

    def test_single_pass_runs_each_arm_once(self):
        self.assertEqual(experiment_order(1, single_pass=True), "AB")
        self.assertEqual(experiment_order(2, single_pass=False), "ABBABAAB")

    def test_phase_select_requires_a_placed_arena(self):
        self.assertEqual(
            placement_flags(131072, 0, 2, True),
            [
                "--collective_control_bytes=131072",
                "--collective_slots=2",
                "--collective_phase_select",
            ],
        )
        with self.assertRaises(ValueError):
            placement_flags(0, 0, 0, True)

    def test_owner_ordinal_requires_a_placed_arena(self):
        self.assertEqual(
            placement_flags(131072, 0, 2, False, 3),
            [
                "--collective_control_bytes=131072",
                "--collective_slots=2",
                "--collective_owner_ordinal=3",
            ],
        )
        with self.assertRaises(ValueError):
            placement_flags(0, 0, 0, False, 1)
        with self.assertRaises(ValueError):
            placement_flags(131072, 0, 0, False, -1)

    def test_devices_match_configuration_order_not_card_numbers(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = {"devices": {}}
            for i in (4, 1, 9, 3):
                key = f"abc{i}"
                config["devices"][str(i)] = {"uri": f"amdgpu://GPU-{key}"}
                device = root / f"card{i}" / "device"
                monitor = device / "hwmon" / f"hwmon{i + 10}"
                monitor.mkdir(parents=True)
                (device / "unique_id").write_text(key + "\n")
                for name in (
                    "power1_average",
                    "power1_cap",
                    "freq1_input",
                    "temp1_input",
                ):
                    (monitor / name).write_text(str(i))
            monitors = devices(config, root)
            self.assertEqual(list(monitors), ["abc4", "abc1", "abc9", "abc3"])
            self.assertEqual(snapshot(monitors)["abc9"]["cap_uw"], 9)
            config["devices"]["1"]["uri"] = "amdgpu://GPU-abc9"
            with self.assertRaises(ValueError):
                devices(config, root)

    def test_input_hashes_cover_declared_code_objects(self):
        with TemporaryDirectory() as temp:
            package = Path(temp)
            members = [
                "model.loombc",
                "norm.co",
                "beside.co",
                "prepare.loom",
                "control.loom",
                "tokenizer.json",
                "devices.json",
            ]
            for name in members:
                (package / name).write_bytes(name.encode())
            spec = {
                "sources": ["model.loombc"],
                "code_objects": ["norm.co"],
                "prepare": "prepare.loom",
                "control": "control.loom",
                "tokenizer": "tokenizer.json",
            }
            declared = package / "declared.json"
            declared.write_text(json.dumps({"definition": spec}))
            hashes = input_hashes(package / "devices.json", [declared], [], None)
            self.assertIn(str(package / "norm.co"), hashes)
            # Carried but not declared: no part of the package's identity.
            self.assertNotIn(str(package / "beside.co"), hashes)

            del spec["code_objects"]
            plain = package / "plain.json"
            plain.write_text(json.dumps({"definition": spec}))
            hashes = input_hashes(package / "devices.json", [plain], [], None)
            self.assertNotIn(str(package / "norm.co"), hashes)

    def test_does_not_signal_exited_process(self):
        p = mock.Mock()
        p.poll.return_value = 0
        stop(p)
        p.terminate.assert_not_called()
        p.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
