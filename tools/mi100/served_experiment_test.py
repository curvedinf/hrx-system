# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from tools.mi100.served_experiment import devices, orders, snapshot, stop


class ExperimentTest(unittest.TestCase):
    def test_balanced_crossover(self):
        self.assertEqual(orders(2), "ABBABAAB")
        with self.assertRaises(ValueError):
            orders(0)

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

    def test_does_not_signal_exited_process(self):
        p = mock.Mock()
        p.poll.return_value = 0
        stop(p)
        p.terminate.assert_not_called()
        p.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
