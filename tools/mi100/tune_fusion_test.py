# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse
import contextlib
import hashlib
import io
import json
import math
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from tools.mi100 import c1_probe, fusion_gate, served_gate, verified_decode, w1_w5_gate
from tools.mi100 import tune_fusion as tune

DIGEST = hashlib.sha256(b"x").hexdigest()
NAMES = [f"rank{i}" for i in range(4)]


def results(rate=100):
    def row(tag, cached=0):
        ms = 1000 / rate
        return {
            "tag": tag,
            "prompt_tokens": 10,
            "output_tokens": 11,
            "median_prompt_ms": 10 * ms,
            "median_decode_tok_s_per_stream": rate,
            "content_sha256": DIGEST,
            "cache_n": [cached] * 4,
            "ranks": [
                {
                    "model": model,
                    "content": "x",
                    "finish_reason": "length",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 11},
                    "timings": {
                        "prompt_ms": 10 * ms,
                        "predicted_ms": 10 * ms,
                        "cache_n": cached,
                        "prompt_n": 10 - cached,
                        "predicted_n": 11,
                    },
                }
                for model in NAMES
            ],
        }

    return {
        "sampling": {"temperature": 0, "top_p": 1, "top_k": 1},
        "models": NAMES,
        "shared_content_tokens_tokenizer": 5,
        "corpus_sha256": DIGEST,
        "shared_content_sha256": DIGEST,
        "concurrency_logical_streams": 1,
        "concurrency_http_requests": 4,
        "output_budget": 11,
        "warmup_short": row("warmup"),
        "w5_cold": [row("cold")],
        "w1_warmed": [row("warm", 5)],
        "w1_warm_prefix": row("prime"),
    }


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


class TuningTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key = {
            "version": tune.VERSION,
            "package": "p",
            "names": NAMES,
            "models": ["input" + s for s in NAMES],
            "server": "/synthetic/serve",
            "devices": "/gpu.json",
            "sha256": {"/synthetic/serve": DIGEST},
            "weights": {},
            "caps": {s: 105000000 for s in NAMES},
        }

    def crossover(self, mode, gain):
        d = self.root / mode
        d.mkdir()
        write(
            d / "manifest.json",
            {
                "kind": "c1",
                "sha256": self.key["sha256"],
                "package": "p",
                "order": "ABBA",
            },
        )
        gpus = {
            s: {
                "cap_uw": 105000000,
                "power_uw": 100000000,
                "core_hz": 1000000000,
                "temperature_mc": 48000,
            }
            for s in NAMES
        }
        for i, arm in enumerate("ABBA"):
            run = d / f"{i:03d}-{arm}"
            run.mkdir()
            selected = mode if arm == "B" else "off"
            write(run / "samples.jsonl", {"seconds": 0.1, "gpus": gpus})
            write(
                run / "run.json",
                {
                    "mode": selected,
                    "command": [
                        "/synthetic/serve",
                        "--devices=/gpu.json",
                        "--listen=127.0.0.1:1234",
                        "--launch_fusion=" + selected,
                        *("--model=" + p for p in self.key["models"]),
                    ],
                    "server_sha256": DIGEST,
                    "answer_sha256": DIGEST,
                    "boot_s": 10,
                    "first_request_s": 15,
                    "gpu_start": gpus,
                    "gpu_end": gpus,
                    "compilation": [{"errors": 0, "entries": 10, "kernels": 3}] * 4,
                },
            )
            write(run / "results.json", results(100 + (gain if arm == "B" else 0)))
        return d

    def test_four_rank_request_driver(self):
        calls = []

        def rank(base, model, session, payload, timeout):
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["top_k"], 1)
            cached = 17408 if session.startswith("probe-w1-meas-") else 0
            n = payload["max_tokens"]
            calls.append((session, model))
            return {
                "content": "x",
                "finish_reason": "length",
                "model": model,
                "usage": {"prompt_tokens": 17530, "completion_tokens": n},
                "timings": {
                    "cache_n": cached,
                    "prompt_n": 17530 - cached,
                    "predicted_n": n,
                    "prompt_ms": 100,
                    "predicted_ms": 10 * (n - 1),
                },
            }

        args = argparse.Namespace(base_url="mock", timeout=1)
        with (
            mock.patch.object(c1_probe, "rank_request", side_effect=rank),
            mock.patch.object(
                c1_probe,
                "prompts",
                return_value=("shared", 17500, ["one", "two", "three"]),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            data = c1_probe.probe(args, NAMES, None)
        self.assertFalse(w1_w5_gate.validate_recorded_w1_w5(data)["accepted"])
        diagnostic = w1_w5_gate.validate_recorded_w1_w5(
            data, allow_greedy_diagnostic=True
        )
        self.assertTrue(diagnostic["accepted"], diagnostic["errors"])
        self.assertTrue(diagnostic["diagnostic_only"])
        self.assertEqual(data["w5_cold"][0]["median_ms_per_step"], 10)
        self.assertEqual(len(set(calls)), 32)
        self.assertEqual(len(tune.workload(data)["requests"]), 8)
        self.assertEqual(data["w1_warmed"][0]["median_decode_tok_s_per_stream"], 100)

    def test_duplicate_directory_cannot_count_as_more_samples(self):
        d = self.crossover("both", 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            tune.select([d, d], self.key, 0)

    def test_select_and_invalidate(self):
        a, b = self.crossover("vertical", 1), self.crossover("both", 2)
        profile = tune.select([b, a], self.key, 0.005)
        self.assertEqual(tune.cached_mode(profile, self.key), "both")
        self.assertEqual(tune.cached_mode(profile, dict(self.key, package="q")), "off")
        self.assertEqual(tune.cached_mode(profile, dict(self.key, caps={})), "off")
        self.assertEqual(tune.select([a, b], self.key, 0.03)["selected"], "off")
        profile["selected"] = "--other"
        with self.assertRaises(ValueError):
            tune.cached_mode(profile, self.key)

    def test_regressing_one_metric_or_tie_keeps_baseline(self):
        d = self.crossover("both", 9)
        for row in ("001-B", "002-B"):
            data = results(109)
            data["w1_warmed"] = results(99)["w1_warmed"]
            write(d / row / "results.json", data)
        p = tune.select([d], self.key, 0)
        self.assertEqual(p["selected"], "off")
        self.assertGreater(p["trials"][0]["score"], 1.0)
        self.assertEqual(
            tune.select([self.crossover("vertical", 0)], self.key, 0)["selected"], "off"
        )

    def test_reject_spoofed_summary_or_rank_disagreement(self):
        d = self.crossover("horizontal", 4)
        for change in ("median", "timings", "rank", "tokens", "sample", "corpus"):
            with self.subTest(change=change):
                data = results(104)
                row = data["w5_cold"][0]
                rank = row["ranks"][2]
                if change == "median":
                    row["median_prompt_ms"] = 0.5
                if change == "timings":
                    rank["timings"]["predicted_ms"] = math.nan
                if change == "rank":
                    rank["content"] = "y"
                if change == "tokens":
                    rank["usage"]["prompt_tokens"] = 99
                if change == "sample":
                    data["w1_warmed"] = []
                if change == "corpus":
                    data["corpus_sha256"] = "a" * 64
                write(d / "002-B" / "results.json", data)
                with self.assertRaises(ValueError):
                    tune.select([d], self.key, 0)

    def test_reject_cap_drift_or_broken_experiment(self):
        d = self.crossover("vertical", 5)
        p = d / "002-B" / "samples.jsonl"
        data = json.loads(p.read_text())
        data["gpus"][NAMES[-1]]["cap_uw"] = 300000000
        write(p, data)
        with self.assertRaisesRegex(ValueError, "cap changed"):
            tune.select([d], self.key, 0)
        manifest = d / "manifest.json"
        base = json.loads(manifest.read_text())
        for change in (
            {"order": "AB"},
            {"kind": "smoke"},
            {"sha256": {}},
            {"package": "other"},
        ):
            write(manifest, dict(base, **change))
            with self.assertRaisesRegex(ValueError, "complete crossover"):
                tune.select([d], self.key, 0)

    def test_served_gate_keeps_history_and_goals_independent(self):
        directory = self.crossover("vertical", 5)
        profile = json.loads(json.dumps(tune.select([directory], self.key, 0)))
        history = [results(98), results(102)]
        report = served_gate.evaluate(profile, "p", history, require_fusion=True)
        self.assertTrue(report["passed"])
        self.assertTrue(report["regression"]["passed"])
        self.assertFalse(report["goal_progress"]["passed"])
        self.assertEqual(report["historical"]["w5_decode_tok_s"], 100)
        self.assertEqual(report["selected_summary"]["runs"], 2)
        self.assertFalse(
            served_gate.evaluate(profile, "p", history, require_targets=True)["passed"]
        )
        self.assertFalse(served_gate.evaluate(profile, "p", [results(110)])["passed"])
        with self.assertRaisesRegex(ValueError, "wrong model package"):
            served_gate.evaluate(profile, "other", history)
        history[1]["corpus_sha256"] = "4" * 64
        with self.assertRaisesRegex(ValueError, "historical workload"):
            served_gate.evaluate(profile, "p", history)

    def test_served_gate_rechecks_raw_inputs_and_unfused_fallback(self):
        directory = self.crossover("horizontal", -2)
        profile = json.loads(json.dumps(tune.select([directory], self.key, 0)))
        self.assertTrue(served_gate.evaluate(profile, "p", [results(99)])["passed"])
        self.assertFalse(
            served_gate.evaluate(profile, "p", [results(99)], require_fusion=True)[
                "passed"
            ]
        )
        with self.assertRaisesRegex(ValueError, "selection disagrees"):
            served_gate.evaluate(
                dict(profile, selected="horizontal"), "p", [results(99)]
            )
        write(directory / "002-B" / "results.json", results(105))
        with self.assertRaisesRegex(ValueError, "selection disagrees"):
            served_gate.evaluate(profile, "p", [results(99)])

    def test_verified_outputs_are_never_counted_as_conventional_decode(self):
        data = results()
        with self.assertRaisesRegex(ValueError, "no verified"):
            verified_decode.report(data)
        ranks = data["w5_cold"][0]["ranks"]
        for rank in ranks:
            rank["timings"].update(
                verification_steps=4,
                timed_output_n=8,
                timed_draft_n_accepted=3,
                draft_n=8,
                draft_n_accepted=4,
            )
        with self.assertRaisesRegex(ValueError, "speculative"):
            fusion_gate.extract_metrics(data)
        (row,) = verified_decode.report(data)["requests"]
        self.assertEqual(row["delivered_tok_s"], 80)
        self.assertEqual(row["accepted_draft_tok_s"], 30)
        self.assertEqual(row["request_acceptance"], 0.5)
        ranks[1]["timings"]["timed_draft_n_accepted"] = 2
        with self.assertRaisesRegex(ValueError, "ranks disagree"):
            verified_decode.report(data)
        ranks[1]["timings"].pop("verification_steps")
        with self.assertRaisesRegex(ValueError, "missing verification clock"):
            verified_decode.report(data)

    def placement(self, name="both", gain=7, control=256, mode="both"):
        directory = self.crossover(name, gain)
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["arms"] = {
            a: {"server": self.key["server"], "mode": mode, "control_bytes": v}
            for a, v in (("A", 0), ("B", control))
        }
        write(directory / "manifest.json", manifest)
        for i, label in enumerate("ABBA"):
            path = directory / f"{i:03d}-{label}" / "run.json"
            run = json.loads(path.read_text())
            run["mode"] = mode
            run["command"][3] = "--launch_fusion=" + mode
            if label == "B":
                run["command"].insert(4, f"--collective_control_bytes={control}")
            write(path, run)
        return directory

    def test_placement_selection_checks_every_block(self):
        a = self.placement()
        b = self.placement("wider", 5, 8192)
        choose = served_gate.select_placement
        report = choose([b, a], self.key)
        self.assertEqual(report, choose([a, b], self.key))
        self.assertEqual(report["selected_flags"], ["--collective_control_bytes=256"])
        self.assertFalse(choose([b], self.key, 0.06)["passed"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            choose([a, a], self.key)
        c = self.placement("other", 12, 4096, mode="vertical")
        with self.assertRaisesRegex(ValueError, "mode changed"):
            choose([b, c], self.key)

        # A small second-block loss would disappear if all four rates
        # were pooled before comparing the slower arm to its own control.
        f = a / "manifest.json"
        manifest = json.loads(f.read_text())
        manifest["order"] += "BAAB"
        write(f, manifest)
        for i, arm in enumerate("BAAB", 4):
            leg = a / f"{i:03d}-{arm}"
            shutil.copytree(a / ("000-A" if arm == "A" else "001-B"), leg)
            if arm == "B":
                write(leg / "results.json", results(99))
        report = choose([a], self.key)
        self.assertGreater(report["trials"][0]["score"], 1.005)
        self.assertEqual(report["selected_flags"], [])
        self.assertEqual(
            choose([a, b], self.key)["selected_flags"],
            ["--collective_control_bytes=8192"],
        )

    def test_placement_gate_replays_relative_probe_paths(self):
        directory = self.placement()
        f = directory / "manifest.json"
        manifest = json.loads(f.read_text())
        path = Path("tools/mi100/c1_probe.py")
        manifest["sha256"][str(path)] = DIGEST
        self.key["sha256"][str(path.resolve())] = DIGEST
        write(f, manifest)
        self.assertTrue(served_gate.select_placement([directory], self.key)["passed"])
        manifest["sha256"][str(path.resolve())] = DIGEST
        write(f, manifest)
        with self.assertRaisesRegex(ValueError, "crossover"):
            served_gate.select_placement([directory], self.key)

    def test_placement_comparison_keeps_fusion_constant(self):
        directory = self.placement()
        manifest = json.loads((directory / "manifest.json").read_text())
        report = served_gate.compare_arms(directory, self.key)
        self.assertTrue(report["passed"])
        self.assertEqual(report["control"]["runs"], 2)
        self.assertGreater(report["regression"]["ratios"]["w5_prefill_tok_s"], 1)
        self.assertFalse(
            served_gate.compare_arms(directory, self.key, require_targets=True)[
                "passed"
            ]
        )
        manifest["arms"]["B"]["stripe_bytes"] = 65536
        write(directory / "manifest.json", manifest)
        with self.assertRaises(ValueError):
            served_gate.compare_arms(directory, self.key)

    def test_single_pass_comparison_keeps_the_strict_gate(self):
        directory = self.placement()
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["order"] = "AB"
        write(directory / "manifest.json", manifest)
        shutil.rmtree(directory / "002-B")
        shutil.rmtree(directory / "003-A")
        report = served_gate.compare_arms(directory, self.key)
        self.assertEqual(report["order"], "AB")
        self.assertTrue(report["passed"])
        write(directory / "001-B" / "results.json", results(99))
        self.assertFalse(served_gate.compare_arms(directory, self.key)["passed"])

    def test_split_weights(self):
        first = Path("weights-00001-of-00002.gguf")
        self.assertEqual(
            tune.weight_files(first), [first, Path("weights-00002-of-00002.gguf")]
        )
        self.assertEqual(tune.weight_files(Path("single.gguf")), [Path("single.gguf")])


if __name__ == "__main__":
    unittest.main()
