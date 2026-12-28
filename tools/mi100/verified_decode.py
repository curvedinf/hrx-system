# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Report accepted drafts and total delivered tokens on the same clock."""

import argparse
import json
import statistics
from pathlib import Path

if __package__:
    from .fusion_evidence import require, workload
else:
    from fusion_evidence import require, workload


def counters(times):
    steps = times.get("verification_steps")
    if steps is None:
        require(
            not any(
                key in times
                for key in (
                    "draft_n",
                    "draft_n_accepted",
                    "timed_draft_n_accepted",
                    "timed_output_n",
                )
            ),
            "missing verification clock",
        )
        return None
    timed = times["timed_output_n"]
    accepted = times["timed_draft_n_accepted"]
    require(
        all(type(x) is int for x in (steps, timed, accepted))
        and steps > 0
        and 0 <= accepted <= timed < times["predicted_n"]
        and timed > 0,
        "invalid verification clock",
    )
    proposed, total = times.get("draft_n"), times.get("draft_n_accepted")
    if proposed is not None or total is not None:
        require(
            type(proposed) is int
            and type(total) is int
            and accepted <= total <= proposed
            and proposed > 0,
            "invalid draft counts",
        )
    return steps, timed, accepted, proposed, total


def report(results):
    identity = workload(results, verified=True)
    rows = []
    for row in (
        results["warmup_short"],
        *results["w5_cold"],
        results["w1_warm_prefix"],
        *results["w1_warmed"],
    ):
        timings = [rank["timings"] for rank in row["ranks"]]
        counts = {counters(t) for t in timings}
        require(len(counts) == 1, "ranks disagree on verification")
        values = counts.pop()
        if values is None:
            continue
        steps, timed, accepted, proposed, total = values

        def rate(tokens):
            return statistics.median(tokens * 1000 / t["predicted_ms"] for t in timings)

        rows.append(
            {
                "tag": row["tag"],
                "verification_steps": steps,
                "timed_output_tokens": timed,
                "timed_accepted_drafts": accepted,
                "delivered_tok_s": rate(timed),
                "accepted_draft_tok_s": rate(accepted),
                "request_acceptance": total / proposed if proposed else None,
            }
        )
    require(rows, "no verified decode measurements")
    return {
        "label": "single-stream speculative decode",
        "corpus_sha256": identity["corpus_sha256"],
        "requests": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.results.read_text())), indent=2))
