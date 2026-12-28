# MI100 compiler checks

Run from the repository root. The CPU presubmit compiles the upstream-style
fixture, checks the two fallback reasons, and compiles each of the three fused
products for gfx908. It checks final registers, LDS, spills, and occupancy.

```bash
bazel test //tools/mi100:compiler_gate_tests --test_output=errors
bazel build //loom/src/loom/tools/{loom-check,loom-compile,loom-serve,loom-test}
tools=bazel-bin/loom/src/loom/tools
python3 loom/src/loom/transforms/kernel/test/upstream_fixture_gate_test.py \
  "$tools/loom-check/loom-check" "$tools/loom-compile/loom-compile" \
  loom/src/loom/transforms/kernel/test/upstream_fusion_fixture.loom-test \
  --report resources.json
```

The MI100 device tests compare output buffers bitwise. Use the site's GPU
lease for the following commands and for served measurements. Set
`GPU_URI` to a configured AMDGPU device URI.

```bash
for file in loom/src/loom/transforms/{kernel/test/fusion_execution,scf/test/read_ahead,vector/test/packed_dot,view/test/publication}.loom
do
  "$tools/loom-test/loom-test" "$file" --device="$GPU_URI" || exit 1
done
```

## Single-stream calibration

Set `DEVICES` to the four-rank device JSON and `PACKAGE` to the rank directory
prefix. The runner finds `${PACKAGE}-rank0/model.json` through rank 3 beside
that file. Use a Python interpreter with the package's `tokenizers` dependency
for measurement. The probe reads a fixed Git revision, which must be available
locally. Give each package its own output directory and profile.

```bash
common=(--server "$tools/loom-serve/loom-serve" --devices "$DEVICES"
        --package "$PACKAGE" --probe tools/mi100/c1_probe.py
        --profile "$PACKAGE-profile.json")
python3 tools/mi100/tune_fusion.py "${common[@]}" \
  --measure "$PACKAGE-calibration" --modes horizontal vertical both
python3 tools/mi100/tune_fusion.py "${common[@]}" --flag
```

Each mode is paired with fusion off on the same binary in A–B–B–A order.
`--blocks 2` appends B–A–A–B. To score existing crossovers, use
`--experiment DIR [DIR ...]` in place of `--measure`. The runner starts a
fresh server for each observation. Each request fans out to all four ranks.
The driver runs one warmup, three distinct cold prompts, one shared-prefix
prime, and three warmed turns. Rates count the single logical stream once.
This greedy C1 diagnostic has different sampling and concurrency from recipe
W1–W5 acceptance.

The tuner checks rank outputs, token and cache counts, registration,
GPU membership, and power caps. It compares medians of the five rates
within each arm. Every rate must match or exceed its control. The geometric
mean of the decode and prefill gains must reach 0.5% by default. The
`--flag` lookup prints one `--launch_fusion` argument for `loom-serve`.
A changed cache key selects `off`. Keep the profile with the inputs and
raw run directories. The key covers program, tokenizer, probe and binary
hashes, GPU IDs and caps. Weight shards use local filesystem identity,
size and change timestamps to avoid streaming the entire model before a run.

## Regression checks

Provide one or more historical `results.json` files from the same package.
Use the raw directories at their original paths and run from the same
working directory. The gate rebuilds the decision from those observations.

```bash
python3 -m tools.mi100.served_gate --package "$PACKAGE" \
  --profile "$PACKAGE-profile.json" --baseline "$HISTORY" > "$PACKAGE-report.json"
```

Exit 0 means matching outputs and no historical throughput regression.
Exit 1 means a performance criterion failed. Exit 2 means invalid evidence.
`--require-fusion` additionally requires an enabled mode to beat its paired
control. `--require-targets` requires at least 400 tok/s for each decode
measurement and 4,000 tok/s for each prefill measurement. The report
includes both outcomes even when neither flag is supplied.

For dispatch attribution, export baseline and candidate dispatch events
as JSONL with `iree-profile dispatch --dispatch_events --format=jsonl`.
Run `python3 -m tools.mi100.dispatch_delta before.jsonl after.jsonl --steps 33`.
Use `--compile-report` with the matching detailed command-program report
to resolve repeated launches and distinguish vertical from shared-input
fusion. Site ordinals must cover the entire traced command program.
Use `--max-distance 1` for recordings from the adjacent-only planner.

## Four-MI100 results on 2026-12-28

These are greedy C1 rates in tokens per second at a reported power cap
of 105 W per card. Each crossover had two fresh servers per mode, using
the same Phase 20 binary. Phases 21 and 22 changed tools and tests.
The measurement driver read the same fixed revision as `c1_probe.py`.
Replaying its requests and sessions through the checked-in driver matched
all eight payloads. The historical reference has one capture for Round 40
and two for Round 46. Each cell is the median of that arm's observations.

| Package | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| ep4r40 | Historical | 30.79 | 650.76 | 28.49 | 557.37 | 28.26 |
| ep4r40 | Off | 31.24 | 658.57 | 28.81 | 562.78 | 28.49 |
| ep4r40 | Vertical | 31.00 | 656.32 | 28.51 | 558.33 | 28.25 |
| ep4r46 | Historical | 64.24 | 1,401.56 | 61.13 | 1,273.45 | 60.84 |
| ep4r46 | Off | 64.07 | 1,405.29 | 61.20 | 1,288.69 | 60.79 |
| ep4r46 | Both | 63.89 | 1,396.06 | 61.29 | 1,258.74 | 61.27 |

The tuner selected `off` in both experiments. The frozen package improved
all five rates by 0.81% to 1.47% over its historical reference. Round 46
missed the historical reference by 0.27% on cold decode and 0.09% on
shared-prefix decode. Its regression gate failed. Both candidates failed
the additional fusion criterion. The server default remains `both`, so
pass the selected flag explicitly to use the measured configuration.

Every observed output digest matched its own package reference. The two
observations per mode give a limited estimate of variability. Neither package
reached the 400 decode and 4,000 prefill targets. The measured server had
SHA-256 `729aec356625d015e4779d7a9d4d52df15bd8a76b287d3ae0980cd323a397e18`.
