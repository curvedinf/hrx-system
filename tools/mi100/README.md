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

## Device differential qualification

`tools/mi100/device_qualification.py` runs the gfx908 differential fixture
set through `loom-test`, records fixture and binary hashes, and fails on any
failed trial, expectation, skip, planning issue or xfail. Host-only
command-plan fixtures are excluded because their authored target records are
incompatible with a gfx908 specialization.

```bash
python3 -m tools.mi100.device_qualification \
  --loom-test bazel-bin/loom/src/loom/tools/loom-test/loom-test \
  --device=amdgpu --target=amdgpu:gfx908 \
  --output tools/mi100/results/2026-12-28-device-qualification.json
```

The [recorded run](results/2026-12-28-device-qualification.json) passed all
eight fixtures and 38 bitwise trials: launch-fusion execution and exchanges,
state execution, masked rows and prefixes, read-ahead, shared projection,
packed dot and view publication. The report is replayable with
`--loom-test` and retains each fixture and tool SHA-256.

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

### Fusion recheck on the current compiler

A fresh `tune_fusion.py --modes both` run on the unmodified `ep4r46`
package used the compiler at `3342d60ba3` and selected `off`. The
[raw observations](results/2026-12-28-fusion-recheck.csv) show the
candidate improving decode and shared-prefix decode while regressing
both prefill rates:

| Mode | W5 decode | W5 prefill | W1 warmed decode | Prefix prefill | Prefix decode |
|---|---:|---:|---:|---:|---:|
| Off | 64.40 / 64.15 | 1,426.68 / 1,422.27 | 61.66 / 60.60 | 1,310.48 / 1,300.95 | 61.67 / 60.81 |
| Both | 65.78 / 65.63 | 1,424.56 / 1,416.66 | 62.61 / 62.61 | 1,306.17 / 1,297.66 | 62.23 / 62.21 |

The candidate's median ratios were 1.0223 decode, 1.0242 warmed decode,
1.0160 prefix decode, 0.9973 prefill and 0.9971 prefix prefill. The
geometric-mean score was 1.0089, but the tuner correctly rejected the
mode because both prefill rates fell below control. This is current
evidence for the open repeatable-fusion-gain item; it does not establish a
fusion win on every metric.

### Prefill fusion profile

A gfx908 dispatch profile compared `--launch_fusion=off` with `both` on the
same `ep4r46` package and compiler. The 3,207-token prefill graph contained
2,658 dispatches per rank submission with fusion off and 2,518 with it on.
Mean busy time rose from 340.23 ms to 341.19 ms per rank step. Aligning the
traces with `dispatch_delta --steps 7` attributed +3.29 ms over 28 rank steps
to horizontal row-large pairs. The largest regressions were reduction
epilogues whose source grids had more than one non-unit dimension:

| Pair | Source grids | Mean base | Mean candidate | Delta |
|---|---|---:|---:|---:|
| `mma.macro_reduce` + `projection.stage_f32_f16` | `[100,8,1]` + `[1536,1,1]` | 22.40 µs | 29.56 µs | +7.16 µs |
| `mma.macro_reduce` + `projection.stage_f32_f16` | `[160,8,1]` + `[1536,1,1]` | 25.06 µs | 30.80 µs | +5.74 µs |
| `mma.macro_reduce` + `mma.macro_reduce` | `[40,8,1]` + `[40,8,1]` | 12.01 µs | 15.02 µs | +3.01 µs |

The same profile showed why a broad row-large rejection would be wrong: the
decode Q8 GEMV chain `gemv_q8_0_staged + gemv_q8_0_staged` uses one-dimensional
grids and improved by 266.72 µs per decode step, while `narrow_q8 + narrow_q8`
and `stage_f32_f16 + gather_q8_scales` also improved. The gfx908 policy now
rejects horizontal row-reduction epilogues when either source grid has more
than one non-unit dimension, and leaves one-dimensional reduction pairs and
other match classes eligible. The unit test is
`RejectsMultidimensionalRowReductionEpilogue` in
`//loom/src/loom/analysis:kernel_fusion_policy_test`.

A fresh A–B–B–A crossover after that policy change still selected `off`. The
candidate improved decode by 2.66%, warmed decode by 2.54% and prefix decode
by 1.83%, but prefill fell by 0.45% and prefix prefill by 0.47%. It compiled
2,131 kernels against 2,153 with fusion off. The rejection removed the measured
multi-dimensional reduction epilogues but did not make fusion profitable on
prefill; the tuner correctly retained `off`.

### Concurrent dispatch recheck

A fresh `tune_fusion.py --modes overlap` crossover on the same package and
compiler selected `off`. Concurrent dispatch grouping reduced every rate:
decode 0.9945, prefill 0.9930, warmed decode 0.9989, prefix prefill 0.9926
and prefix decode 0.9968. It compiled the same 2,153 kernels as the control.
The overlap mode remains opt-in and is not profitable for this workload; the
demonstrably-profitable-concurrent-dispatch item stays open.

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

## Comparing compiler builds and collective memory

Version 2 takes the median of the three cold per-request prefill rates.
Each request keeps its own token count and duration. Regenerate version 1
profiles before using them with this gate. A successful throughput comparison
also requires identical generated contents, cache counts and stop conditions
on all ranks, the same four power caps, and valid input and binary identities.
The ranks execute one logical stream. This test does not compare logits.

Use separate output directories for each comparison. Use the same binary for
both arms to isolate placement. To isolate the compiler, substitute an older
build for `REFERENCE` and omit the two candidate placement flags.

```bash
python3 -m tools.mi100.served_experiment \
  --reference "$REFERENCE" --server "$SERVER" --devices "$DEVICES" \
  --package "$PACKAGE" --probe tools/mi100/c1_probe.py --output "$RUN" \
  --baseline-mode both --candidate-mode both \
  --candidate-control-bytes 131072 --candidate-slots 2 \
  --single-pass
python3 -m tools.mi100.served_gate \
  --experiment "$RUN" --package "$PACKAGE" --devices "$DEVICES" \
  --probe tools/mi100/c1_probe.py > "$RUN-report.json"
```

`--single-pass` runs A once and B once (order `AB`) instead of repeating
balanced blocks; the gate keeps the same strict per-metric check, digest
check and identity validation. `--require-targets` also requires 400 tok/s
decode and 4,000 tok/s prefill. The experiment gate exits 1 for a failed
comparison and 2 for invalid evidence.
Registration memory is the host process high-water mark in KiB read from
`/proc`. First request time includes lazy weight loading.

The corresponding serve flags are `--collective_control_bytes=131072` and
`--collective_slots=2`. The server defaults are now a 2,097,152-byte control
prefix and 2,097,152-byte payload stripes; setting
`--collective_control_bytes=0 --collective_stripe_bytes=0` restores the fully
coherent arena. Zero control bytes keeps the entire arena coherent. A
positive prefix opts into a different contract. **Only use this after
establishing that all system atomics lie in the coherent prefixes.** Each
starts at an equal subdivision of the logical arena. Partially covered pages
stay coherent. All other pages must support ordinary uncached peer access,
with no system atomics. The runtime checks the mapping capabilities and
common address. It cannot infer which words an arbitrary program accesses
atomically. The two-slot experiment keeps small messages coherent as well as
protecting the control area. An optional `--collective_stripe_bytes`
distributes payload pages round-robin across participating devices. Zero
selects the first device.
`--collective_owner_ordinal=N` selects the group device ordinal whose local
memory owns the first ordinary payload stripe (and the single owner when no
stripe width is set); it defaults to zero and requires a control prefix.
`python3 -m tools.mi100.rank_telemetry <run-directory> --plan-owner` turns
the measured per-phase rank clocks, power headroom and PCIe roots into a
recommended owner ordinal.

`--launch_fusion=overlap` groups independently proven neighboring dispatches
with fusion off. `both-overlap` also enables both kinds of fusion.
`--launch_fusion=region` enables both kinds of fusion and lets the command-plan
scheduler consider pairs across complete transparent dispatch regions instead
of only the three-launch adjacency window. The default is `both`. None of the
placement or scheduling experiments change it.

### Selecting collective placement offline

Use a coherent control arm and a peer candidate for each crossover.
Supply one or more completed directories from the same server binary,
device configuration, package, probe and launch mode. Use only layouts
that satisfy the control-word contract above.

```bash
python3 -m tools.mi100.served_gate --select-placement "$RUN" \
  --server "$SERVER" --package "$PACKAGE" --devices "$DEVICES" \
  --probe tools/mi100/c1_probe.py > "$RUN-placement.json"
```

The selector checks each ABBA or BAAB block against its own control.
Every rate in every block must pass. It gives decode and prefill equal
weight and takes the geometric mean of the block scores for each layout.
The best qualifying layout needs at least 0.5% gain. The report records
the input fingerprint and the exact flags. An empty `selected_flags`
list and exit 1 retain coherent storage. Exit 2 indicates invalid evidence.
This offline command makes no changes to the running service.

Replaying the two placement-only Round 46 comparisons separately on
their respective binaries retained coherent storage for both. Aggregate
scores were 1.0400 and 1.0667, but all three decode rates regressed
in both experiments. The combined deployment measurements changed
the compiler as well and cannot be used to select placement in isolation.

## Kernel schedule measurements

Under the GPU lease, provide one or more builds with matching tool prefixes.
For example, `/tmp/opt-` refers to `/tmp/opt-loom-compile`,
`/tmp/opt-loom-test` and `/tmp/opt-loom-benchmark`. Each benchmark must
have a corresponding differential check and one device dispatch. The
supplied fixtures require bitwise agreement.

```bash
python3 -m tools.mi100.tune_kernel \
  --control "$CONTROL_PREFIX" --candidate "optimized=$CANDIDATE_PREFIX" \
  --source loom/src/loom/transforms/scf/test/masked_rows.loom \
  --output "$NEW_DIRECTORY" --weight dense=4
```

Repeat the command with `--replay` to check the selection against the original
files and binaries without submitting GPU work.

The tool runs a fresh ABBA block per candidate, records binary and source
hashes, retains raw check and timing results, and writes `selection.json`.
Scores use normalized host dispatch-completion p50 times. The device replay
has a separate timing field. The resource report comes from the matching
standalone compilation. Selection rejects spill plans, regressions on any
tested scenario and weighted gains below 0.5% by default. A stable candidate
name breaks ties. These measurements guide compiler heuristics offline.
They do not install or benchmark a schedule inside a serving request.

The standalone HIP reference uses signed bytes with one binary16 scale per
32 weights. It tests short and long reductions, narrow tails, row reuse,
one or four waves, and both hot and rotating weight buffers. The host checks
each shape on exactly representable inputs. The bandwidth column counts
logical encoded weight bytes per projection. It is not an HBM counter.

```bash
hipcc -std=c++17 -O3 --offload-arch=gfx908 -ffp-contract=off \
  tools/mi100/q8_reference.hip -o /tmp/q8-reference
/tmp/q8-reference > q8-reference.csv
```

## Hardware counter capture

`rocprofv3` collects gfx908 performance counters for code objects launched
through HIP. Loom's native `amdgpu` queue does not pass through the HIP
runtime, so the capture uses the same Q8 code objects and argument layout as
the matched HIP sweep. Build the products, then replay the sweep once per
counter pass and filter the counter rows to the Loom kernels:

```bash
export PATH=/opt/rocm/bin:$PATH
python3 -m tools.mi100.q8_products --source "$MERGED" --prefix "$PREFIX" \
  --output "$CONTROL_DIR"
hipcc -std=c++17 -O3 --offload-arch=gfx908 -ffp-contract=off \
  tools/mi100/q8_reference.hip -o /tmp/q8-reference
rocprofv3 -d "$CAPTURE" --output-format csv --kernel-trace \
  --kernel-include-regex 'llm.portable.gemv_q8' \
  --pmc FetchSize --pmc WriteSize --pmc TCC_HIT_sum --pmc TCC_MISS_sum \
  --pmc TCC_EA0_RDREQ_DRAM_sum --pmc TCC_EA0_WRREQ_DRAM_sum --pmc SQ_WAVES \
  -- /tmp/q8-reference "$CONTROL_DIR" "$CONTROL_DIR" > q8.csv
python3 -m tools.mi100.hardware_counters "$CAPTURE" \
  --kernel-regex 'llm.portable.gemv_q8' --json > counters.json
```

The [capture](results/2026-12-28-q8-hardware-counters.csv) records per-dispatch
means for the eight Q8 projection shapes. `FetchSize` and `WriteSize` are
reported in KiB and include cache effects. The DRAM counters count 32- or
64-byte requests, so the tool reports request counts and byte bounds rather
than treating every request as one width. `kernel_ids` identifies the two code
objects loaded for each shape. The tiled row combines K=768 and K=4096 because
both use the same symbol and launch geometry. `hardware_counters.py` also emits
`profile_counter` rows for `counter_gate` and can enforce a traffic or cache-hit
budget with `--max-hbm-bytes` and `--min-cache-hit-rate`.

For longer profiling builds, pass
`--per_file_copt=runtime/src/iree/hal/driver/amd/gpu/profile.c@-DIREE_HAL_AMD_GPU_PROFILE_CAPACITY=65536`
to Bazel. The default remains 4096. Use a power of two. Capture with
`--device_profiling_mode=queue-events,dispatch-events,executable-metadata`
and `--device_profiling_output=run.ireeprof`.

```bash
iree-profile dispatch --dispatch_events --format=jsonl run.ireeprof > run.jsonl
python3 -m tools.mi100.dispatch_delta run.jsonl --summarize
python3 -m tools.mi100.dispatch_delta before.jsonl after.jsonl \
  --same-graph --steps 26 --minimum-dispatches 500
```

The summary groups identical launch sequences across sessions. Timestamps
are local to each device. Durations are averaged over rank submissions.
A busy sum counts overlapping work multiple times. A rank-balanced group
alone cannot establish completeness of a truncated capture. Comparison
requires the same number of valid events in each sampled submission.
The optional minimum filters small repeated command buffers such as weight
copies. Use `--same-graph` for placement or instruction changes with exactly
matching kernel names and geometry.

The conventional throughput gate rejects speculative timing fields.
`python3 -m tools.mi100.verified_decode results.json` reports delivered tokens
and accepted drafts per second separately, using only tokens in the timed
decode interval. It checks that all four ranks report matching counts.

## Reference coverage

`tools/mi100/reference_coverage.py` audits the standalone external references
for the major MI100 computational families. It checks that each reference
source and recorded hardware result exists, that the result retains its
measurement columns, and that at least one row is present. It does not rerun
the reference; it protects the evidence trail from silent loss.

| Family | Reference | Recorded result |
|---|---|---|
| Quantized GEMV | `q8_reference.hip` | `results/2026-12-28-q8-matched.csv` |
| Grouped INT8 GEMM | `aiter_reference.hip` | `results/2026-12-28-aiter.csv` |
| MoE | `moe_reference.py` | `results/2026-12-28-moe.csv` |
| Attention | `attention_reference.hip` | `results/2026-12-28-attention-max.csv` |
| Paged attention | `attention_reference.hip` | `results/2026-12-28-attention-source.csv` |
| Collective all-reduce | `vllm_reference.hip` | `results/2026-12-28-allreduce.csv` |

```bash
python3 -m tools.mi100.reference_coverage --json \
  > tools/mi100/results/2026-12-29-reference-coverage.json
```

The [recorded coverage report](results/2026-12-29-reference-coverage.json)
passes all six families. Test: `//tools/mi100:reference_coverage_test`.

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

## Register-pressure prediction

`tools/mi100/register_pressure.py` fits a per-register-class linear model from
compile reports, predicting the final allocated register count from the
scheduler's predicted peak live units. It extracts scalar and vector
observations from `target_resources`, fits `final = slope * peak + intercept`,
and reports mean and maximum absolute error against the recorded final counts.
It is an offline predictor, not a hardware measurement.

```bash
python3 -m tools.mi100.register_pressure \
  /tmp/mi100_q8_counters/control/*.json --json \
  > tools/mi100/results/2026-12-29-register-pressure.json
```

The [recorded fit](results/2026-12-29-register-pressure.json) uses eight gfx908
Q8 projection reports. The fitted models and errors are:

| Class | Slope | Intercept | Observations | Mean absolute error | Max error |
|---|---:|---:|---:|---:|---:|
| `amdgpu.sgpr` | 0.9816 | -4.4509 | 8 | 0.75 | 1 |
| `amdgpu.vgpr` | 1.0571 | -2.6502 | 8 | 1.125 | 4 |

Test: `//tools/mi100:register_pressure_test`.

## Memory hierarchy and cache-reuse costing

`tools/mi100/memory_hierarchy.py` turns the L2 (TCC) counters of a
`hardware_counters.py` summary into a two-level cost model. On gfx908 every
`TCC_MISS` becomes a DRAM read request, every `TCC_HIT` is served by L2 without
reaching DRAM, and each request moves one 64-byte line; the extractor validates
both identities against `FetchSize` so a target with another line size is
rejected rather than mis-costed. It then fits

```text
duration_ns = fixed_ns + l2_hit_byte_ns * l2_hit_bytes + dram_byte_ns * dram_bytes
              with 0 <= l2_hit_byte_ns <= dram_byte_ns
```

by an exact active-set least-squares solver. The ordering constraint is
physical: a cache level can never be slower than DRAM, so when the measurements
cannot separate the levels the fit lands on the `l2_hit_byte_ns == dram_byte_ns`
boundary and reports `levels_separated: false` instead of inventing a cheaper
cache level.

```bash
python3 -m tools.mi100.memory_hierarchy \
  /tmp/mi100_q8_counters/hardware-summary.json --json \
  > tools/mi100/results/2026-12-29-memory-hierarchy.json
```

The [recorded calibration](results/2026-12-29-memory-hierarchy.json) uses the
seven measured Q8 decode kernel and grid combinations:

| Term | Value | Effective bytes/ns |
|---|---:|---:|
| `fixed_ns` | 6484.4 | |
| `l2_hit_byte_ns` | 0.0011219 | 891.3 |
| `dram_byte_ns` | 0.0011219 | 891.3 |

The active constraint is `l2_hit_byte_ns = dram_byte_ns`: on these kernels,
bytes served from L2 cost the same as bytes from DRAM, so the two levels do not
separate. Mean absolute error is 8,558.7 ns against a mean measured duration of
37,099 ns (R² 0.90). The largest residuals are two dispatches with nearly
identical 40 MB traffic but very different times: `gemv_q8_0_longstaged` at grid
196608 measures 116,209 ns against a 94,193 ns prediction, while
`gemv_q8_0_staged` at grid 786432 measures 69,198 ns against 89,318 ns. A
per-byte model cannot tell them apart. The calibration is a fit over measured
kernels, not a measurement of any dispatch it later scores.

`build_cost_tables` emits two tables for `cost_model.py`. `memory_hierarchy_costs`
holds the per-level byte costs, and `cache_reuse` records the measured L2 hit
rate per kernel and grid with pooled family and global defaults (0.4537 over all
rows). `estimate_execution_cost` splits a compile report's dispatch-issued read
bytes at the hit rate of the same kernel and grid, charging the remainder and
all writes to DRAM, and names the basis of the rate it used: `row`,
`function_default` or `default`. Reuse rows are keyed by the hardware kernel
name and `workload.workgroup_count`, so they apply to the same function in a
compile report.

Two limits stay explicit. The split needs a recorded read/write byte count;
a combined `total_bytes` reports `memory_read_write_split` as missing evidence.
It also needs `dispatch_workitem_count`, which the compiler records only for
static workgroup counts, so the Q8 projection kernels launched with
runtime-dependent grids report it missing rather than being scored per dispatch.
Test: `//tools/mi100:memory_hierarchy_test`.

### Synchronization and communication costing

`synchronization_breakdown` in `cost_model.py` replaces the flat `sync_ns` term
with a per-kind, per-counter cost when a `synchronization_kind_costs` table is
supplied. Execution barriers come from the instruction mix and wait actions
from the wait plan. When `wait_reason_summary_rows` are recorded, each wait
counter and reason is priced separately, which is where communication costing
lives: waits on the `lds` counter synchronize workgroup communication through
shared memory, `smem` waits cover scalar loads, and `vmem_*` waits synchronize
global memory. A counter entry overrides the kind default only for the kinds it
lists.

```json
"synchronization_kind_costs": {
  "execution_barrier": 10.0,
  "actions": {"full_drain": 2.0, "partial_wait": 0.5},
  "counters": {"lds": {"full_drain": 3.0, "partial_wait": 0.8}}
}
```

On the captured Q8 `gemv_q8_0_staged` report the breakdown reconciles exactly:
the per-counter rows sum to the wait plan's 33 actions per workitem, of which
24 are `lds` waits (17 partial, 7 drains) against 3 execution barriers, so
shared-memory communication dominates this kernel's synchronization. Every
action without a cost is listed under `uncosted_actions` rather than assumed
free, and a missing barrier count or wait plan is reported as missing evidence.
The table is supplied by tuning; unlike the memory hierarchy it has no recorded
hardware calibration. Test: `//tools/mi100:cost_model_test`.

### Execution-frequency-weighted decisions

A per-dispatch cost only matters in proportion to how often the dispatch runs.
`tools/mi100/execution_frequency.py` joins the measured dispatch count of each
kernel and grid in a `hardware_counters.py` summary to per-dispatch costs,
measured or predicted, and reports each kernel's share of a step, the ranking
by step time, and every row whose step rank differs from its per-dispatch rank.

```bash
python3 -m tools.mi100.execution_frequency \
  /tmp/mi100_q8_counters/hardware-summary.json --json \
  > tools/mi100/results/2026-12-29-execution-frequency.json
```

The [recorded weighting](results/2026-12-29-execution-frequency.json) uses the
measured mean durations of the seven Q8 kernel and grid combinations, 1,846.9 ms
of dispatch time in total:

| Kernel | Grid | Dispatches | Per dispatch | Step | Share | Rank change |
|---|---:|---:|---:|---:|---:|---|
| `gemv_q8_0_longstaged` | 196608 | 6,664 | 116.2 µs | 774.4 ms | 41.9% | |
| `gemv_q8_0_staged` | 786432 | 6,664 | 69.2 µs | 461.1 ms | 25.0% | |
| `gemv_q8_0_tiled` | 196608 | 13,328 | 17.5 µs | 232.6 ms | 12.6% | 4 → 3 |
| `gemv_q8_0_staged` | 262144 | 6,664 | 24.4 µs | 162.9 ms | 8.8% | 3 → 4 |
| `gemv_q8_0_longstaged` | 512 | 6,664 | 12.3 µs | 82.2 ms | 4.5% | |
| `gemv_q8_0_staged` | 49152 | 6,664 | 12.2 µs | 81.0 ms | 4.4% | |
| `gemv_q8_0_rows1` | 6144 | 6,664 | 7.9 µs | 52.6 ms | 2.9% | |

The two rank changes are the point: `gemv_q8_0_staged` at grid 262144 is slower
per dispatch than `gemv_q8_0_tiled`, but the tiled kernel runs twice as often
and costs 43% more per step, so an unweighted cost model would mis-rank the
tuning priority.

Joins are conservative. A cost with a grid joins exactly that kernel and grid; a
cost without one joins only a function with a single measured grid, and is
otherwise reported as ambiguous with its candidate grids. Frequencies without a
cost are listed with their measured duration, and the result reports what share
of the measured step time the weighted rows cover. `estimate_execution_cost`
accepts a measured `execution_count` and reports the per-dispatch total weighted
by it. Dispatch frequency is runtime information, so the compile-time fusion
policy keeps its per-launch estimates; the weighting is the workload-level
decision input where the frequency is known. Test:
`//tools/mi100:execution_frequency_test`.

### Automated calibration

`tools/mi100/calibration.py` is the join layer between measured kernels and
compiled ones. It matches each measured kernel and grid of a hardware summary
to compile reports by function and workgroup size, but only when every report
of that function agrees on its per-workitem counts; otherwise the kernel is
reported as ambiguous rather than joined to an arbitrary report. Per-dispatch
features scale the per-workitem counts by the measured grid, which the reports
lack for runtime-sized launches.

Before fitting anything it reports which cost coefficients the joined evidence
can identify. A coefficient is identifiable only when its column adds rank to
the design, so instruction, memory and synchronization counts that all scale
with one grid are named as collinear instead of being fitted to an arbitrary
solution. When the design has full rank the base coefficients are fitted by
exact non-negative least squares, so no cost comes out negative. The result
carries the memory-hierarchy tables and dispatch frequencies calibrated from
the same summary, and lists every uncalibrated part rather than filling it
with a guess.

```bash
python3 -m tools.mi100.calibration \
  /tmp/mi100_q8_counters/hardware-summary.json \
  $(for f in /tmp/mi100_q8_counters/control/*.json; do echo --report $f; done) \
  --json > tools/mi100/results/2026-12-29-calibration.json
```

The [recorded calibration](results/2026-12-29-calibration.json) does not
calibrate the base coefficients, and says why. Four of the seven measured
kernels join: the three `gemv_q8_0_staged` grids, whose reports agree because
K fixes the loop body and N only sets the grid, and `gemv_q8_0_rows1`.
`gemv_q8_0_tiled` and both `gemv_q8_0_longstaged` grids are ambiguous, because
their reports were compiled for different K and disagree on per-workitem counts.
Over the four joined rows the design has rank 3 of 4: the staged rows' per-workitem
counts are identical, so instruction, memory and synchronization counts all
scale with the grid and only `fixed_ns` is identifiable. The compiled counts
are also lower bounds, since every loop in these reports has a runtime trip
count. The memory hierarchy and cache reuse calibrate from the same summary.

Closing this needs captures with static dispatch grids, which make `tiled` and
`longstaged` joinable and let per-dispatch features vary independently, from
more than one kernel family. The checklist item stays open until the base
coefficients calibrate. Test: `//tools/mi100:calibration_test`.

## Track qualification

`tools/mi100/track_qualification.py` runs the served gate against every
deployment track from a JSON configuration. Each track names a package, a
recorded tuning profile and historical baseline captures. The tool re-evaluates
the profile, reports regression and 400/4,000 target progress per track, and
fails unless every track qualifies. It does not start a server or submit GPU
work; it consumes recorded evidence so the same gate can run offline.

```bash
python3 -m tools.mi100.track_qualification \
  --config tools/mi100/results/2026-12-29-track-qualification-config.json --json \
  > tools/mi100/results/2026-12-29-track-qualification.json
```

The [recorded report](results/2026-12-29-track-qualification.json) covers the
`ep4r40` and `ep4r46` tracks. Both selected `off`, passed their regression
comparison against the matching historical captures, and failed the
performance targets:

| Track | W5 decode | W5 prefill | Target |
|---|---:|---:|---|
| `ep4r40` | 30.96 tok/s | 650.89 tok/s | Fail |
| `ep4r46` | 64.46 tok/s | 1,425.46 tok/s | Fail |

The automation is tested by `//tools/mi100:track_qualification_test`; the
400 decode and 4,000 prefill objectives remain open.

## Version 2 measurements on 2026-12-28

[Individual C1 runs](results/2026-12-28-c1.csv) cover four MI100s at
105 W each, one logical stream and unmodified packages. Entries below
are medians of two observations per arm in tokens per second. The strict
comparison rejects a loss on any of the five metrics, even when a loss
is small enough to be noise. Two observations cannot establish statistical
significance. Each comparison matched all eight generated outputs.

| Comparison | Package | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| Compiler | ep4r40 | 29.47 → 29.02 | 641.76 → 636.21 | 27.13 → 26.78 | 545.10 → 541.00 | 26.81 → 26.35 | Fail |
| Compiler | ep4r46 | 65.11 → 65.68 | 1,406.18 → 1,407.20 | 61.94 → 62.55 | 1,288.59 → 1,287.88 | 61.55 → 62.20 | Fail |
| Single prefix | ep4r46 | 65.55 → 62.23 | 1,415.97 → 1,629.55 | 62.41 → 59.22 | 1,296.47 → 1,467.60 | 62.07 → 58.63 | Fail |
| Two prefixes | ep4r46 | 66.10 → 65.82 | 1,405.77 → 1,622.20 | 62.79 → 62.76 | 1,288.10 → 1,459.78 | 62.50 → 61.86 | Fail |
| Overlap | ep4r46 | 65.72 → 65.44 | 1,611.03 → 1,607.56 | 62.63 → 62.22 | 1,444.72 → 1,440.37 | 61.41 → 61.77 | Fail |
| Deployment | ep4r46 | 64.79 → 65.61 | 1,406.87 → 1,604.74 | 61.78 → 62.36 | 1,287.02 → 1,438.86 | 61.50 → 61.47 | Fail |

The two compiler-only comparisons use `6755028ff6` and the intermediate
build with SHA-256 starting `3b003afc113b`, with the same fusion and memory
settings. That candidate predates projection fusion across epilogues and
signed prefix clipping. The deployment experiment compares `6755028ff6`
to the final build with two coherent 128 KiB prefixes and a single peer
payload owner. All five final tool binaries matched the rebuild at
`3571c60bfa` byte for byte. The deployment comparison includes both
compiler and runtime changes.

The single-prefix experiment put all but the initial 256 bytes, rounded
up to the page size, in peer memory. The two-prefix experiment compared
two coherent 128 KiB prefixes with an entirely coherent arena on a single
build. The overlap experiment held this layout fixed and toggled
`both` versus `both-overlap`. The CSV includes every server hash. Its
package digest is SHA-256 over compact JSON of sorted rank-directory,
filename and file-hash triples for definition, bytecode, control, preparation
and tokenizer files. The output digest hashes the eight concatenated
hex content digests in request order.

[Microbenchmark runs](results/2026-12-28-micro.csv) use normalized p50
times per dispatch in batches of 24 on one MI100. The table gives the
mean of the two p50 values per arm. This is a separate repetition from
development measurements. Every scenario passed the bitwise checks.

| Case | Control µs | Candidate µs | Speedup |
|---|---:|---:|---:|
| Masked rows, empty | 35.385 | 6.024 | 5.87× |
| Masked rows, 511 active | 35.602 | 29.104 | 1.22× |
| Masked rows, all active | 35.620 | 32.044 | 1.11× |
| Signed prefix, empty | 38.554 | 6.014 | 6.41× |
| Signed prefix, 37 columns | 38.652 | 6.511 | 5.94× |
| Signed prefix, limit above extent | 39.058 | 35.874 | 1.09× |
| Recurrent state, i32 | 46.900 | 12.637 | 3.71× |
| Recurrent state, f32 | 45.635 | 12.431 | 3.67× |
| Two signed-byte projections | 147.256 | 83.669 | 1.76× |

The four-step masked loop regressed on dense rows. The 16-step version
won against four and eight steps on the measured scenarios. The state
kernels retained a single global load and store, and projection fusion
reduced static load bytes from 52 to 32. The four fixtures had no reported
spills and retained 100% estimated occupancy. The [HIP shape sweep](results/2026-12-28-q8-hip.csv)
uses separate timing and a different reduction tree. It establishes a
reference for the encoded layout. The standalone alignment instruction
change showed mixed results on the served Q8 shapes.

A separate diagnostic capture used a 521-token prompt. Over 104 rank
submissions, 32 pairs per decode step with grids of 192 and 96 workgroups
went from 15.89 µs per pair to 9.96 µs fused. Average decode span went
from 13.25 to 13.33 ms despite those local savings. For the 512-token
prefill chunk, large all-reduce time per rank went from 131.13 to 56.27 ms
and total span from 324.28 to 284.96 ms. These traces differ in both
compiler build and placement. Device timings exclude host overhead and are
separate from C1 throughput.

## Calibrating saturated reductions on gfx908

The [dispatch comparisons](results/2026-12-28-dispatch.csv) use 26 decode
submissions on each of four ranks. The Round 40 comparisons share one
fusion-off capture of the pre-calibration build. The three candidate
captures use `both`, with coherent memory throughout. The Round 46 row
compares the two earlier deployment profiles, including the change in
placement. Server hashes are from the profiling builds. The profile ring
size differs from the served tests. Each row repeats the *whole* submission
span. A negative pair delta means the pair saved time. Ranks, repeated
steps and repeated layers in one capture are correlated observations.

| Round 40 policy | Dispatches per step | Mean rank span |
|---|---:|---:|
| Fusion off | 1,277 | 27.95 ms |
| Before calibration | 1,129 | 30.02 ms |
| Reject saturated ratios of 2 or more | 1,161 | 31.04 ms |
| Reject saturated ratios of 1.5 or more | 1,193 | 27.76 ms |

With fusion off, the 2,304 and 1,152 workgroup launches together took
84.58 µs. Fusion took 133.56 µs. A nested pair of 768 and 384 took
36.77 µs separately and 46.43 µs fused. Rejecting only those ratios left
a competing pair of 768 and 1,152 at 78.92 µs fused versus 52.49 µs
separately. Other work also slowed in that capture. The ratio threshold
applies only to gfx908 horizontal row reductions and dot products with
256 threads and at least 1,024 combined workgroups. The 192 and 96
workgroup pair remains eligible. The threshold is a hardware heuristic.
It does not depend on kernel symbols or model metadata.

To recompute each comparison from its two raw JSONL captures, run

```bash
python3 -m tools.mi100.dispatch_delta control.jsonl candidate.jsonl \
  --steps 26 --minimum-dispatches 500
```

## Accounting for device activity

`dispatch_delta --summarize` now includes a [per-rank breakdown](results/2026-12-28-ranks.csv).
For each submission, it takes the union of dispatch intervals on the
same device clock. The span extends from the first start to the last end.
Coverage plus idle time equals this span. Coverage plus extra busy time
equals the sum of dispatch durations. Concurrent time counts each interval
with at least two dispatches active once, regardless of overlap depth.
The spread of rank means measures duration differences across devices.
It is available only for graphs with equal numbers of submissions on
every rank. It cannot measure the difference in absolute start times
without synchronized clocks.

The original arms use the baseline build with fusion enabled. Round 40
has a single full prefill observation per rank for each arm. Pre-calibration,
the intermediate policy, and calibration have identical 2,041-dispatch
prefill sequences. Spans were 632.57, 681.20 and 825.92 ms respectively.
Large all-reduce time alone rose from 44.44 to 150.20 ms between the first
and last captures. Single captures can vary substantially, so we retain
all observations and use separate interleaved served runs for qualification.

The Round 46 deployment profile recorded 0.923 ms of idle intervals and
12.405 ms of covered dispatches per decode submission, with zero concurrent
time. Even eliminating every such idle interval leaves 12.405 ms of device
work against a 2.50 ms budget if dispatch durations stay fixed. These
intervals exclude host work outside the command buffer. Device execution
can include waiting inside collective kernels. For full prefill, the
range across ranks of total large all-reduce duration was 13.97 ms on
the original build and 35.86 ms in the deployment capture.

## Matching Q8 work and timing

The [paired sweep](results/2026-12-28-q8-matched.csv) times HIP and the
emitted Loom kernels through HIP events in one process. Each measurement is
the median of 12 batches of 64 calls after one warmup batch. The HIP
references run first. Each shape and reuse mode then gets an A–B–B–A
block with the two Loom builds. A is `6755028ff6` and B is the build at
`cd2f89ff7b`. The reported time for each Loom build is the mean of its two
batch medians. The [resource table](results/2026-12-28-q8-resources.csv)
contains the workgroup counts, generated code hashes and compiler hashes.

These are single-vector projections. Inputs and all packed blocks are
identical across kernels, including binary16 scales per 32 signed weights.
Every output word must match a scalar double-precision sum converted to
float, before and after timing. The synthetic dyadic values admit exact
sums even for distinct association orders. Passing does not qualify
reassociation on general inputs. Rotating buffers repeat the same bytes
at different addresses. The ring is limited to 64 matrices, so narrow
outputs can still fit in cache. Logical weight bandwidth excludes activation,
scale conversion and output costs from the byte count.

| Weight reuse | Candidate wins vs control | Geometric mean of control time divided by candidate time | Wins vs fastest of five HIP variants |
|---|---:|---:|---:|
| One matrix | 8 of 8 | 1.0114× | 4 of 8 |
| Rotating matrices | 6 of 8 | 1.0083× | 4 of 8 |

The largest relative gap was K=5,120 and N=5 with hot weights. The
candidate took 5.716 µs versus 4.060 µs for one output per four-wave
workgroup in HIP. K=12,288 and N=3,072 with rotating weights took
135.207 µs versus 124.642 µs for four outputs per four-wave workgroup.
Both Loom products used 52,288 bytes of LDS and had 10% estimated
occupancy. The observed difference is an upper bound on time recoverable
by matching those reference times in this harness. No single shape
represents model throughput.

To reproduce, build the upstream `//lib/platforms/amdgpu/gfx908/testing:gemv_q8_checks_bc`
target at Loom Port revision `834e865`. Set `Q8_LIBRARY` to the resulting
`gemv_q8_checks_bc.loombc`. The driver generates only calls to the public
projection template. It checks dispatch geometry, unshifted bindings and
kernel argument metadata before writing launch lists. All 16 code objects
rebuilt from this library matched the measured code byte for byte. The
source column in the archived table hashes the original merged benchmark.
A fresh library run hashes the input bytecode. Compare the code and module
hashes when changing the fixture container.

```bash
export PATH=/opt/rocm/llvm/bin:$PATH
python3 -m tools.mi100.q8_products --library "$Q8_LIBRARY" --link "$LOOM_LINK" \
  --prefix "$CONTROL_PREFIX" --output "$CONTROL_DIR"
python3 -m tools.mi100.q8_products --library "$Q8_LIBRARY" --link "$LOOM_LINK" \
  --prefix "$CANDIDATE_PREFIX" --output "$CANDIDATE_DIR"
hipcc -std=c++17 -O3 --offload-arch=gfx908 -ffp-contract=off \
  tools/mi100/q8_reference.hip -o /tmp/q8-reference
/tmp/q8-reference "$CONTROL_DIR" "$CANDIDATE_DIR" > matched.csv
```

## Placement and calibration follow-ups

The [stripe experiment](results/2026-12-28-stripes.csv) held the calibrated
profiling binary and two coherent 128 KiB prefixes fixed. In A–B–B–A
order the peer payload either lived on a single GPU or used 384 KiB
round-robin stripes across all four. The known-answer digest matched and
the four ranks agreed on the separate 521-token prompt in each run.

| Placement | Decode span | Full prefill span | Large all-reduce time | Range across ranks for large all-reduce |
|---|---:|---:|---:|---:|
| Single owner | 13.323 ms | 280.93 ms | 54.83 ms | 25.74 ms |
| Striped | 13.221 ms | 293.87 ms | 56.36 ms | 28.58 ms |

Each value averages two server captures. Each capture includes 104 rank
submissions for decode and four for a full prefill chunk. Striping failed
to reduce collective time or the range across ranks. The deployment
comparison retains one owner.

The calibrated rows in the [served results](results/2026-12-28-c1.csv)
compare `6755028ff6` to `cd2f89ff7b` with profiling disabled. Round 40
keeps the placement coherent on both builds. Round 46 includes the
single-owner peer placement in the candidate. The GPU lease serialized
measurements, though CPU and storage were shared. An independent upstream
build ran during part of the Round 40 comparison.

| Package | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode | Gate |
|---|---:|---:|---:|---:|---:|---|
| ep4r40 | 29.83 → 30.90 | 650.92 → 645.06 | 27.49 → 28.42 | 556.37 → 546.38 | 27.19 → 28.08 | Fail |
| ep4r46 | 65.20 → 65.73 | 1,415.30 → 1,615.96 | 62.20 → 62.61 | 1,294.61 → 1,451.95 | 61.87 → 61.92 | Pass |

Both comparisons matched all eight outputs. The Round 46 candidate
used `--collective_control_bytes=131072 --collective_slots=2` and
`--launch_fusion=both`. The placement-only experiment above accounts
for most of the prefill change. Round 46 improved 0.81% on cold decode
and 14.18% on cold prefill. Its smallest margin was 0.05 tok/s on
prefix decode. This limited C1 sample does not establish a repeatable
win on every metric or satisfy the 400/4,000 targets. Round 40 failed
both prefill comparisons.

| Package | Boot seconds | First request seconds | Boot peak host KiB | Compiled kernels |
|---|---:|---:|---:|---:|
| ep4r40 | 6.358 → 6.353 | 99.6 → 118.4 | 806,176 → 846,624 | 1,508 → 1,508 |
| ep4r46 | 7.427 → 7.474 | 90.2 → 92.6 | 963,160 → 928,102 | 2,131 → 2,132 |

## Clean upstream execution and guarded row bounds

The unmodified Loom Port tree at `834e86512768c1afdfc45195bb7d484ef974bf64`
exposed a pre-existing verifier failure in grouped MXFP4. Both
`6755028ff6` and `cd2f89ff7b` issued the same eight errors on the same
expert bytecode. The live arm promises an in-range row. A later load is
guarded by the same predicate, but the verifier had lost that relation at
the join. Commit `dc1559bee7` checks the selected arm in structured IR and
in a two-arm CFG with unique entrances. The full access must still fit.
Regression cases cover unrelated predicates, incorrect result positions,
oversized vectors and a bypass that can reach the sentinel.

All 15 upstream targets then passed with fresh test execution. The 13
targets reporting Loom JSON ran 301 trials across 298 scenarios, with
zero skips and failures. They include 29 expert, 37 Q8, 102 projection,
31 matrix projection and 11 routing scenarios. The other targets checked
the scalar recurrence and 30 gfx908 chunked recurrence scenarios against
a serial oracle. The largest reported output absolute error was 0.0001914
and the largest reported output RMS error was 0.000005703. These are
numerical comparisons of two algorithms. The separate nine local device
fixtures passed all 40 differential trials.

To reproduce, use a clean checkout of that revision. Build before taking
the GPU lease, then run the test command under the lease. The module
override points at the local compiler.

```bash
HRX=$PWD
cd "$LOOM_PORT"
args=(-c opt --features=-thin_lto --override_module="hrx=$HRX"
      --define=LOOM_PORT_PYTHON="$HRX/.venv/bin/python"
      //lib/platforms/amdgpu/gfx908/testing:all
      //lib/kernels/mistral5/gdp/testing:{chunk_gfx908_test,scalar_test}
      //lib/kernels/mistral5/testing:all)
bazel build --build_tests_only "${args[@]}"
bazel test --nocache_test_results --local_test_jobs=1 "${args[@]}"
```

## Sibling implementation measurements

These standalone harnesses compile kernels from the sibling projects
in place. The runs used 105 W MI100s under the same GPU lease. They
measure kernel calls and exclude serving, weight loading, compilation
and host-side input preparation.

### Four-rank FP32 all-reduce

[All 216 timed batches](results/2026-12-28-allreduce.csv) compare
`int8-vllm` at `6382985c47` with both Loom Port all-reduce kernels from
`834e865`. The Loom binaries compiled at `cd2f89ff7b` were byte-identical
when rebuilt at `dc1559bee7`. All four ranks checked every output against
the exact host sum after each batch, with new dyadic inputs per batch.
The sequence was one-stage, two-stage, Loom, Loom, two-stage, one-stage.
Each leg included three warmup and 12 measured batches of eight calls.
Times are medians of the slowest rank's mean device-event time per call
in each of 24 batches.

| FP32 values per rank | vLLM one-stage µs | vLLM two-stage µs | Loom coherent µs |
|---:|---:|---:|---:|
| 3,072 | 8.64 | 11.83 | 15.82 |
| 49,152 | 14.09 | 16.67 | 112.96 |
| 393,216 | 59.89 | 46.19 | 659.83 |

vLLM read peer input pointers with 512 threads and 2, 16 or 16 blocks.
The two-stage algorithm reduces a quarter on each rank and gathers peer
partials. This halves logical remote payload reads from three times the
input per rank to 1.5 times, excluding control, cache and transaction
effects. The crossover agrees with vLLM's four-rank 512 KiB threshold
on these three sizes. Loom used 1 × 1,024 or 64 × 256 threads and a
16 MiB coherent host arena for staging. The timings include that placement
difference. The single-owner peer deployment measured above has a different
layout. These ratios cannot predict its serving gain.

```bash
src="$LOOM_PORT/lib/kernels/collective"
for k in allreduce allreduce_large; do
  "$LOOM_COMPILE" "$src/$k.loom" --target=amdgpu:gfx908 \
    --root="@llm.collective.$k" --output="/tmp/$k.hsaco"
done
headers=../int8-vllm/build/temp.linux-x86_64-cpython-312/csrc
hipcc -std=c++20 -O3 -DUSE_ROCM --offload-arch=gfx908 -I"$headers" \
  tools/mi100/vllm_reference.hip -o /tmp/collective-reference
timeout -k 5 30 /tmp/collective-reference /tmp/allreduce{,_large}.hsaco > allreduce.csv
```

### AITER grouped INT8 contractions

[All 62 measurements](results/2026-12-28-aiter.csv) use `int8-aiter` at
`c196c597f7`. Each case checks the GPU result before and after timing
against an independent host calculation of the corresponding arithmetic.
Each time is the median of 12 event batches after warmup. A batch has 64
calls for one row and eight otherwise. The following rows use rotating
weight addresses with K=3,072 and N=4,096.

| M | Q8 to GS128 inside kernel, FP32 µs | Preshuffled 16 × 32, BF16 µs | Preshuffled 16 × 64, split-K 4, BF16 µs |
|---:|---:|---:|---:|
| 1 | 255.570 | 83.632 | 51.219 |
| 16 | 287.190 | 89.860 | 60.910 |
| 512 | 2,192.217 | 1,001.149 | 921.409 |

The first activation and Q8 blocks match the Loom projection test. Each
group of 128 weights shares the largest of four Q8 scales, introducing
requantization error. The preshuffled input uses MFMA fragment order
prepared before timing. Split execution includes the partial-buffer
reset and conversion. Tile width also changed with split count. Relative
L2 error against the original Q8 dot ranged from 0.247% to 0.493% for
FP32 output and 0.302% to 0.515% for BF16. At M=1 the Loom Q8 path
took 42.901 and 42.951 µs on this shape in the separate matched sweep.
The AITER results do not qualify a precision change in Loom.

```bash
k=../int8-aiter/csrc/kernels
hipcc -std=c++17 -O3 -ffp-contract=off -fno-strict-aliasing --offload-arch=gfx908 \
  tools/mi100/aiter_reference.hip "$k/gemm_packed_g128_gfx908.hip" \
  "$k/gemm_a8w8_m16_gfx908.hip" -o /tmp/aiter-reference
ROCR_VISIBLE_DEVICES=0 /tmp/aiter-reference > aiter.csv
```

## Dispatch time by launch geometry

`dispatch_delta --summarize` also groups each command graph by emitted
entry name, workgroup count and workgroup size. The [four captures by
geometry](results/2026-12-28-shapes.csv) join the stripe experiment by
run and graph. A zero grid in the raw profile becomes `unknown` in this
table. Its row can combine different indirect dispatch sizes. Per-call
p95 uses the nearest rank in the sorted duration samples. Per-submission
time sums all occurrences then averages over rank submissions. Exclusive
time includes only intervals with exactly one running dispatch in that
submission. Its sum plus concurrent time equals coverage. No synchronized
clock across GPUs is assumed.

The two single-owner captures averaged 12.411 ms of decode dispatches
and 279.285 ms of prefill dispatches. The three largest entries in each
graph were as follows.

| Graph | Entry | Grid | Threads | Calls | Mean total per rank |
|---|---|---|---:|---:|---:|
| Decode | All-reduce | 1 | 1,024 | 68 | 1.425 ms |
| Decode | Tiled Q8 GEMV | 768 | 256 | 64 | 0.921 ms |
| Decode | Grouped MXFP4 GEMV | Unknown | 64 | 56 | 0.832 ms |
| Prefill | Grouped MXFP4 matrix multiply | Unknown | 256 | 56 | 64.436 ms |
| Prefill | Large all-reduce | 64 | 256 | 188 | 54.827 ms |
| Prefill | Chunked recurrence | Unknown | 256 | 32 | 39.161 ms |

With no observed overlap these entries alone consumed 3.178 ms of the
2.5 ms decode budget and 158.424 ms of the 128 ms budget for a 512-token
prefill chunk. Collective durations include any time spent waiting for
other ranks. These profiles cannot determine how much of that time can
be recovered by improving the collective in isolation.

## Replaying the request timings

The [per-request table](results/2026-12-28-c1-timings.csv) retains the
four prompt and decode clocks, token and prefix counts, wall time, stop
reason and output digest for each request. The table excludes generated
text and prompts. Join on experiment and run to the [served run table](results/2026-12-28-c1.csv).
Recompute the five per-run rates, arm medians and regressions on a CPU
from the repository root.

```bash
p=tools/mi100/results/2026-12-28-c1
python3 -m tools.mi100.c1_timings "$p.csv" "$p-timings.csv"
```

Each cold decode rate is the median of three per-request medians. Each
request takes the median across ranks of `1000 × (output_tokens − 1) /
predicted_ms` because prefill produces the first token. The four ranks
serve the same stream. Prefill uses the prompt length divided by the
median rank prompt duration for that request. The warmed and prefix
columns use separate requests. The run table rounds to seven decimal
places. The replay compares arm medians before rounding.

To export a new timings file, pass one `--capture experiment=directory`
per experiment to the same command with a new output path. Export checks
all four generated strings against the recorded digest before discarding
the text. The CSV replay checks the arithmetic and request identities.
Use `served_gate` on the original directories to verify server, model,
device and telemetry evidence. The independent recorded-capture checks
in `w1_w5_gate` and `final_acceptance` now require per-rank text or
digests and compare greedy results at every request position. They do
not require independent stochastic samples to emit identical text.

## Final compiler replay

The final compiler at `dc1559bee7` includes the guarded-index verifier
fix. All eight Q8 projection code objects matched the calibrated build.
Both packages used the original `6755028ff6` reference, unchanged
packages and the placement and fusion settings of the calibrated run.
Each arm started two fresh servers in A–B–B–A order. The GPU lease
serialized the tests. The CPU and filesystem also serviced other work,
including trace analysis during Round 40.

| Package | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode | Gate |
|---|---:|---:|---:|---:|---:|---|
| ep4r40 | 29.39 → 30.49 | 641.54 → 633.16 | 27.10 → 28.11 | 545.21 → 537.99 | 26.82 → 27.67 | Fail |
| ep4r46 | 65.46 → 65.96 | 1,424.38 → 1,625.14 | 62.28 → 62.72 | 1,305.02 → 1,464.00 | 62.12 → 61.91 | Fail |

| Package | Boot seconds | First request seconds | Boot peak host KiB | Compiled kernels |
|---|---:|---:|---:|---:|
| ep4r40 | 6.369 → 6.363 | 99.2 → 87.8 | 809,666 → 838,094 | 1,508 → 1,508 |
| ep4r46 | 7.737 → 7.425 | 103.5 → 86.2 | 962,846 → 975,770 | 2,131 → 2,132 |

All eight request digests and token and cache counts matched between
arms on both packages. Round 46 cold prefill improved by 14.09%. Cold
decode improved by 0.77%, with overlapping ranges of 64.87–66.05 and
65.84–66.07 tok/s. The 0.34% prefix-decode loss fails the strict
comparison. Across the three combined Round 46 deployment experiments,
cold prefill consistently gained about 14% while prefix decode changed
by −0.04%, +0.08% and −0.34%. Only the middle comparison passed all five
rate checks. No run reached 400 decode or 4,000 prefill tok/s.

## Compiler checkpoints on 2026-12-30

Checkpoints of the served model, taken about every five commits so that a
change which the fixtures cannot see is caught by the full graph. The first
one found two defects in the fusion path that no fixture had reached. The
contraction recognizer aborted the compiler when it met a loop that carries
several values and updates one of them by an add that does not accumulate
its carry (`6facb138fa`). The cache that shares fusion products across a
session's command plans held sixty-four slots and probed a full table
forever for an absent key, so once a rank's plans had kept sixty-four
distinct products the server compared keys on every worker for the rest of
the request and the request never completed (`cce848a26b`). After both
fixes the four-rank first request in `both` mode takes 62.8 s, against
64.4 s with fusion off. A request must reach all four ranks: one sent to a
single rank waits in the collective for the other three, by design.

The checkpoint below is the `ep4r46` package on the compiler at
`cce848a26b`, one A–B–B–A block with two fresh servers per arm, fusion
`off` against `both`, no collective placement, and the C1 probe. The gate
rechecked every input identity and every output digest. Each arm compiled
as before: 2,153 kernels with fusion off and 2,132 with `both`.

| Arm | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| A | off | 62.39 → 64.22 (63.31) | 1392.83 → 1425.81 (1409.32) | 59.79 → 61.52 (60.65) | 1269.71 → 1309.02 (1289.36) | 58.62 → 61.16 (59.89) |
| B | both | 63.40 → 64.66 (64.03) | 1395.54 → 1409.09 (1402.32) | 60.48 → 61.51 (61.00) | 1275.97 → 1288.72 (1282.34) | 59.72 → 61.17 (60.45) |

Tok/s over a request; each cell gives the lower run, the higher run and
the median of the two. The strict five-rate comparison of `both` against `off`
does not pass: prefill ratios of 0.995 and
0.995 with the decode ratios between
1.006 and 1.011. No run
reached 400 decode or 4,000 prefill tok/s; the best arm medians are
16% of the decode
target and 35% of the prefill target.
Against the recorded `latest-compiler` runs of 2026-12-28, also `both`
without placement, cold prefill matches at 1,393–1,426 against
1,399–1,413 tok/s, and the cold decode medians are 2–3% lower than the
recorded 64.8–65.7. One block does not attribute that: the second run of
each arm was the slower one, at a 73–75 °C peak. Later checkpoints decide
whether it is drift or noise.

The [run table](results/2026-12-30-checkpoint-cce848a26b.csv) and the
[gate report](results/2026-12-30-checkpoint-cce848a26b.json) carry the
per-run rates, kernel counts, boot and first-request times and digests.

### Checkpoint `3b007ee925`

Five commits after the first checkpoint, which declare an external kernel
(`kernel.extern`, a definition whose body is a code object's kernel), project
it at its launch site, give it one class and its definition as its product,
and bind its request to the code object in the runtime. None of the
production kernels is an external kernel, so the served rates were not
expected to move, and did not: every arm median is within 0.1 tok/s of the
first checkpoint on all five rates.

| Arm | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| A | off | 63.25 | 1409.2 | 60.68 | 1290.4 | 60.29 |
| B | both | 63.85 | 1403.6 | 60.95 | 1283.3 | 60.45 |

Arm medians, tok/s over a request. The boot and first-request times of the
`both` runs in this block (39.6 s and 80–126 s against 23.9 s and 60–111 s
with fusion off) are not comparable with the first checkpoint: compiler
builds ran on the host during the block. The rates were measured after each
server had finished compiling. No run reached the targets.

The [run table](results/2026-12-30-checkpoint-3b007ee925.csv) and the
[gate report](results/2026-12-30-checkpoint-3b007ee925.json) carry the
per-run rates and digests.

### Checkpoint `7ad1cc03c5`

Three commits later the command-program format carries each entry's declared
launch facts (version 4). Entries of Loom's own kernels declare nothing, so
no served dispatch was expected to change, and none did beyond noise: both
arms compiled their usual kernels and every output digest matched.

| Arm | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| A | off | 62.99 | 1398.2 | 60.29 | 1280.4 | 59.77 |
| B | both | 64.58 | 1407.3 | 61.48 | 1287.5 | 61.01 |

Arm medians, tok/s over a request. Every rate of the `both` arm exceeds the
`off` arm for the first time in these checkpoints (ratios 1.006 to 1.025), so the strict five-rate comparison passes; one block cannot say whether that holds. The `both` runs booted in 39.6 s and compiled their first request in 55 s, where the `off` runs took 24 s and 58–120 s. No run reached the targets (16% of the decode and 35% of the prefill target at the best arm medians).

The [run table](results/2026-12-30-checkpoint-7ad1cc03c5.csv) and the
[gate report](results/2026-12-30-checkpoint-7ad1cc03c5.json) carry the
per-run rates and digests.

### Checkpoint `a707ce3e71`

One commit later a served package declares its code objects and the serving
catalog opens them as it is built. The package `ep4r46` declares none, so
no served dispatch was expected to change, and none did beyond noise: both
arms compiled their usual kernels and every output digest matched.

| Arm | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| A | off | 63.57 | 1420.5 | 60.52 | 1300.9 | 59.96 |
| B | both | 65.05 | 1420.6 | 62.21 | 1300.3 | 61.56 |

Arm medians, tok/s over a request. Every rate is at or above the previous
checkpoint within noise. The strict five-rate comparison fails on one:
shared-prefix prefill of the `both` arm is 1300.3 against 1300.9, a deficit
of 0.05%, where the previous block's runs of that rate spread over 2.6%
(1264 to 1297 tok/s); one block cannot resolve it. The `both` arm booted in
40.0 s and compiled its first request in 55 s, where the `off` arm took 24 s
and 84 s. No run reached the targets (16% of the decode and 36% of the
prefill target at the best arm medians).

The [run table](results/2026-12-30-checkpoint-a707ce3e71.csv) and the
[gate report](results/2026-12-30-checkpoint-a707ce3e71.json) carry the
per-run rates and digests.

### Checkpoint `d6f45051e6`

Four commits later — the Python verifier's parent rule, the command-program
goldens, the fork's first registered provider and the reference-launch
mechanism — the served package still declares no template family, so no
served dispatch was expected to change, and none did beyond noise: both
arms compiled their usual kernels (2,153 and 2,132) and every output digest
matched. The one-block medians are the best of the four checkpoints so far.

| Arm | Mode | Cold decode | Cold prefill | Warm decode | Prefix prefill | Prefix decode |
|---|---|---:|---:|---:|---:|---:|
| A | off | 64.82 | 1431.1 | 62.00 | 1313.5 | 61.68 |
| B | both | 66.01 | 1436.9 | 63.11 | 1317.6 | 62.52 |

Arm medians, tok/s over a request. Every rate is above the previous
checkpoint, and every rate of the `both` arm exceeds the `off` arm
(ratios 1.0031 to 1.0184), so the strict
five-rate comparison passes; one block cannot say the gap is real. The
`both` arm booted in 39.6 s and compiled its
first request in 97 s, where the `off`
arm took 24 s and 104 s.
No run reached the targets (17% of the decode and
36% of the prefill target at the best arm
medians).

The [run table](results/2026-12-30-checkpoint-d6f45051e6.csv) and the
[gate report](results/2026-12-30-checkpoint-d6f45051e6.json) carry the
per-run rates and digests.

### Arm B kernel profile

A gfx908 dispatch profile of the `ep4r46` arm B server
(`--launch_fusion=both`, no collective placement) was captured on the
compiler at `d6f45051e6`. The profiling build added only
`-DIREE_HAL_AMD_GPU_PROFILE_CAPACITY=65536` to `profile.c`; the server ran
with `--device_profiling_mode=queue-events,dispatch-events,executable-metadata`.
One four-rank request stream sent a warm-up prompt, a 512-token prompt, a
3,207-token prompt and a 512-token prompt with 16 decode tokens. The first
request is excluded: its prefill waited 6.2 s on average in
`allreduce_large` while ranks finished lazy loading (61 ms to 9.7 s across
ranks). The steady part has eight 512-token prefill chunks and 18 decode
steps per rank; all four ranks returned identical answers. The
[geometry table](results/2026-12-30-arm-b-profile.csv) has all 412
entry/geometry rows over decode, the 512-token chunk and the 135-token tail.
Entries below sum all geometries and average over rank submissions.

| Decode entry | Calls | Mean total | Share |
|---|---:|---:|---:|
| `llm.collective.allreduce` | 68 | 1.318 ms | 10.6% |
| `llm.portable.gemv_q8_0_staged` | 76 | 1.208 ms | 9.7% |
| `llm.portable.gemv_q8_0_tiled` | 64 | 0.908 ms | 7.3% |
| `llm.portable.experts.grouped_mxfp4_gemv_wave64` | 56 | 0.805 ms | 6.5% |
| `llm.mistral5.gdp.convolution_tiled` | 96 | 0.582 ms | 4.7% |
| `__launch_fusion_kernel_0` | 32 | 0.570 ms | 4.6% |
| `llm.experts.prepare_relu2_half_large` | 28 | 0.530 ms | 4.3% |
| `llm.mistral5.wide_row` | 85 | 0.479 ms | 3.8% |

Decode has no dominant entry. Its 1,226 dispatches per step (103 entries)
are strictly serial: 12.470 ms busy in a 13.350 ms span, 0.882 ms idle and
zero overlap. The mean call takes 10.17 µs, the median 6.56 µs; 70.0% of
dispatches finish within 10 µs (41.1% of the time) and 90.9% within 20 µs
(70.9% of the time). By group, Q8 projections and the head take 3.59 ms
(28.8%, 273 calls), Mistral5 attention and recurrence 3.27 ms (26.3%, 445),
experts, routing and FFN 3.11 ms (24.9%, 312), collectives 1.34 ms (10.7%,
70), the fused kernels 0.87 ms (7.0%, 64) and launch-count setup 0.28 ms
(2.3%, 60). The checkpoint's 66.01 tok/s is 15.1 ms per token against this
profile's 13.35 ms device span; the profile cannot attribute the remaining
1.8 ms. Decode is limited by many small serial dispatches, not by one
kernel: no entry reaches 11% and any one of the three large groups exceeds
the 2.5 ms budget.

| Prefill entry | Calls | Mean total | Share |
|---|---:|---:|---:|
| `llm.collective.allreduce_large` | 188 | 136.092 ms | 39.0% |
| `llm.portable.experts.grouped_mxfp4_mma_wave64_rows16` | 56 | 55.342 ms | 15.9% |
| `llm.mistral5.gdp.recurrent_chunk` | 32 | 35.404 ms | 10.2% |
| `llm.portable.mma.macro64` | 136 | 24.776 ms | 7.1% |
| `llm.routing.probability_topk_wide_batch6` | 28 | 15.218 ms | 4.4% |
| `mistral5.sparse_qk4` | 128 | 13.088 ms | 3.8% |
| `llm.portable.mma.macro64_split` | 164 | 10.833 ms | 3.1% |
| `llm.portable.mma.macro64_q8s` | 28 | 9.743 ms | 2.8% |

Prefill has a dominant entry. `allreduce_large` takes 136.092 ms of
348.597 ms of dispatch time (39.0%) over 188 calls at 724 µs mean, 700 µs
median and 972 µs p95. The four rank totals are 132.1 to 139.3 ms while
non-collective work is 209.7 to 216.1 ms, so its duration is a symmetric
lockstep cost rather than one slow rank. The 512-token chunk spans
350.03 ms with 1.43 ms idle and no overlap. Grouped MXFP4 expert matrix
multiply takes 55.342 ms (15.9%) and chunked recurrence 35.404 ms (10.2%);
the dense `mma.macro*` family sums to 46.136 ms (13.2%). Across the six
512-token chunks of the 3,207-token prompt, large all-reduce stays at 136.9
to 140.7 ms, grouped MXFP4 plus `mma.macro64*` at 99.0 to 101.5 ms, and
sparse attention grows from 13.8 to 54.6 ms as context grows. The 135-token
tail chunk (2,062 dispatches, 169.68 ms) has 66.42 ms (39.1%) in large
all-reduce and 26.42 ms (15.6%) in grouped MXFP4. The collective is the
largest entry at every chunk length; the later chunks of the long prompt
grow almost entirely through sparse attention (+40.8 ms).

A companion capture of the same server with
`--collective_control_bytes=131072 --collective_slots=2`
([geometry table](results/2026-12-30-arm-b-placement-profile.csv)) lowers
the median `allreduce_large` call from 700.2 µs to 164.0 µs. Every rank's
median is 161.8 to 165.0 µs, against 694.1 to 705.3 µs without placement,
and mean total all-reduce is 50.955 ms (292.145 ms chunk busy). That
capture's other leading entries were 11 to 19% slower, however, for example
grouped MXFP4 64.734 against 55.342 ms and recurrence 39.461 against
35.404 ms. One rank also did 261.0 ms of non-collective work against 232.1
to 236.0 ms on the others; the other three then wait in the collective,
which is why their mean exceeds the slow rank's 31.4 ms. A single
un-interleaved capture cannot attribute the total delta because the other
entries moved. The paired A-B-B-A profiles below reproduce the collective
drop and show that the other entries' slowdown is systematic.

### Peer placement measurement

One A-B-B-A served block on the same `ep4r46` package and server
(sha256 `e50177b3cefe`, the `d6f45051e6` compiler) compared
`--launch_fusion=both` with coherent collective storage (A: control bytes
0, slots 0) against peer placement (B: `--collective_control_bytes=131072
--collective_slots=2`). Both arms compiled 2,132 kernels and returned
matching known-answer and probe digests. The
[run table](results/2026-12-30-placement-d6f45051e6.csv),
[gate report](results/2026-12-30-placement-d6f45051e6.json) and
[placement selection](results/2026-12-30-placement-selection-d6f45051e6.json)
carry the evidence. Each cell is the median of the two runs per arm.

| Metric | A coherent | B placed | B/A |
|---|---:|---:|---:|
| Cold decode (tok/s) | 65.61 | 65.87 | 1.0039 |
| Cold prefill (tok/s) | 1,401.45 | 1,623.21 | 1.1582 |
| Warm decode (tok/s) | 62.75 | 62.69 | 0.9991 |
| Shared-prefix prefill (tok/s) | 1,287.86 | 1,464.22 | 1.1369 |
| Shared-prefix decode (tok/s) | 62.52 | 62.01 | 0.9918 |

The cold prefill run ranges do not overlap (A 1,394.5 to 1,408.4, B
1,620.8 to 1,625.6); cold prefill improves 15.8% and shared-prefix prefill
13.7%. The strict gate fails on warm decode (0.09%) and shared-prefix
decode (0.82%). The placement selector scores the layout 1.0703 and
rejects it because every rate must pass in the block, retaining coherent
storage. Across the four runs, sample peak temperature rose from 56 to
63 °C and median core frequency fell from 1,147 to 1,087 MHz. In phases
matched to probe requests, B's prefill phases ran at lower mean core
frequency (cold 981 against 1,032 MHz, shared-prefix 915 against
1,005 MHz) with slightly higher mean power (cold 99.7 against 95.4 W)
against the 105 W cap. No run reached the targets: the best arm medians
are 16.5% of 400 decode tok/s and 40.6% of 4,000 prefill tok/s.

A subsequent single-pass `AB` run on the same binary and flags
([run table](results/2026-12-30-placement-single-d6f45051e6.csv),
[gate report](results/2026-12-30-placement-single-d6f45051e6.json)) returned
identical known-answer and probe digests. Cold prefill rose from 1,406.3 to
1,628.2 tok/s (+15.8%) and shared-prefix prefill from 1,295.5 to 1,468.6
(+13.4%), while all three decode rates fell (65.97 to 65.61, 63.14 to 62.81,
62.46 to 62.34 tok/s; ratios 0.9945, 0.9946, 0.9982). The strict gate again
rejected the layout. Decode and prefill share one allocation-lifetime arena,
so phase-selective placement is not available without a runtime switch;
placement remains an explicit opt-in rather than a qualified blanket
default.

The paired kernel profiles ran the profiling build in A-B-B-A order
(`a1`, `b1`, `b2`, `a2`) with the same workload as the single captures
(eight 512-token prefill chunks, 18 decode steps per rank, identical
answer digests; 2,132 kernels). The
[profile summary](results/2026-12-30-placement-profiles.csv) has each
capture; the two-capture averages are:

| Metric | A coherent | B placed | Change |
|---|---:|---:|---:|
| Decode busy (1,226 dispatches) | 12.603 ms | 12.649 ms | +0.4% |
| Decode all-reduce (68 calls) | 1.388 ms | 1.454 ms | +4.8% |
| Decode all-reduce median call | 16.1 µs | 16.4 µs | +1.9% |
| 512-token prefill busy (2,518 dispatches) | 347.423 ms | 299.106 ms | −13.9% |
| Large all-reduce (188 calls) | 130.154 ms | 52.590 ms | −59.6% |
| Large all-reduce median call | 667.0 µs | 162.3 µs | −75.7% |
| Non-collective prefill entries | 217.268 ms | 246.516 ms | +13.5% |
| 135-token tail busy (2,062 dispatches) | 168.982 ms | 149.348 ms | −11.6% |

The non-collective slowdown reproduces in both B captures and neither A
capture despite the ABBA order: grouped MXFP4 MMA and `mma.macro64` both
rose 16.8%, routing top-k 16.8%, chunked recurrence 6.8%, and tail compute
11 to 15%. The compute kernels and code objects did not change; the
clock samples and the 105 W cap point to power-limited clock behavior
under the shifted collective/compute mix. It also explains the served
numbers: six 512-token chunks save about 0.50 s of collective time, while
the measured cold prompt falls 0.32 s; the remaining ~0.18 s matches the
13.5% slower non-collective portion. Placement also widens the
non-collective spread across the four rank streams from about 6 ms to
30 ms; the three faster streams then wait in the collective (their
per-stream all-reduce is 57 to 63 ms against 31 ms on the slow stream).
After placement, prefill dispatch time is 31.7% experts/routing/FFN,
28.5% Mistral5 attention/recurrence, 19.8% dense MMA/projection and 17.7%
collectives; decode remains 28.4% Q8 projections and head, 26.1%
Mistral5 attention/recurrence, 24.4% experts/routing/FFN, 11.7%
collectives and 7.2% fused kernels. Placement removes most of the
large-collective cost but not the target gap.

### Phase-selective placement qualification

Because prefill and decode share one allocation lifetime, the runtime now has
an explicit `--collective_phase_select` option (`phase_select` in
`served_experiment`) that allocates a second coherent arena for single-token
decode stages and binds `loom_collective_decode_base` from `prepare.loom`.
Prefill and shape-bucket stages continue to use the placed arena. The strict
gate is unchanged.

The package `ep4r46p` combines the exact `ep4r46` numerics with the
two-phase `prepare.loom`. A single-pass A/B comparison on the same server
binary (sha256 `cb0f4ac3...`) first settled every GPU below 48 °C before each
arm (`--settle-temperature-c 48`). The [run table](results/2026-12-31-phase-select-ep4r46p.csv)
and [gate report](results/2026-12-31-phase-select-ep4r46p.json) record the
result. A was coherent (`control_bytes=0`, `slots=0`); B used
`--collective_control_bytes=131072 --collective_slots=2 --collective_phase_select`.

| Metric | A coherent | B phase-select | B/A |
|---|---:|---:|---:|
| Cold decode (tok/s) | 66.796 | 66.644 | 0.9977 |
| Cold prefill (tok/s) | 1,421.03 | 1,644.48 | 1.1572 |
| Warm decode (tok/s) | 63.679 | 63.554 | 0.9980 |
| Shared-prefix prefill (tok/s) | 1,305.50 | 1,479.34 | 1.1332 |
| Shared-prefix decode (tok/s) | 63.519 | 61.867 | 0.9740 |

All output digests matched. The prefill gains survived the thermal reset,
but three decode measures fell, including shared-prefix decode by 2.6%, so
the **unchanged strict gate rejected phase-selective placement**. Rank
telemetry over the matched request phases shows the placed prefill phases
running at lower core clocks (rank 0 834 to 927 MHz) than coherent (972 to
1,023 MHz); in the shared-prefix request the post-prefill decode step in B
inherits that clock deficit. `rank_telemetry.analyze` now also emits a
per-phase `balance` summary with clock ratio, power spread, peak power
fraction, slowest/hottest/highest-power rank and each rank's PCIe path; the
CPU test `//tools/mi100:rank_telemetry_test` covers the mapping. No automatic
runtime clock/power topology balancing is enabled: the measurable
clock-power coupling above makes a placed default fail the strict gate, so
phase selection remains opt-in; the 2027-01-01 AITER all-reduce fix later
changed the server default to a 2,097,152-byte control prefix and
2,097,152-byte payload stripes, with zero control and stripe bytes restoring
the fully coherent arena. The `--settle-temperature-c` option is retained for
reproducible thermal starts.

### Rank clock/power topology balancing (opt-in, rejected)

The runtime accepts `--collective_owner_ordinal=N` to place the first payload
stripe (and the single owner when `--collective_stripe_bytes=0`) on a chosen
group device rather than ordinal zero. `rank_telemetry.plan_owner` chooses
that ordinal from active-phase measurements: highest mean core clock first,
then lower mean power fraction, a PCIe root complex shared by fewer ranks,
temperature and rank order; `rank_telemetry_test` covers the mapping from
model rank to group device ordinal and the tie breaks. `served_experiment`
and `served_gate` record `owner_ordinal` in their manifests and placement
flags.

Two thermally settled single-pass `AB` gates on `ep4loop` compared the
default owner (0) with a telemetry-selected owner while both arms used
`--collective_control_bytes=131072 --collective_slots=2`. The first policy
chose the lowest power-pressure rank (owner 3); it produced the slowest
device in six of seven active phases as the owner picked up peer traffic,
and every metric regressed (ratios 0.9871/0.9939/0.9959/0.9944/0.9933;
[record](results/2026-12-31-rank-owner-lowest-power-ep4loop.json)). The
revised highest-clock policy chose owner 2; it matched all digests and
improved four metrics (1.0026/1.0120/1.0048/1.0166) but the unchanged strict
gate rejected it on shared-prefix decode (0.9912;
[table](results/2026-12-31-rank-owner-balance-ep4loop.csv),
[report](results/2026-12-31-rank-owner-balance-ep4loop.json)). Owner-device
memory/power contention is therefore measured but not removed, so owner
selection remains opt-in and owner 0 remains the default owner.

### Whole-region launch scheduling (opt-in, rejected)

`--launch_fusion=region` replaces the three-launch candidate scan in the
command-plan realization with a complete transparent-region scan. For each
launch it evaluates successive endpoints while every intervening launch is
proven independent of the moving producer, and a weighted interval solver
chooses non-overlapping pairs by expected savings across the region. The
existing adjacency-window planner remains the default and is unchanged. The
option is a scheduling change only: no kernel math changes.

A thermally settled single-pass `AB` gate on `ep4loop` compared
`--launch_fusion=both` (A) with `--launch_fusion=region` (B) using the same
server binary and package. All output digests matched bitwise, and the
compilation reports show region mode reused two additional generated fusion
products (entries 1,553 -> 1,555; reused kernels 1,500 -> 1,502), so the
whole-region planner was active. Every measured throughput metric fell
(ratios 0.9899 decode, 0.9967 prefill, 0.9876 warmed decode, 0.9965
shared-prefix prefill, 0.9841 shared-prefix decode), so the unchanged strict
gate rejected it. The [run table](results/2027-01-01-region-schedule-ep4loop.csv)
and [gate report](results/2027-01-01-region-schedule-ep4loop.json) record the
measurement. Persistent GPU execution and the full region DAG/lifetime planner
remain open; the concrete persistent-decode interface and residency gaps are
documented in the Phase 17 section of
[the remaining-work checklist](../../docs/mi100-compiler-remaining-work.md#phase-17-whole-region-execution-planning).

### Bitwise-qualified GFX908 package at f786bfa

A rebuilt package (`ep4exact`) combined the exact Round 47 improvements that
preserve every served output digest with the earlier compiler baseline while
excluding three changes that changed generated tokens (the eight-token
cluster router, fused QKV decode projections, and the MXFP4 outlier-column
rescue). The accepted tree is commit `f786bfa` of the Loom model source:
collective barrier/grid rewrite (`0746657`), Q8 small-batch staging
(`acce8a6`), fused GDP convolution/decay with a dispatch selector that does
not read buffer state in the command body (`7041c26`), and the fused relu2
provider. The fused GDP selector uses the compile-time token count so the
runtime `spans == 1` guard never enters the portable command schedule; the
decay workgroup is restricted to span zero inside the kernel.

A single-pass A/B (`AB`, one run per arm, both arms settled below 48 °C)
compared `ep4r46` with `ep4exact` on the same server binary (sha256
`cb0f4ac3...`) and coherent collective storage. The
[run table](results/2026-12-31-exact-ab.csv) and
[report](results/2026-12-31-exact-ab.json) record all five metrics and
bitwise digests. The strict gate passed with no threshold change:

| Metric | ep4r46 | ep4exact | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 65.754 | 67.664 | 1.0291 |
| Cold prefill (tok/s) | 1,425.24 | 1,547.40 | 1.0857 |
| Warm decode (tok/s) | 62.607 | 64.560 | 1.0312 |
| Shared-prefix prefill (tok/s) | 1,309.11 | 1,404.73 | 1.0730 |
| Shared-prefix decode (tok/s) | 62.213 | 64.138 | 1.0309 |

All known-answer and probe digests matched bitwise. A fresh kernel profile of
`ep4exact` at `f786bfa` (captured with the profiling server over coherent
storage and `--launch_fusion=both`) reduced the 512-token prefill graph from
2,518 to 2,454 dispatches and busy time from 337.900 to 316.196 ms: large
all-reduce fell from 123.121 to 99.481 ms (188 calls, median 488.6 µs), while
non-collective time stayed at 216.715 ms against 214.779 ms. Decode fell from
1,226 to 1,130 dispatches and from 12.546 to 12.110 ms busy; its 68
all-reduce calls take 1.374 ms (median 15.7 µs), and the largest remaining
entries are Q8 staged GEMV 1.173 ms, Q8 tiled GEMV 0.908 ms, grouped MXFP4
GEMV 0.834 ms, fused launch kernel 0.602 ms and wide_row 0.485 ms. The
[profile table](results/2026-12-31-best-exact-profile.csv) and
[report](results/2026-12-31-best-exact-profile.json) carry the measurement.

The three rejected improvements remain separate candidates because the
strict digest check is unchanged: the cluster router changed all generated
probe answers, fused QKV decode projections changed probe answers, and the
outlier-column rescue changed prefill answers. They can only enter a
qualified default after matching numerics or an owner-approved numerical
acceptance decision recorded through the normal gate.

### Best-configuration profile at 2ac99c7249

A fresh pair of captures profiled the two best `ep4r46` configurations at
`2ac99c7249` with `--launch_fusion=both`: coherent storage (A) and
`--collective_control_bytes=131072 --collective_slots=2` (B). The profiling
build added only `-DIREE_HAL_AMD_GPU_PROFILE_CAPACITY=65536` to `profile.c`
and hashed `815f39f9c5f8`; both captures ran the same four-rank workload as
the earlier profiles (warm-up, 512-token prefill, 3,207-token prefill and a
512-token prefix with 16 decode tokens) and returned identical answers.
The [profile table](results/2026-12-30-best-config-profile-2ac99c.csv) and
[summary](results/2026-12-30-best-config-profile-2ac99c.json) record the
run.

| Metric | A coherent | B placed | Change |
|---|---:|---:|---:|
| Decode busy (1,226 dispatches) | 12.546 ms | 12.577 ms | +0.25% |
| Decode all-reduce (68 calls) | 1.391 ms | 1.360 ms | −2.2% |
| Decode all-reduce median call | 15.5 µs | 15.8 µs | +1.9% |
| 512-token prefill busy (2,518 dispatches) | 337.900 ms | 307.771 ms | −8.9% |
| Large all-reduce (188 calls) | 123.121 ms | 58.657 ms | −52.4% |
| Large all-reduce median call | 629.9 µs | 162.2 µs | −74.3% |
| Non-collective prefill entries | 214.779 ms | 249.114 ms | +16.0% |
| 135-token tail busy (2,062 dispatches) | 164.330 ms | 146.771 ms | −10.7% |

The single A-then-B pair confirms the earlier paired direction with a
smaller net prefill gain than the A–B–B–A average (−8.9% against −13.9%
busy), so it is a directional recheck rather than a new served gate. The
placed capture again shows the critical-rank skew: rank 1 did 274.72 ms
of non-collective work against 236.37 to 243.91 ms on the other three,
then waited only 32.59 ms in the collective against 63.22 to 73.15 ms;
all four ranks totalled 307.12 to 309.52 ms. Coherent storage kept
non-collective work within 5.52 ms (212.34 to 217.86 ms) but paid
120.11 to 125.47 ms in the collective. Decode stayed balanced and nearly
unchanged at 12.55 to 12.61 ms per rank. Placement now buys prefill
through a smaller collective on one slow rank's critical path, and the
remaining rank skew is comparable to the remaining net gain.

In this capture the placed prefill (307.771 ms) is 30.8% experts, routing
and FFN, 28.0% Mistral5 attention and recurrence, 19.6% dense MMA and
19.2% collective; decode (12.577 ms) is 28.7% Q8 projections and head,
26.1% attention and recurrence, 24.7% experts, routing and FFN, 11.0%
collective, 7.2% fused kernels and 2.2% launch-count setup. The leading
prefill entries are grouped MXFP4 MMA (66.743 ms, 56 calls), large
all-reduce (58.657 ms, 188), chunked recurrence (39.294 ms, 32) and
`mma.macro64` (30.074 ms, 136); decode has no entry above 10%.

## External kernels on the device

A kernel of a code object compiled outside Loom can be declared, planned and
dispatched. `kernel.extern` names the code object and the entry within it and
carries the launch configuration of a `kernel.def` with no body; the launch
site projects it into a declaration beside a configuration function, the
kernel request has one class and the definition as its product, and the
request binds to the code object's bytes instead of compiling. This is the
path the int8-aiter kernels take, and the first piece of native-source
packaging.

The device test is
`//loom/src/loom/transforms/kernel/test:extern_execution_test_execute_amd_gpu_hardware_test`.
Its kernel is OpenCL C compiled by clang to a gfx908 code object: two
buffers and a scalar. It is compiled as the int8-aiter kernels for gfx908
are, launched with an explicit size, so the code object declares no required
workgroup size — the Triton code objects of the fork's unified attention and
QSA sparse attention carry only a maximum. A dispatch through a command
program carries workgroup counts and no size, and the driver takes the size
from that metadata and otherwise launches one lane per workgroup. The
`kernel.extern` declares the size in its configuration region, and the build
stamps it into the code object with
[`stamp_code_object.py`](stamp_code_object.py), which rewrites the AMDGPU
metadata note and moves the note segment and section to it; a kernel that
already declares a different size is refused. Through the `kernel.extern`
the stamped kernel doubles 64 rows and matches a Loom reference bitwise in
both trials on the MI100. Pointed at a missing code object, the same module
fails with the locator it could not open, resolved against the module's
directory, so the pass comes from the binding and not from a fallback.

Building the code object needs the AMDGPU device toolchain:

```bash
/tmp/r38_work/r40/gpu env LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-7.14/lib \
  bazel test --repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm \
  //loom/src/loom/transforms/kernel/test:extern_execution_test_execute_amd_gpu_hardware_test
```

Without the toolchain the code object is incompatible and the test is
skipped, as the HIP images of the HAL driver's own tests are.

A second scenario covers the fact that cannot be stamped. A Triton kernel
takes its shared memory as dynamic local storage — 4,096 bytes for the
fork's `rms_norm_g128` — and the dispatch provides it. A `kernel.extern`
declares it as `workgroup_storage_bytes(N)`, and since format version 4 a
command program carries each entry's declared workgroup size and storage in
a per-entry table that the dispatch recording passes to the HAL, as the
direct launch path already did. The scenario's kernel is HIP, compiled
without a size and stamped, and stages its row through dynamic shared
memory; declared with 1,024 bytes it matches a Loom reference bitwise in
both trials on the MI100, and with the declaration's storage removed the
same module fails that scenario alone.

### The fork's first kernel

The first kernel of the fork itself runs the same path:
`//loom/src/loom/transforms/kernel/test:extern_aiter_norm_test_execute_amd_gpu_hardware_test`.
Its code object is Triton 3.8.0's compilation of the fork's `_rms_norm_g128`
for gfx908 — FP32 input, weight and output — at `int8-aiter` revision
`c196c597f7`. [`aiter_code_object.py`](aiter_code_object.py) compiles it on
the node in an isolated Triton cache, refuses arguments other than its
recipe's — six buffers, four 32-bit scalars, the two scratch pointers Triton
appends — and writes the code object under
[`testdata/aiter`](testdata/aiter) beside a record of the revision, the
compiler, the digest and the launch facts. Two runs gave the same bytes. The
build stamps in 256×1×1, and the `kernel.extern` declares the 4,096 bytes
of shared memory the kernel takes as dynamic local storage.

The scenario applies the kernel's region family at a 4,096-wide site and
compares the result with a reference written in Loom's own arithmetic from the
fork's definition of the operation. Over eight trials of random input all 24
expectations pass on the MI100, and the tolerances were measured rather than
guessed:

| Probe | Result |
|---|---|
| Float tolerances removed | all three fail in each of 8 trials |
| Relative tolerance 1.6e-6, 32 random trials | 9 to 19 trials fail, by output |
| Relative tolerance 2e-6, 32 random trials | none fail |
| Code tolerance removed | 7 of 8 trials fail, each by one code |
| Declared storage removed | every trial fails |
| Reference wrong by one part in 127 | every trial fails |

The difference is the order of a row's reduction — Triton's tree against
the reference's sum — in the reciprocal square root, which the row and the
scales inherit. The scenario's tolerance is 2^-16, at least seven times the
largest difference measured. The device test needs no device toolchain flag:
its code object is checked in, and only the stamping runs in the build.
[`aiter_code_object_test`](aiter_code_object_test.py) ties the checked-in
bytes to their digest, the record to the bytes, and the declaration and the
stamping to the record.

### A registered kernel is fitted to a site by shape

No model names the kernel. A program applies a region family, and the kernel
registers as a provider of that family with the machinery Loom already has
for its own kernels:

```loom
template.decl @norm.rms_quant_g128(%rows: index, %width: index, %epsilon: f32, ...)
template.def<@norm.rms_quant_g128> requires [#target.subgroup.size<64>] priority(20)
    @norm_rms_quant_g128_aiter(...) where [eq(%width, 4096)] { kernel.launch @rms_norm_g128[...](...) }
command.def public target(@norm_target) @rms_norm_command() launch(...) {
  template.apply<@norm.rms_quant_g128>(%rows, %width, %epsilon, ...)
}
```

The family states the region's signature. The provider's `where` states the
width its code object was compiled for, and its `requires` the target facts it
needs, proven against the target the site's command declares. The provider's
body is the adapter that fits the family's signature to the kernel's:
contiguous row strides from the width, the row count, epsilon, the kernel's
side output and Triton's scratch as the program's transient storage, and the
grid it strides its rows by.

`extern_fit.loom-test` plans two sites, and three mutations fail it:

| Sites and providers | What each site dispatches |
|---|---|
| 4,096 wide and 2,048 wide; the kernel and a generated implementation | the kernel at 4,096 with twelve arguments; the generated one at 2,048 |
| `where` widened to 2,048 | fails: the narrow site would dispatch the kernel |
| Priorities swapped | fails: the wide site keeps the generated one |
| Target facts wave32 | fails: the wide site falls back to the generated one |
| The kernel alone, a 2,048 site | refused when planned: `all_rejected` |

On the MI100 the kernel has now run through the adoption path on both
runtimes. `extern_aiter_norm_test` applies the family in the test harness, and
`JitExternTest` applies it in the serving JIT, where selection happens as the
command program is compiled; each matches the Loom reference, and the JIT test
binds the provider's transient root as the program assigns it.

The served model does not benefit yet. Its programs launch
`@llm.mistral5.rms_rows` directly, and that region consumes no int8
quantization: the library must express the region as a family, and the fork
must provide a kernel that fits it. The selection's per-provider evidence is a
pass report, which the served compile report does not yet carry.

**A region's reference kernel.** A model's own program launches its region
kernel directly, as the served programs launch `@llm.mistral5.rms_rows`, so
the provider has to meet it there. One provider of a family is marked
`reference`: it launches the family's reference kernel, the model's
implementation. A launch of that kernel in a command program is an application
of the family with the launch's arguments. Such a launch is lifted to an
application before target selection:

- the planner keeps a family's providers linked when a reachable symbol names
  its reference kernel, and the family declaration and reference provider with
  it;
- the index materializer lifts the launch in its analysis module, so the
  query requires the origins of every provider it selects;
- the command plan lifts the launch before kernel resolution rewrites it, so
  the existing expansion pipeline chooses a fitting provider and inlines its
  body, or inlines the reference.

The reference provider is checked at module verification. A reference launches
exactly one kernel, its kernel takes the family's argument types and count, and
a family has at most one reference (`STRUCTURE/075–077`, `TYPE/024`).
`reference_launch.loom-test` covers the selection, the fallback and the
diagnostics: a site 256 wide dispatches the fork provider, a site 128 wide
dispatches the reference, a loop body lifts too, and five verify cases hold
the registration.

### Grouped MXFP4 expert provider

[`aiter_mxfp4_experts.loom`](aiter_mxfp4_experts.loom) registers the
int8-aiter gfx908 FlyDSL grouped MXFP4 expert projection as a priority-22
provider of `@llm.ffn.grouped_generic.launch_large`. It fits MXFP4 tag 39
for up and down projections (kind 5 and 0) at the model's grouped shapes
and launches the 17-argument code object with the same `ceil(N/64)` by
`floor(live/64)` grid as the Loom rows16 kernel. The code object is
`aiter_mxfp4_experts_gfx908.co` (sha256 `e6d6f285...`), built and stamped
by [`aiter_mxfp4_experts_code_object.py`](aiter_mxfp4_experts_code_object.py)
from the fork's `aiter/ops/flydsl/kernels/gfx908_mxfp4_experts.py`;
[`aiter_mxfp4_experts_code_object_test.py`](aiter_mxfp4_experts_code_object_test.py)
checks its digest and ABI record. The provider is part of the
`cooperative_wave64` model-source product at commit `57477b1e51`, so a
gfx908 package build registers it automatically.
`//loom/src/loom/transforms/kernel/test:aiter_mxfp4_experts` checks that
both model projection shapes select the external dispatch.

The fork kernel uses a 256-thread workgroup per 64-row by 64-column tile:
one weight decode per 64-K stage feeds four 16-row F16/F32 MFMA
accumulators, and out-of-window E8M0 blocks replay in exact F32 order.
Its standalone unittest coverage is
`op_tests/flydsl_tests/test_gfx908_mxfp4_experts.py` (five tests, passing
on the MI100).

A rebuilt package `ep4mxfp4` declares the code object and is selected by
the model's launch sites. A single-pass AB comparison against `ep4exact`
with the unchanged strict gate matched every output digest bitwise and
passed all five metrics:

| Metric | ep4exact | ep4mxfp4 | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 67.392 | 67.860 | 1.0069 |
| Cold prefill (tok/s) | 1,543.28 | 1,619.82 | 1.0496 |
| Warm decode (tok/s) | 64.363 | 64.632 | 1.0042 |
| Shared-prefix prefill (tok/s) | 1,361.03 | 1,474.93 | 1.0837 |
| Shared-prefix decode (tok/s) | 64.083 | 64.215 | 1.0020 |

The [run table](results/2026-12-31-mxfp4-ab.csv) and
[report](results/2026-12-31-mxfp4-ab.json) carry the record. A fresh
profile capture of `ep4mxfp4` recorded 2,240 dispatches of
`aiter_mxfp4_experts_gfx908` at workgroup size 256×1×1 totaling 1,662.86
ms across the capture and no `grouped_mxfp4_mma_wave64_rows16` dispatches;
decode still dispatches `grouped_mxfp4_gemv_wave64` 4,032 times (54.99 ms)
([profile summary](results/2026-12-31-mxfp4-profile.json)).

### Dense Q8 and decode GEMV providers

Three provider files register the int8-aiter gfx908 exact Q8_0 kernels:

- [`aiter_q8_dense.loom`](aiter_q8_dense.loom) is a priority-42 provider
  for rows 256..512 prefill sites (tag 8, K 128..16384, N>=384). It always
  stages FP32 activations to FP16 with `stage_f32_f16`, launches the
  128x128 MFMA code object as sixteen 64-lane waves, and uses the
  baseline-matching `@aiter_q8_splits` helper for split-K. The code
  objects are `aiter_q8_gemm_gfx908.co` (sha256 `cf0d5a10...`) and
  `aiter_q8_reduce_gfx908.co` (`9c3a8214...`), stamped by
  [`aiter_q8_dense_code_object.py`](aiter_q8_dense_code_object.py) from
  the fork's `aiter/ops/flydsl/kernels/gfx908_q8_dense.py` and checked by
  [`aiter_q8_dense_code_object_test.py`](aiter_q8_dense_code_object_test.py).
  The fork source carries four passing unittests in
  `op_tests/flydsl_tests/test_gfx908_q8_dense.py`.
- [`aiter_q8_k384.loom`](aiter_q8_k384.loom) is a priority-75 decode
  provider for rows=1 K=384 fallback shapes. A 256-thread workgroup owns
  sixteen columns through four 16-lane rows per wave, with padded LDS
  activation staging and exact fallback multiply/reduce order. The code
  object is `aiter_q8_k384_gfx908.co` (`ebda614f...`) with record
  `aiter_q8_k384_gfx908.json`, extractor
  [`aiter_q8_k384_code_object.py`](aiter_q8_k384_code_object.py), and two
  passing fork unittests.
- [`aiter_q8_tiled.loom`](aiter_q8_tiled.loom) is a priority-75 decode
  provider for rows=1 K in {768, 1024, 4096, 12288} and N>256. One
  256-thread workgroup owns four columns and streams 1024-element K tiles
  directly from global memory; per-thread accumulation, four-wave
  reduction and the 64-lane XOR tree match the portable tiled and
  long-staged kernels bitwise. The code object is
  `aiter_q8_tiled_gfx908.co` (`01a07365...`) with record
  `aiter_q8_tiled_gfx908.json`, extractor
  [`aiter_q8_tiled_code_object.py`](aiter_q8_tiled_code_object.py), and
  two passing fork unittests.

The three fork kernels are at `ae9bd9af3a`; the model-source fork's
`dense_composition_wave64` product at `d802b36` includes the providers, so
gfx908 package builds select them automatically. The Loom fixtures
`aiter_q8_{dense,k384,tiled}.loom-test` verify selection and
`//loom/src/loom/transforms/kernel/test:test` passes 68 tests.

A rebuilt `ep4q8` package declares `aiter_q8_gemm_gfx908.co`,
`aiter_q8_reduce_gfx908.co`, `aiter_q8_k384_gfx908.co`,
`aiter_q8_tiled_gfx908.co` and the MXFP4 expert code object. A single-pass
strict-gate AB against `ep4mxfp4` (server sha256 `cb0f4ac3...`) matched
every output digest bitwise and passed all five metrics:

| Metric | ep4mxfp4 | ep4q8 | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 68.580 | 70.703 | 1.0310 |
| Cold prefill (tok/s) | 1,618.97 | 1,669.79 | 1.0314 |
| Warm decode (tok/s) | 65.424 | 67.114 | 1.0258 |
| Shared-prefix prefill (tok/s) | 1,474.45 | 1,525.69 | 1.0347 |
| Shared-prefix decode (tok/s) | 64.962 | 66.924 | 1.0302 |

The [run table](results/2026-12-31-q8-dense-ab.csv) and
[report](results/2026-12-31-q8-dense-ab.json) carry the record. In a fresh
profile capture (server sha `815f39f9c5f8`, job digests unchanged), Q8
decode GEMV per-step profile time moved from 0.348 ms
`gemv_q8_0` + 0.899 ms `gemv_q8_0_tiled` + 0.392 ms
`gemv_q8_0_longstaged` to 0.173 ms `aiter_q8_k384_gfx908` + 1.067 ms
`aiter_q8_tiled_gfx908`; prefill `aiter_q8_gemm_gfx908` ran 10,944 times
(1,284.14 ms summed) and `aiter_q8_reduce_gfx908` 5,296 times
(44.29 ms) ([profile summary](results/2026-12-31-q8-dense-profile.json)).

### The served package declares its code objects

The serving JIT binds an external kernel through the package it is given. A
deployment document lists the package's code objects in
`definition.code_objects` beside `sources`; a card's providers list theirs as
`data`. The catalog opens each as it is built, so one that is missing or empty
fails the model before the first request. A request binds only a declared code
object, from the bytes read then, and those bytes join the compilation
generation's identity: a replaced code object is compiled again rather than
served from a cache of the old one.

The package declares them, and the catalog does not read its modules to learn
which they name, because the served `model.loombc` holds ops of dialects a JIT
context does not register, `llm` and `mistral5`, in functions it never
materializes; a full deserialization of that module fails on its 146th op.

The path runs on the MI100.
`//loom/src/loom/tooling/target/amdgpu/serve:jit_test` builds a catalog over
a package that declares its code object, binds the fork's `rms_norm_g128`
through it, dispatches it with eight bindings and matches a reference in
double precision on every element: floats within 2^-16 relative, codes within
one. A module naming a code object the package does not declare is refused at
its binding, naming the kernel, and a declared code object the package does
not carry fails the catalog as it is built. The host-only
`//loom/src/loom/runtime/program:source_index_test` shows the declared bytes
joining the identity and a missing or empty one failing the index;
`served_experiment.input_hashes` hashes declared code objects as it hashes a
package's programs. No served model names an external kernel directly:
`ep4r46` declares none, while `ep4mxfp4` declares the grouped MXFP4 code
object selected by its provider.

### AITER custom all-reduce providers

[`aiter_collective.loom`](aiter_collective.loom) registers the int8-aiter
TP4 all-reduce protocol as providers of the `@collective.allreduce_small`
and `@collective.allreduce_large` families. A direct model launch of the
reference kernels is lifted to the family; the AITER provider fits when the
world is four, the element count is a multiple of four and the arena is at
least 16 MiB. The reference provider remains the fallback. It declares no
target requirement because the served `model.loombc` command roots are
target-free; the package's code objects are gfx908 objects.

[`aiter_allreduce_gfx908.hip`](aiter_allreduce_gfx908.hip) adapts the fork's
gfx908 protocol to Loom's shared arena. The runtime appends a 64 KiB coherent
signal tail after the logical arena extent rounded to 4 KiB and zeroes the
allocated tail; both adapters put their signals after a 128-byte tail control
header. The one-stage kernel uses one 1024-lane program per rank, stages two
world-sized slots in the coherent prefix starting at 4 KiB after the reference
collectives' 256-byte control words, elects one rank-level generation barrier
per call and keeps a local-source read out of the arena. The two-stage kernel
uses 512-lane programs capped at sixteen, stages each rank's slice at
`2 MiB + rank * (arena_bytes / 8)` with partials after the slice, uses
one-shot start and release/acquire end barriers, and gathers four peer
partials with four issued loads before waiting. Both code objects carry the
packed worlds' 16-byte loads, system-scope fences where the protocol requires
release or acquire, and the fork's ascending-rank FP32 fold.
[`aiter_allreduce_code_object.py`](aiter_allreduce_code_object.py) builds and
stamps both code objects; the record and digest test are in
[`testdata/aiter`](testdata/aiter).

`//loom/src/loom/tooling/target/amdgpu/serve:aiter_allreduce_test` exercises
the selected external kernels on four GPUs for 3,072 elements (one-stage),
393,216 elements (two-stage) and a single 1,572,864-element 512-row dense
reduction in the 64 MiB arena. It uses one device-local pool per rank like
serving, runs placed, coherent and 2 MiB-striped arenas, replays recorded
commands repeatedly, mixes the two launch sizes and combines an external
dispatch with a generated kernel in one command. Final host-batched timings
for 3,072 elements are 28.0996 µs placed, 27.1521 µs coherent and 27.5347 µs
striped; for 393,216 elements they are 182.557 µs placed, 572.021 µs coherent
and 79.8591 µs striped; the 64 MiB full chunk is 642.111 µs. They include
host queueing for the small shape and are not kernel-only measurements
([`results/2027-01-01-aiter-allreduce-grid-striped-harness.json`](results/2027-01-01-aiter-allreduce-grid-striped-harness.json)).

A served package copy `ep4r46a` (64 MiB arena, provider source and the two
code objects) was compared with `ep4r46` under the same placement flags and
server binary in a single-pass A/B run. Both arms passed the known-answer
check with the same digest. The strict gate rejected the provider on every
metric (ratios 0.9641, 0.9631, 0.9635, 0.9648, 0.9749; see the
[run table](results/2026-12-30-aiter64-ab.csv) and
[report](results/2026-12-30-aiter64-ab.json)); the B arm started 7 °C hotter,
so the order contributes to the absolute loss, but no metric improved. The
64 MiB arena removes the four-way chunking: the prefill submission loses 120
dispatches and 120 collective calls (188 to 68) as recorded in the
[dispatch structure](results/2026-12-30-aiter64-dispatch-structure.json).
The provider remained opt-in after that earlier 64 MiB run.

The provider is not compiled into `model.loombc`; a served package must list
`aiter_collective.loom` in `definition.sources` and declare both all-reduce
code objects. Without that, the model compiles with the Loom reference
kernels, which is why the earlier `ep4fl` profile still showed
`llm.collective.allreduce_large` and `llm.collective.allreduce`. Adding the
provider source and both code objects to `ep4flar` selects
`aiter_allreduce_2stage_f32_w4` for prefill (160 calls, 76.705 ms total,
479.41 µs mean in the 2,526-dispatch graph) and
`aiter_allreduce_1stage_f32_w4` for decode (40 calls, 1.008 ms total,
25.21 µs mean in the 1,126-dispatch graph); the profile record is
[`results/2027-01-01-fused-latent-aiter-allreduce-profile.json`](results/2027-01-01-fused-latent-aiter-allreduce-profile.json).
A strict single-pass AB of `ep4loop` against `ep4loopar` (AITER all-reduce
alone, 16 MiB arena) matched every output digest bitwise but absolute
throughput was lower on all five metrics: `w5_decode_tok_s` 71.5029 to
70.1713 tok/s, `w5_prefill_tok_s` 1710.9827 to 1705.5843 tok/s,
`w1_warmed_decode_tok_s` 68.2128 to 66.9740 tok/s,
`shared_prefix_prefill_tok_s` 1553.8572 to 1551.4536 tok/s, and
`shared_prefix_decode_tok_s` 67.3184 to 66.2368 tok/s
([`results/2027-01-01-aiter-allreduce-ep4loop.json`](results/2027-01-01-aiter-allreduce-ep4loop.json)).
That earlier coherent-arena run rejected the provider and kept it opt-in.

**Diagnosis and fix (2027-01-01).** Four adapter and harness faults produced
the large AITER call times. The provider launched two-stage with only two
programs of 512 lanes (1,024 threads per rank) while the fork and vLLM
reference launch up to sixteen programs of 512 lanes (8,192 threads per rank);
the same family capped one-stage at one 1024-lane program and the old fixture
expected those grids. The payload layout placed all ranks in fixed offsets of
one owner or coherent arena instead of one 2 MiB stripe per rank. The server
default kept the whole arena coherent, and the harness had forced
`coherent_system_atomics` on one shared pool for all ranks, making the test
inputs and outputs uncached and remote. The adapter also issued peer loads
one pair at a time instead of four together.

The corrected provider computes `min(16, ceil(packs / 512))` programs for
two-stage, uses one 1024-lane program per rank for one-stage, places one
two-stage slice and its partials in each rank's 2 MiB stripe, stages
one-stage's two slots in the coherent prefix with a rank-level generation
barrier, and issues all four peer loads before waiting. The server now
defaults to a 2,097,152-byte control prefix and 2,097,152-byte payload stripes;
the test uses per-rank local pools and adds the striped arena. In the final
`ep4loopar` profile over the warm and 16-token decode jobs,
`aiter_allreduce_2stage_f32_w4` has 1,024 calls with a 77.28 µs median
(72.64 µs p25, 165.60 µs p75) and `aiter_allreduce_1stage_f32_w4` has 4,352
calls with an 18.40 µs median (15.36 µs p25, 24.96 µs p75, 23.30 µs mean);
the trace hash and full distribution are in
[`results/2027-01-01-aiter-allreduce-grid-striped-profile.json`](results/2027-01-01-aiter-allreduce-grid-striped-profile.json).
The prior profile recorded 479.41 µs mean for two-stage and 25.21 µs mean for
one-stage on the fused package.

A single-pass thermally settled `AB` strict gate of `ep4loop` against
`ep4loopar` under the new defaults matched every output digest bitwise and
passed all five metrics. Absolute throughput rose from `w5_decode_tok_s`
66.9580 to 69.9535 tok/s, `w5_prefill_tok_s` 1615.1276 to 1749.9372 tok/s,
`w1_warmed_decode_tok_s` 63.5274 to 66.6389 tok/s,
`shared_prefix_prefill_tok_s` 1458.6287 to 1568.1010 tok/s, and
`shared_prefix_decode_tok_s` 63.0530 to 64.8053 tok/s
([`results/2027-01-01-aiter-allreduce-striped-ep4loop.json`](results/2027-01-01-aiter-allreduce-striped-ep4loop.json),
[table](results/2027-01-01-aiter-allreduce-striped-ep4loop.csv)). The earlier coherent-arena strict gate matched digests and recorded a lower
`ep4loopar` value on all five metrics; the checked-in code objects and
provider source now select the faster kernels whenever a package declares
them.

The placed prefill capture also exposes the remaining rank/clock imbalance.
One rank took 267 ms of non-collective time against 239 to 241 ms on the
other three and therefore waited 31 ms in collective time against 59 to
63 ms; all four ranks totalled about 300 ms. With coherent storage the
non-collective spread fell to 4 ms (216 to 220 ms) but the collective total
rose from 52 to 130 ms. Two payload striping widths were tested on the
64 MiB package: 1 MiB and 8 MiB both failed the strict gate, regressing cold
prefill from 1,584 to 1,478 and 1,571 to 1,506 tok/s respectively
([1 MiB](results/2026-12-30-aiter64-stripe1m-d6f45051e6.json),
[8 MiB](results/2026-12-30-aiter64-stripe8m-d6f45051e6.json)). A third
layout that alternated the payload owner between devices on the two ring
slots also regressed all metrics (ratios 0.9972, 0.9593, 0.9941, 0.9553,
0.9827; [report](results/2026-12-30-owner-rotation-ab.json)) and was reverted.
The owner-device memory/power contention is measured, not yet removed.

### Fused all-reduce, residual, RMSNorm and INT8 g128 quantization

[`aiter_fused_collective.loom`](aiter_fused_collective.loom) registers the
`@collective.allreduce_residual_rms_int8_g128` family for four-rank FP32 rows
of 3,072 elements in groups of 128, rows 1 through 512 and a 16 MiB or larger
arena. [`aiter_fused_ar_norm_quant_gfx908.hip`](aiter_fused_ar_norm_quant_gfx908.hip)
adapts the fork's protocol and epilogue arithmetic: it stages the local
rank's input slice, reduces into per-rank partials, adds the residual,
RMSNorms with the weight and writes per-group INT8 codes with fp16 scales.
The code object uses 768-lane workgroups and 128 bytes of dynamic shared
storage; [`aiter_fused_code_object.py`](aiter_fused_code_object.py) builds and
stamps it.

On four GPUs the `aiter_fused_test` case runs rows 1, 32 and 512 twice and
checks every output against an independent float/double reference:
residual outputs within 1e-5, at most one INT8 code of difference, scale
relative error at most 4.52e-4, and mean/max per-row softmax KLD of the
dequantized normed activation from the pre-quantization activation of
4.72e-6/5.17e-6. The metrics are recorded in the
[accuracy record](results/2026-12-30-aiter-fused-accuracy.json). This
qualifies the provider numerically; the served model graph still has no
family application or INT8 activation consumer, so model-logit KLD and
end-to-end replacement remain open.

### Decode dispatch and overlap

The `d6f45051e6` baseline decode submission remains 1,226 serial dispatches
(68 all-reduce calls and 60 launch-count setup kernels among them). The
64 MiB AITER package removes 120 prefill dispatches and collective calls per
submission but leaves decode at 1,226. A single-pass same-binary comparison
of `--launch_fusion=both` against `both-overlap` on `ep4r46` with the
placement flags returned ratios 0.9918, 0.9958, 0.9911, 0.9929 and 0.9958
([gate report](results/2026-12-30-overlap-d6f45051e6.json)); the strict gate
rejected overlap on all five metrics. No qualified decode dispatch reduction
was obtained in this pass; the remaining launches are dominated by
data-dependent counts and independent GDP/attention/expert groups that the
current horizontal/vertical rules cannot merge.

### Reusable persistent command-stage workspace (opt-in, rejected)

`loom_runtime_execution_alloca_persistent` allocates from the shared
workspace pool into the execution's storage scope, and
`loom_runtime_module_options_t.reusable_workspace` lets a serialized module
keep one persistent workspace allocation instead of enqueuing an
allocation/deallocation around every command-stage execute. A stage opts in
through `loom_runtime_stage_t.reusable_workspace`; the text service marks
preparation stages with `tag == 1` (row-1 decode) and leaves prefill stages on
the transient path. The serving flag `--reuse_stage_workspace` enables the
module policy and defaults to false. The recorded command buffer and all
model math are unchanged, so the path is bitwise-preserving.

The focused GPU test
`//loom/src/loom/tooling/target/amdgpu/serve:control_test`
`PersistentWorkspaceReusesOneAllocation` passes in both recording-policy
parameterizations (first call allocates the persistent workspace, second call
reuses it and advances the work timeline by a single execute);
`//loom/src/loom/runtime/execution:workspace_test` also passes. The full GPU
`control_test` target passes.

Two thermally settled single-pass `AB` gates on `ep4loop` compared the
default transient path (A) with `--reuse_stage_workspace` (B), using the same
server binary per gate. Both matched every output digest bitwise, but both
failed the unchanged strict gate on throughput:

| Gate | Decode | Prefill | Warmed decode | Prefix prefill | Prefix decode |
|---|---:|---:|---:|---:|---:|
| all stages (`3fe6ae00`) | 0.9988 | 0.9948 | 1.0062 | 0.9965 | 1.0061 |
| decode stages (`797fd720`) | 0.9956 | 0.9944 | 0.9956 | 0.9943 | 1.0002 |

The all-stage record is
[`results/2027-01-01-reusable-workspace-all-stages.json`](results/2027-01-01-reusable-workspace-all-stages.json)
with its [run table](results/2027-01-01-reusable-workspace-all-stages.csv);
the narrowed decode-only record is
[`results/2027-01-01-reusable-decode-workspace.json`](results/2027-01-01-reusable-decode-workspace.json)
with its [run table](results/2027-01-01-reusable-decode-workspace.csv).
Because the two attempts produced mixed small decode deltas and no
repeatable gain while prefill stayed at or slightly below control, the
feature remains opt-in and the default remains the qualified transient
workspace path. The opt-in persistent decode dispatch ABI now provides
resident schedule metadata and qualified reusable exact-step multi-step decode
batches; a device-resident worker and cancellation protocol remain open (see
the next section and the Phase 17/18 checklist).

### Persistent decode dispatch ABI (opt-in, qualified)

`--persistent_decode_batch_size=N` (default 0, values 2–15) enables the
opt-in persistent decode dispatch path for packed target-only generation. The
runtime adds `loom_cmd_program_hal_command_buffer_create_repeated`, which
records one reusable command buffer from an ordered segment sequence over an
explicit local-to-composite rebindable-slot map with full visibility barriers
between segments and repetitions. `loom_runtime_jit_persistent_dispatch_create`
and `loom_runtime_persistent_dispatch_issue` expose the resulting immutable
command batch as a persistent dispatch ABI; `control_test` exercises ordered
repeated segments in one submission, reusable issue, and invalid-argument
rejection in both recording-policy parameterizations.

The model-source branch `decode-persistent` at `8d984b7` adds the four-binding
`@mistral5.decode_batch_update` stage
(`generated.mistral5_decode_batch_update`) with a resident schedule argument.
Model link allocates a 64-byte persistent device schedule packet (bound at
composite slot 6), a persistent body workspace when needed, and pre-records
one reusable batch for every exact step count 2..N. The kernel advances the
packet as `{remaining, step, active, emitted}` and clears the epoch packet on
EOS or schedule exhaustion, so shorter batches use exact-step recordings and
never execute max-step no-op tails. Batched decode bypasses the control VM
`@epoch` loop and queues one composite execute plus one 64-byte feedback
download; the host still encodes the initial epoch/plan packet. The host and
runtime implementation is at `00a6b331cb`; the full GPU
`//loom/src/loom/tooling/target/amdgpu/serve:control_test` suite passed (30
tests), and an `ep4persist` off/on known-answer smoke matched the answer digest
(`d0859630...`). A later strict gate run matched every probe digest as well.

One thermally settled single-pass `AB` gate on `ep4loop` (settle temperature
48 °C, order AB) passed the unchanged strict gate:

| Metric | ep4loop | ep4persist batch 8 | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 71.692 | 74.392 | 1.0377 |
| Cold prefill (tok/s) | 1,697.80 | 1,706.75 | 1.0053 |
| Warm decode (tok/s) | 67.826 | 70.752 | 1.0431 |
| Shared-prefix prefill (tok/s) | 1,542.04 | 1,548.71 | 1.0043 |
| Shared-prefix decode (tok/s) | 67.066 | 69.922 | 1.0426 |

The qualified record is
[`results/2027-01-01-persistent-decode-dispatch-ep4loop.json`](results/2027-01-01-persistent-decode-dispatch-ep4loop.json)
with its [run table](results/2027-01-01-persistent-decode-dispatch-ep4loop.csv).
Earlier records retain the first max-step-only implementation rejected on
partial tails (shared-prefix decode 0.6646;
[`results/2027-01-01-persistent-decode-partial-batch-ep4loop.json`](results/2027-01-01-persistent-decode-partial-batch-ep4loop.json))
and an exact-step repeat that matched digests and decode but landed 0.19%
below control on prefill
([`results/2027-01-01-persistent-decode-repeat-ep4loop.json`](results/2027-01-01-persistent-decode-repeat-ep4loop.json)).
The path remains opt-in/default-off; the device-resident worker,
device-visible launch descriptor table, and cancellation ABI remain open.

### Device-chained decode batch schedule (opt-in, rejected)

`--decode_batch_size=N` (default 0, values 2–15) lets one host invocation
chain up to `N` row-1 decode tokens on device for packed target-only
generation. The service caps the request by remaining output credit (and
disables it for drafting and `ignore_eos`); `loom_serve_text_model_t` expands
the grant and extent credit and writes the step count into the plan output
credit. The package source on `.tmp/loom` branch `decode-batch`
(`534aa1150b`) adds `@mistral5.decode_batch_update` through
`generated.mistral5_decode_batch_update`: the ordinary control `@epoch`
repeats the existing `execute_6` decode stage and runs the three-binding
`execute_3` advance stage between steps. The advance stage stores the emitted
token into token scratch, advances the packet descriptor position, disables
the packet on EOS, and compacts history into a 16-word result packet whose
slot 15 carries the emitted count. The package source advertises the advance
stage in the otherwise unused non-draft proposal slot, and the host rejects
`--decode_batch_size>=2` at load for packages that do not provide it. The
host implementation is at `6ba580b82a`; `//loom/src/loom/serve/service/text:epoch_test`
includes `DecodeBatchLimitFollowsRemainingCreditAndPolicy`, and an
`AB` known-answer smoke matched the answer digest (`d0859630...`) with both
arms on `ep4batch`.

Two thermally settled single-pass `AB` gates used the strict unchanged gate
and matched every output digest bitwise:

| Gate | Decode | Prefill | Warmed decode | Prefix prefill | Prefix decode |
|---|---:|---:|---:|---:|---:|
| same package (`ep4batch` off vs batch 8) | 1.0176 | 0.9945 | 1.0180 | 0.9953 | 1.0152 |
| `ep4loop` baseline vs `ep4batch` batch 8 | 1.0163 | 0.9975 | 1.0163 | 0.9987 | 1.0120 |

The isolation record is
[`results/2027-01-01-decode-batch-ep4batch.json`](results/2027-01-01-decode-batch-ep4batch.json)
with its [run table](results/2027-01-01-decode-batch-ep4batch.csv); the
qualified-baseline record is
[`results/2027-01-01-decode-batch-ep4loop.json`](results/2027-01-01-decode-batch-ep4loop.json)
with its [run table](results/2027-01-01-decode-batch-ep4loop.csv). Both gates
improved all three decode metrics but failed the strict gate on prefill
(0.47–0.55% and 0.13–0.25% below control respectively), so the feature
remains opt-in and default off. The steps still execute finite host-enqueued
command programs and metadata updates per token; no persistent worker,
device-visible launch descriptor table, or qualified resident decode schedule
is retained.

## Paged INT8 attention on gfx908

The [AITER source results](results/2026-12-28-attention-source.csv)
and [diagnostic results](results/2026-12-28-attention-max.csv) cover
one sequence with four KV heads, 16 or 32 query heads, dimension 128,
reversed 64-token pages and no learned sinks. Each run swept seven
lengths, one or eight causal queries and six segment counts. A host FP64
oracle reads the same BF16 queries and INT8 K/V with token-head scales
and computes softmax without requantizing probabilities. Each device
time includes query packing, partial attention and segment reduction.
The median uses 12 batches of eight calls after warmup. Invalid rows
retain their failure counts and omit latency and error estimates.

At AITER revision `c196c597f7`, 50 of 168 configurations produced
nonfinite values. All failures used at least four segments and contexts
of 65 or 76 tokens, or 77 tokens with eight queries. A new segment
with only 1–12 live tokens can leave a lane group fully masked. The
sum in `block_xor16_32(mx)` then includes the mask sentinel −1e30,
causing overflow when exponentiating a live score. The probability
scale also uses a sum of maxima.

The [diagnostic](attention_max.py) checks the input hash and writes a
separate copy using maxima at those two sites. The denominator still
uses addition. All 168 configurations produced finite, stable outputs.
Across the 118 configurations with valid results on both builds the
median ratio of original to diagnostic relative L2 error was 2.06.
Median relative L2 error over the full diagnostic sweep was 1.12%.
These approximate kernels require separate accuracy qualification.

| Context | Queries | Eight segments µs | Fastest tested segments | Fastest µs |
|---:|---:|---:|---:|---:|
| 512 | 1 | 21.191 | 8 | 21.191 |
| 512 | 8 | 22.271 | 8 | 22.271 |
| 3,240 | 1 | 72.732 | 32 | 39.591 |
| 3,240 | 8 | 74.782 | 32 | 45.741 |
| 17,501 | 1 | 393.099 | 64 | 123.083 |
| 17,501 | 8 | 396.029 | 64 | 134.193 |

These timings use 16 query heads on one MI100 with synthetic data.
The best tested split grows with context length. The sweep measures
a sibling implementation and leaves the Loom program unchanged.

```bash
out=$(mktemp -d)
k=../int8-aiter/csrc/kernels
original="$k/paged_attn_decode_int8_pthead_gfx908.hip"
python3 -m tools.mi100.attention_max "$original" "$out/max.hip"
for kind in source max; do
  src="$original"
  if [[ $kind == max ]]; then src="$out/max.hip"; fi
  hipcc -std=c++17 -O3 -ffp-contract=off -fno-strict-aliasing --offload-arch=gfx908 \
    -I"$k" tools/mi100/attention_reference.hip "$src" -o "$out/$kind"
done
# Exit 2 records nonfinite or unstable output after completing the sweep.
ROCR_VISIBLE_DEVICES=0 "$out/source" > "$out/source.csv" || test "$?" = 2
ROCR_VISIBLE_DEVICES=0 "$out/max" > "$out/max.csv"
```

## Offline attribution, counters and tuning tables

The compiler pass-report artifact now records `duration_ns`,
`arena_used_bytes`, and `arena_reserved_bytes` for every invocation.
`loom-opt --pass-report=json` writes it to stderr, and
`loom-compile --pass-report=json --pass-report-output=path` collects it from
the complete artifact pipeline, including target specialization and lowering.
Use `tools.mi100.compiler_attribution.summarize_pass_report` to aggregate time
and arena use per pass, `check_budget` to enforce compilation-time and memory
thresholds, and `summarize_instruction_mix` to combine every static and
dynamic instruction-mix field from a compile report. The compile report view
surfaces the same complete field set, with dynamic metrics prefixed to keep
them distinct from static ones. `bootstrap_confidence_interval`
provides a deterministic mean interval for repeated measurements; it is a
stability diagnostic, not a replacement for matched hardware experiments.

`//tools/mi100:compile_budget_test` runs in the CPU presubmit gate. It compiles
four gfx908 fixtures with `loom-compile` and enforces the arena ceilings with
`check_budget`. The arena ceilings are deterministic and leave about twice the
current high-water mark for intentional growth; the duration ceilings are
deliberately loose because they only need to catch runaway passes and hangs,
not machine-speed variation.

`tools.mi100.counter_gate.summarize_counters` classifies numeric
`profile_counter` payload fields by counter-name families: DRAM/HBM traffic,
cache hits and cache misses. `check_counter_budget` applies a traffic ceiling
and a minimum cache-hit rate. The target counter provider owns the payload
schema; unmatched numeric fields remain visible in `uncategorized`.

`tools.mi100.kernel_tuning` defines version 1 of a target-aware schedule
table. `extract_features` derives computational idiom, shape class, element
and quantization features from a compile report. `generate_candidates`
enumerates a bounded deterministic space over workgroup threads, vector width,
unroll factor, pipeline depth, split-K, matrix tiles, collective algorithm and
memory space. `validate_table`, `select_schedule` and `calibrate` validate
measured rows, choose the most specific entry, and retain a deterministic
wildcard fallback for unseen feature classes. `matrix_tiles` enumerates and
ranks matrix tile and split-K candidates for later target legality checks.

The compile-report `show` view now includes a launch-fusion section with
decision counts grouped by rejection reason, provider and match class and the
bytes forwarded or stores eliminated by each selected fusion. When
`dispatch_delta.py` receives `--compile-report`, its comparison also reports
`prediction` rows joining predicted savings with observed pair deltas and
prediction error.

CPU tests for these paths are part of `//tools/mi100:compiler_gate_tests`:
`compiler_attribution_test`, `counter_gate_test`, `kernel_tuning_test`,
`dispatch_delta_test` and `//loom/py/loom/reporting:reporting_test`.

### Isolating one transformation

Every pass in a target pipeline can be left out by key, which turns an A/B
comparison of one transformation into two compiler invocations.
`loom-opt --pipeline=source-low --disable_pass=cse` builds the target
pipeline without that pass and reports an error if the pipeline never runs
the key, so a misspelled name cannot silently measure the wrong thing.
`loom-run` accepts the same flag with `--pipeline=default` to compile and
execute a kernel through the default pipeline, and `loom-benchmark` and
`loom-serve` accept it for benchmarked and served kernels. Omitting a pass also removes
the `if changed` cleanup body that the pass triggered, because that body can
never run without it. List the keys a pipeline runs with
`loom-opt --list-passes`.

A key of the form `combine.<provider>` removes no pass. It leaves that
source-combine provider out of every combine pass, so `combine.view` keeps
load coalescing from running while the rest of the pass stays. The providers
are `index`, `scalar`, `scf`, `kernel`, `view` and `vector`; a name outside
that list fails the request. Patterns inside one provider stay together,
because the compiler names no finer unit.

`loom-serve` accepts the flag too. The omitted keys take part in the serving
compilation identity and in the native artifact domain key, so two servers
that omit different passes never share compiled products.

## Sparse expert reference on gfx908

The [expert measurements](results/2026-12-28-moe.csv) compare AITER
FlyDSL at `c196c597f7` with route alignment from vLLM at `6382985c47`.
Each synthetic token selects eight distinct experts from a pool of
eight or 64. Width is 2,048 and hidden size is 128, with INT8 inputs,
affine INT4 weights and groups of 128. A fused workgroup processes a
route from input through SwiGLU and down projection. The grouped path
uses two kernels with 64-row blocks and either reuses a prepared route
plan or computes the plan on each replay. Timings exclude input and
weight packing, selection of expert IDs and the final weighted sum.

Each row compares FP16 results in original route order to a host
calculation with exact integer dot products, rounded activation and
requantized hidden values. The power-of-two input and weight scales
remove ambiguity in scaling those dot products. All three strategies
matched the host in all ten cases. More general weights and scales
can introduce additional numerical differences.

| Tokens | Active experts | Live / padded routes | Fused µs | Prepared µs | Dynamic µs |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 of 64 | 8 / 512 | 94.122 | 154.324 | 172.284 |
| 16 | 58 of 64 | 128 / 3,712 | 178.704 | 267.866 | 283.887 |
| 64 | 8 of 8 | 512 / 512 | 307.067 | 172.004 | 197.485 |
| 64 | 64 of 64 | 512 / 4,096 | 542.233 | 271.367 | 300.307 |
| 512 | 8 of 8 | 4,096 / 4,096 | 2,190.453 | 309.288 | 320.848 |
| 512 | 64 of 64 | 4,096 / 6,080 | 3,471.463 | 376.029 | 385.509 |

The fused implementation won at one and 16 tokens. Grouping won at
64, 256 and 512 tokens even with dynamic alignment. Cost also depended
on how many experts were active. Each median uses 24 event batches of
four graph replays, running the strategies in forward and reverse order.
These results apply to this affine format and geometry. NemoChonk's
MXFP4 experts require their own crossover measurements.

```bash
out=$(mktemp -d)
venv="$PWD/../int8-vllm/.venv"
export PATH="/opt/rocm/bin:$venv/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm/lib:$venv/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$PWD/../int8-aiter:$PWD/../int8-vllm"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
export TRITON_CACHE_DIR="$out/triton" TORCH_EXTENSIONS_DIR="$out/torch_ext"
export TORCHINDUCTOR_CACHE_DIR="$out/inductor" VLLM_CACHE_ROOT="$out/vllm_cache"
ROCR_VISIBLE_DEVICES=0 "$venv/bin/python" -B tools/mi100/moe_reference.py "$out/moe.csv"
```

## Keeping stripe ownership stable across ring slots

The [second placement profile](results/2026-12-28-rank-stripes.csv)
compared a single peer owner with 1,572,864-byte stripes. The width
matches a 128 × 3,072 FP32 slice. This experimental build assigned
each payload page to the participating device at index
`floor((page_start - slot_start) / stripe_bytes) % device_count`,
splitting each mapping at the next stripe boundary. Each 8 MiB slot
therefore started on the same owner. The first 128 KiB of each slot
stayed coherent. This leaves the logical layout, system atomics and
generated GPU kernels unchanged.

Both arms used this build with a zero or nonzero stripe width. Each
of the four fresh servers passed the known answer and all ranks agreed
on the 521-token diagnostic. The GPU lease covered the entire comparison.
The following numbers average two captures per arm in A–B–B–A order.

| Placement | Decode span | Full prefill span | Large all-reduce | Range across ranks for large all-reduce |
|---|---:|---:|---:|---:|
| Single owner | 13.778 ms | 276.789 ms | 51.678 ms | 22.007 ms |
| Slot-relative stripes | 13.081 ms | 283.412 ms | 52.075 ms | 19.619 ms |

The smaller spread across ranks did not reduce all-reduce time. Both
striped prefill spans exceeded both controls, averaging 2.39% slower.
The two control decode spans were 14.398 and 13.158 ms. The latter
was close to the two striped observations of 13.094 and 13.067 ms.
These are profiled device spans with rank waits included. They cannot
establish a serving throughput gain. The slot-relative mapping was
removed after the experiment.

### GDN decode recurrence provider

`tools/mi100/aiter_gdp_recurrent.loom` registers the int8-aiter gfx908 GDN
decode recurrence kernel for the mistral5 short-span shape (spans 1..63,
six heads, key width 128, value width 64, three updates). The code object is
`aiter_gdp_recurrent_gfx908.co` with provenance record
`aiter_gdp_recurrent_gfx908.json`; the source is
`aiter/ops/flydsl/kernels/gfx908_gdp_recurrent.py` in the fork at
`8249e07316`. The provider is exercised by
`aiter_gdp_recurrent.loom-test` and the code-object test. On the device, an
isolated 32-launch graph measures 4.541 µs per call for the external kernel
against 4.829 µs for the generated `recurrent_register` kernel.

The rebuilt package `ep4gdp` selected the external kernel for all 32 decode
recurrence launches. A single-pass strict-gate A/B against `ep4q8` matched
every output digest bitwise but rejected the provider on three decode
metrics: cold decode 69.3808 against 70.0579 tok/s (0.9903), warmed decode
66.0957 against 66.5760 (0.9928), and shared-prefix decode 65.0412 against
66.0430 (0.9848); prefill was 1.0026 and 1.0008. The record is
[`results/2026-12-31-gdp-ab.json`](results/2026-12-31-gdp-ab.json). The
provider is therefore bitwise-qualified but not a qualified default; the
served package keeps the generated recurrence.

### Attention int8 G128 KV-cache writer and differential qualification

`aiter/ops/flydsl/kernels/gfx908_kv_cache_g128.py` in the fork at
`598f5584da` writes K/V rows into the packed int8 G128 paged cache
(`[blocks, heads, block, 2*half]`, scale per 128-channel group) using
half-away-from-zero rounding and the fp16-rounded scale. Its unit test
`op_tests/flydsl_tests/test_gfx908_kv_cache_g128.py` passes two shape cases
bitwise against an independent reference, and a direct check against
`vllm.v1.attention.ops.triton_reshape_and_cache_flash.reshape_and_cache_g8`
with `group=128` produced identical cache bytes (zero differences) for a
17-token mixed slot/padding batch.

The writer is checked in as a gfx908 code object and provider:
`tools/mi100/aiter_kv_cache_g128_code_object.py`
extracts the FlyDSL `write_0` symbol into
`testdata/aiter/aiter_kv_cache_g128_gfx908.co` with its 12-argument ABI
record. The provider `tools/mi100/aiter_kv_cache_g128.loom` declares the
`@llm.attention.kv_cache_write_g128` family with the model's 256-channel,
272-half layout, FP16 key/value rows, int64 slots, a `cache_origin: offset`
and `cache_bytes: index` selecting the packed plane inside a shared arena
buffer; the external `aiter_kv_cache_write_g128_gfx908` declaration launches
64-lane workgroups over `[tokens, heads, groups]`. The CPU tests
`//tools/mi100:aiter_kv_cache_g128_code_object_test` (4 tests) and the
selection fixture `//loom/src/loom/transforms/kernel/test:aiter_kv_cache_g128`
pass, the latter checking `dispatch_direct` with 12 arguments and workgroups
`[17, 2, 2]` from a nonzero `cache_origin`; the record is
[`results/2026-12-31-kv-cache-g128-provider.json`](results/2026-12-31-kv-cache-g128-provider.json).
An identical copy is carried in the model source at
`lib/kernels/attention/qsa/aiter_kv_cache_g128.loom`.

The int8-vllm G128 differentials were run on the node under the GPU lease:
`tests/models/qwen4_exp/test_mi100_g128.py::test_g128_sparse_attention`
(rows 1, 17, 513) and `::test_interleaved_draft_pages` passed, 4 passed in
11.01 s. The record is
[`results/2026-12-31-attention-g128-qualification.json`](results/2026-12-31-attention-g128-qualification.json).
The writer and these differentials qualify the cache write path and the
int8 G128 sparse/unified attention kernels numerically.

### Mistral5 int8 G128 KV-cache served path (opt-in, rejected)

The model-source branch `int8-kv` at commit
`64c52093036eeedafecff789cfa9374e15a0f343` wires the writer into both
Mistral5 sparse-attention commands. `@mistral5.publish_g128` stages K/V to
FP16 and records the per-row physical page-map slot (with `-1` for invalid
rows), then applies `@llm.attention.kv_cache_write_g128` at the packed KV
plane origin. The packed rows occupy 544 bytes/token inside the existing
key/value plane region of the unchanged 3-plane arena allocation: K codes
`[0,256)`, K group scales `[256,260)`, V codes `[272,528)` and V
group scales `[528,532)`. The read path in `sparse_qk4`/`attend_selected4`/
`attend_selected_split4` and their non-TP equivalents dequantizes
`f32(int8_code) * f32(scale_f16)` from the packed plane; the index plane
remains BF16.

The gfx908 witnesses were repacked to this layout and compute exact dyadic
dequantized values (scale `0.25`, codes in `[-4,4]`):
`//lib/kernels/mistral5/testing:gfx908_sparse_witnesses_test` passed all 9
scenarios and `//lib/kernels/mistral5/testing:gfx908_tp_witnesses_test`
passed all 13 scenarios (including the 3 TP4 small/split cases), verifying
the int8 read path bitwise/within the existing softmax tolerance. The
`ep4kv` package booted and served all four ranks, with compilation entries
rising from 1,553 to 1,633 (reused 1,500 to 1,580), so the new path was
active.

The thermally settled single-pass `AB` gate against `ep4loop` is recorded
in [`results/2027-01-01-int8-kv-ep4loop.json`](results/2027-01-01-int8-kv-ep4loop.json)
and [`results/2027-01-01-int8-kv-ep4loop.csv`](results/2027-01-01-int8-kv-ep4loop.csv).
All three cold-decode and three warmed-decode output digests changed (the
short warmup and shared-prefix digests matched), and all five throughput
metrics regressed (ratios `0.9893` decode, `0.9927` prefill, `0.9959`
warmed decode, `0.9916` shared-prefix prefill, `0.9948` shared-prefix
decode), so the unchanged strict gate rejected the candidate. The opt-in
path therefore does not replace the exact BF16 default; a default adoption
would require an owner decision on the quantized-cache numerics and recovery
of the measured overhead.

### QSA target kernels registered for graph replacement

The three int8-aiter gfx908 QSA FlyDSL kernels are checked in as code
objects and registered as automatic template providers:

- `aiter_qsa_indexer_score_gfx908` from
  `aiter/ops/flydsl/kernels/gfx908_qsa_indexer_score.py`, 26-argument ABI,
  256-lane workgroups and 17,664 bytes of fixed shared storage;
- `aiter_qsa_union_plan_gfx908` from
  `aiter/ops/flydsl/kernels/gfx908_qsa_union_plan.py`, compiled for the
  production 2,048-selection width, 10 arguments, 50,180 bytes fixed shared;
- `aiter_qsa_union_attn_gfx908` from
  `aiter/ops/flydsl/kernels/gfx908_qsa_union_attn.py`, 17 arguments, 40,960
  bytes fixed shared.

The provider file `tools/mi100/aiter_qsa.loom` declares the
`@llm.attention.qsa_indexer_score`, `@llm.attention.qsa_union_plan` and
`@llm.attention.qsa_union_attn` families with shape predicates for the four-head
128-dimensional indexer and four-head 256-dimensional union attention, plus
the 2,048/4,096 planner capacity. An identical copy lives in the Loom model
source at `lib/kernels/attention/qsa/aiter_qsa.loom`, where the QSA `sources`
glob automatically links it into Qwen4Exp model builds for graph replacement.
The Loom fixture `loom/src/loom/transforms/kernel/test/aiter_qsa.loom-test`
selects all three targets and checks their exact argument counts and derived
grids (1 passed); `python3 -m unittest tools.mi100.aiter_qsa_code_object_test`
passes 6 tests checking provenance, code-object digests, ABIs and provider
predicates. The registration record is
[`results/2026-12-31-qsa-target-registration.json`](results/2026-12-31-qsa-target-registration.json).
The served NemoChonk graph uses Mistral5 sparse attention rather than the
Qwen4Exp QSA family, so this target registration does not alter its output.

### Packed Q8_0 -> GS128 projection and int8 G128 consumer providers

The int8-aiter fork's packed Q8_0 to GS128 GEMM is checked in as a stamped
code object through the trimmed adapter `tools/mi100/aiter_packed_gemm_gfx908.hip`
(the fork's `csrc/kernels/gemm_packed_g128_gfx908.hip` only, with explicit
Q8_0 `CODEC=1` instantiations for `MT=1` and `MT=2`). The code object is
22,148 bytes, targets gfx908, uses 512-lane workgroups and exports the two
`packed_all<1,1>` / `packed_all<2,1>` symbols recorded in
`testdata/aiter/aiter_packed_gemm_gfx908.json` (fork revision
`cd656082a8a2eddf814429ef464b8d78d3bac589`).

The provider `tools/mi100/aiter_packed_projection.loom` applies to tag-8
`@llm.projection.matrix` sites with `16 <= rows <= 512` and K a multiple of
128. It stages FP32 activations to FP16 with Loom's existing
`stage_f32_f16`, quantizes them with the fork's
`aiter_act_quant_g128_gfx908`, derives GS128 weight group scales from the
native Q8_0 blocks with `aiter_q8_g128_scales_gfx908`, and launches the packed
kernel with `MT=1` for `rows <= 16` or `N <= 512` and `MT=2` otherwise. The
exact dense/decode Q8 providers keep priority 42/75 over this priority-41
numeric-changing path. The Loom fixture
`loom/src/loom/transforms/kernel/test/aiter_packed_projection.loom-test`
checks the four-launch staged sequence and its grids (1 passed). The path is
opt-in rather than a served default because FP16 activation staging and G128
requantization are not bit-preserving against Loom's exact Q8 providers.

The int8 activation consumer path has two parts. The fork commit
`ca05fd1dc4` (formatted at `cd656082a8`) adds `gfx908_g128_consumer_prep.py` with
`aiter_q8_g128_scales_gfx908` (Q8_0 block scales to per-group max/127 FP32
scales) and `aiter_g128_scale_cast_gfx908` (FP16 to FP32 activation scales),
and names the existing G128 activation quantization kernel
`aiter_act_quant_g128_gfx908`. Its fork unit tests
(`op_tests/flydsl_tests/test_gfx908_g128_consumer_prep.py`, 2 passed) check
both helpers bitwise, and the named act-quant kernel was checked bitwise
against its FP32 reference (scales and codes). The checked-in code-object
records live in `testdata/aiter/aiter_g128_consumer_prep_gfx908.json`,
`testdata/aiter/aiter_act_quant_gfx908.json` and
`testdata/aiter/aiter_packed_gemm_gfx908.json`; the record unit tests pass
(10 tests across the packed, prep, act-quant and QSA records).

The provider `tools/mi100/aiter_g128_projection.loom` defines
`@llm.projection.matrix_int8_g128` as one weight-scale derivation, one
scale cast and the packed Q8_0 -> GS128 GEMM. Its fixture
`aiter_g128_projection.loom-test` passes (1 test) for both the MT=2 and MT=1
grid variants. The composition fixture
`loom/src/loom/transforms/kernel/test/aiter_g128_consumer.loom-test` (1
passed) joins the existing fused all-reduce/residual/RMSNorm/INT8-G128
provider `aiter_fused_ar_norm_int8_g128_f32_w4` (768-lane workgroup, 128
bytes fixed shared storage) to that consumer and checks the resulting
four-dispatch program. A second fused family,
`@collective.allreduce_rms_int8_g128`, serves the 768-wide Mistral5
routed-expert latent rows, which have no residual operand. Its
`aiter_fused_ar_norm_int8_g128_f32_w4_h768` code object (192-lane workgroup,
128 bytes fixed shared storage, 10 arguments) is built by
`tools/mi100/aiter_fused_h768_code_object.py` from
`tools/mi100/aiter_fused_ar_norm_quant_h768_gfx908.hip`. The four-GPU
`aiter_fused_h768_test` checks rows 1, 32 and 512 against an independent
double-precision reference with zero INT8 code difference, 4.50e-4 maximum
scale relative error and mean/max dequantized-activation KLD
3.82e-6/4.70e-6
([`results/2027-01-01-aiter-fused-h768-qualification.json`](results/2027-01-01-aiter-fused-h768-qualification.json)).
The fixture `aiter_mistral5_moe_fused_g128.loom-test` (1 passed) joins that
provider to `@llm.projection.matrix_int8_g128` at K=768/N=3072 and checks the
four dispatches and grids. The served NemoChonk graph still emits its
three-stream FP32 `wide_residual` hyperconnection and has no
`@collective.allreduce_residual_rms_int8_g128` or
`@llm.projection.matrix_int8_g128` application site in the default branch, so
the fused/consumer providers remain opt-in; the strict digest gate also
excludes their numeric-changing activation format from the default.

### Shared-span decode dispatch candidate, rejected

A shared-span hoist in `lib/architectures/mistral5/model.loom` moved the
`@llm.epoch.recurrent_span_count` read out of each GDP layer into the trunk
and threaded `%spans` through `block` and `gdp_mixer`. A thermally settled
single-pass `AB` of the dispatch-only package `ep4span` (without the GDN
provider) against `ep4q8` passed two decode ratios (1.0136, 1.0122), shared
prefix prefill 1.0306 and shared prefix decode 1.0046, but failed the strict
gate on `w5_prefill` at 0.9968 and failed bitwise digest equality on the
generated w5/w1 outputs. The combined GDN+dispatch package `ep4disp` gave
the same digest mismatch (its [record](results/2026-12-31-dispatch-gdp-ab.json)
has only the performance pass). Both candidate records are
[`results/2026-12-31-dispatch-span-ab.json`](results/2026-12-31-dispatch-span-ab.json)
and [`results/2026-12-31-dispatch-gdp-ab.json`](results/2026-12-31-dispatch-gdp-ab.json).

A dispatch profile of the rejected span candidate
(`results/2026-12-31-dispatch-span-profile.json`) shows the hoist removed
only three launch-count dispatches per submission: 512-token prefill
2,526 to 2,523 and decode 1,130 to 1,127, with 60 to 57 launch-count calls in
decode. The 512-token prefill busy time rose from 287.960 to 292.159 ms and
decode busy time from 11.660 to 11.734 ms in that capture; job digests
matched the baseline. The hoist is therefore reverted from `model.loom`;
whole-region planning (`--launch_fusion=region`) and an opt-in persistent
command-stage workspace (`--reuse_stage_workspace`) have since been implemented
and rejected by the strict gate. The opt-in persistent decode dispatch ABI
now provides resident schedule metadata and exact-step reusable multi-step
launch batches, while a device-resident worker, cancellation protocol, and
device-visible launch descriptor table remain unimplemented.

### Mistral5 int8-G128 fused provider and consumer graph wiring (opt-in, rejected)

The model-source branch `int8-fused` at commit `bfa45d6` wires the fused
all-reduce/RMSNorm/G128-quant provider and the INT8 G128 projection consumer
into the actual Mistral5 graph instead of leaving them as standalone
fixtures. The adapter (`lib/programs/mistral5/wide_residual.loom`, mirrored
as `tools/mi100/aiter_mistral5_fused_g128.loom`) runs the existing
three-stream `wide_residual` mode 2 to update the hyperconnection streams
and obtain the combined pre-normalized vector. A small
`@llm.mistral5.fused_input_prepare` kernel scales that vector by `1/world`
and zeroes a residual partner, so the existing fused kernel's world-4
all-reduce plus zero residual reproduces the pre-normalized vector before
its RMSNorm and fp16-scaled G128 quantization. The returned INT8 codes and
scales feed the packed Q8_0->GS128 consumer in the dense and shared-MoE FFN
projections. The adapter predicate drops `world` and `arena_bytes` constraints
because those are late-bound serving configuration values during template
selection; the model package sets `loom_collective_bytes=67108864` so the
fused staging area fits the 64 MiB peak row working set.

The checked-in `aiter_mistral5_fused_g128.loom-test` fixture (1 passed)
verifies the composed command program: the stub wide-residual provider,
`fused_input_prepare`, `aiter_fused_ar_norm_int8_g128_f32_w4`, the scale
derivation/cast kernels, and `aiter_packed_gemm_mt2` declarations from three
provider files. The provider predicate in `tools/mi100/aiter_fused_collective.loom`
was relaxed to the statically decidable shape constraints in the same change.

The opt-in package `ep4int8` booted and served the full four-rank probe, so
the graph was genuinely wired. The thermally settled single-pass `AB` gate
against `ep4q8` is recorded in
[`results/2026-12-31-int8-mistral5-ab.json`](results/2026-12-31-int8-mistral5-ab.json):
all output digests changed and all five throughput metrics regressed
(ratios `0.5422` decode, `0.6474` prefill, `0.5437` warmed decode, `0.6714`
shared-prefix prefill, `0.5453` shared-prefix decode). The strict gate
rejected the candidate. A dispatch profile
([`results/2026-12-31-int8-mistral5-profile.json`](results/2026-12-31-int8-mistral5-profile.json))
confirms the new path executed: 32 calls per submission each of the fused
kernel, `fused_input_prepare`, scale derivation and scale cast, plus both
`packed_all<1,1>` and `packed_all<2,1>` kernels. The adapter's extra
world-4 bridge alone cost 100.733 ms in the 512-token prefill graph and
0.808 ms in decode per rank submission; the numeric change and double
collective synchronization keep this opt-in path out of the default until
it is made bitwise-exact or an owner accepts its numerics.

### Mistral5 768-wide latent fused provider and INT8 G128 consumer (opt-in, rejected)

The model-source branch `fused-latent` at commit `5ac34cd` replaces the
redundant full-width wide-residual bridge with the actual all-reduce site in
the routed-expert MoE latent path. In `@llm.mistral5.latent_relu2_moe`, the
world-4 path applies the new
`@collective.allreduce_rms_int8_g128` provider directly to the 768-wide
reduced projection rows (no residual operand exists at this site), then
feeds the emitted INT8 G128 codes and fp16 group scales to
`@llm.projection.matrix_int8_g128` for the latent-to-hidden projection
instead of running the separate `allreduce`/`rms_rows` pair and FP32 Q8
projection. The adapter helper `@mistral5.latent_fused_int8` is mirrored in
`tools/mi100/aiter_mistral5_fused_g128.loom`. The runtime guard keeps the
exact path for worlds other than four.

The resulting `ep4fl` package boots and serves the four-rank known-answer
probe. Its dispatch profile
([`results/2027-01-01-fused-latent-aiter-profile.json`](results/2027-01-01-fused-latent-aiter-profile.json))
confirms the path executes: 28 calls per submission of the 768-wide fused
kernel, 28 packed MT=2 (prefill) or MT=1 (decode) GEMMs, 28 scale
derivations and 28 scale casts. In the 512-token prefill graph the 28
replaced MoE latent all-reduce calls reduce `allreduce_large` from
188 to 160 (decode small allreduce 68 to 40); the fused kernel costs 19.281
ms of the 304.750 ms prefill busy graph and 1.028 ms of the 14.079 ms decode
graph per rank submission, while the packed consumer costs 13.947 ms /
1.719 ms.

A paired kernel profile of `ep4loop` and `ep4fl` with the same profiling
server binary and request sequence is recorded in
[`results/2027-01-01-fused-latent-kernel-profile.json`](results/2027-01-01-fused-latent-kernel-profile.json)
and its CSV. In the 2526-dispatch prefill graph, per-rank busy time is
285.413 ms baseline and 304.750 ms candidate: `llm.collective.allreduce_large`
falls from 94.673 ms (188 calls) to 78.601 ms (160 calls), `llm.mistral5.rms_rows`
falls from 0.267 ms to 0, and the candidate adds the h768 fused kernel at
19.281 ms (28 calls), packed MT=2 at 13.947 ms (28 calls), scale derivation
at 0.666 ms, and scale cast at 0.188 ms; `aiter_q8_gemm_gfx908` falls from
38.292 ms (304 calls) to 36.460 ms (276 calls). In the 1126-dispatch decode
graph, per-rank busy time is 11.624 ms baseline and 14.079 ms candidate:
`llm.collective.allreduce` falls from 1.368 ms (68 calls) to 0.830 ms (40
calls), `llm.mistral5.rms_rows` falls from 0.172 ms to 0, and the candidate
adds the h768 fused kernel at 1.028 ms (28 calls), packed MT=1 at 1.719 ms,
scale derivation at 0.498 ms, and scale cast at 0.134 ms.

The thermally settled single-pass `AB` gate against `ep4loop` is recorded in
[`results/2027-01-01-fused-latent-aiter-ep4loop.json`](results/2027-01-01-fused-latent-aiter-ep4loop.json):
all output digests changed and all five throughput metrics were lower in
absolute terms: `w5_decode_tok_s` 72.2569 to 62.7027 tok/s,
`w5_prefill_tok_s` 1703.5834 to 1624.9542 tok/s,
`w1_warmed_decode_tok_s` 68.3426 to 59.9643 tok/s,
`shared_prefix_prefill_tok_s` 1550.7781 to 1484.1764 tok/s, and
`shared_prefix_decode_tok_s` 68.1475 to 59.3161 tok/s. The strict gate
rejected the candidate. The lower prefill throughput is much smaller than the
prior wide-residual bridge's 1083.7179 tok/s `w5_prefill_tok_s` and
1026.5727 tok/s `shared_prefix_prefill_tok_s`, and the decode loss reflects
the extra packed projection and fused-kernel latency. The path remains opt-in
and non-default because INT8 G128 activation quantization is not
bitwise-equivalent to the exact FP32/Q8 graph.

### Mistral5 packed Q8_0->GS128 projection graph wiring (opt-in, rejected)

The opt-in model-source branch `packed-q8` at commit `856eb6a` links the
fork's packed Q8_0->GS128 projection provider into the dense composition
(`lib/platforms/portable/projection/BUILD.bazel`) and removes the GDN
provider from the default recurrent composition so the package registers
only declared code objects. It also carries the
`@llm.portable.projection.stage_f32_f16` declaration with the provider; the
main-repo source `tools/mi100/aiter_packed_projection.loom` now mirrors that
declaration.

The resulting `ep4pack` package boots and serves the full four-rank probe.
A dispatch profile
([`results/2026-12-31-packed-q8-mistral5-profile.json`](results/2026-12-31-packed-q8-mistral5-profile.json))
confirms the provider is active in the served prefill graphs: the 3207-token
prefill graph executes 120 `packed_all<2,1>` and 32 `packed_all<1,1>` calls
per rank submission, with 152 launches each of activation quantization and
scale derivation (0.691 ms and 5.613 ms total), 144 staging launches and
56.012 ms of packed GEMM time. Row-1 decode graphs remain on the exact
`aiter_q8_tiled` and `aiter_q8_k384` providers.

The strict single-pass `AB` gate against `ep4q8` is recorded in
[`results/2026-12-31-packed-q8-mistral5-ab.json`](results/2026-12-31-packed-q8-mistral5-ab.json):
all w5 and w1 output digests changed, four of five metrics regressed
(ratios `0.9931` decode, `0.9720` prefill, `0.9929` warmed decode, `0.9759`
shared-prefix prefill; shared-prefix decode `1.0024`), and the strict gate
rejected the candidate. The provider therefore remains opt-in and is not
defaulted; its FP16 activation staging plus G128 quantization changes
numerics relative to the exact Q8 path.

### Exact GDN prefill chunk split and fixed-grid span scheduling (qualified)

The model-source branch `chunk-split` at commit `1f5fcb6` (fast-forwarded
as `exact`; the prior split commit is `b4f7370`) splits
`@llm.mistral5.gdp.recurrent_chunk` into two exact f32 kernels and removes
the dynamic GDP launch grids. The prep kernel computes chunk-parallel T and
inverse tiles in a workspace and the apply kernel runs the state-dependent
chunks with the loaded blocks; the workspace is allocated only inside the
prefill (`eligible`) branch and is sized to the model's 16-span bound. The
convolution and recurrence kernels now read the packed epoch span count
inside the kernel (`@llm.mistral5.gdp.span_count`) and loop over the active
spans within fixed workgroup grids. The chunk kernels keep one workgroup
LDS arena allocation across that loop and synchronize with a workgroup
barrier before the next span reuses it.

Standalone gfx908 compile at kd=128, updates=3, width=64 reports prep
25,608 B / 2561 instructions / 139 VGPR / 16 AGPR / 64,640 B LDS / 344
MFMA, and apply 25,608 B / 2437 instructions / 94 VGPR / 8 AGPR / 64,640 B
LDS / 284 MFMA; the MFMA counts sum to the monolithic 628. The gfx908 chunk
witness passes all 30 cases including the multi-span cases
(`three_spans_one_empty` and `pad256_4x47`).

The thermally settled single-pass `AB` gate `ep4q8` against `ep4loop` is
recorded in
[`results/2026-12-31-exact-gdn-split-loop-ab.json`](results/2026-12-31-exact-gdn-split-loop-ab.json):
all output digests matched bitwise (`digest_match: true`) and all five
metrics improved (`w5_decode` 1.0329, `w5_prefill` 1.0155,
`w1_warmed_decode` 1.0315, `shared_prefix_prefill` 1.0131,
`shared_prefix_decode` 1.0360). It is therefore qualified and adopted on
the exact model-source branch. The dispatch profile
([`results/2026-12-31-exact-gdn-split-loop-profile.json`](results/2026-12-31-exact-gdn-split-loop-profile.json))
shows decode falling from 1,130 to 1,098 dispatches as 32 GDP
`__command_launch_counts` calls disappear (60 to 28 total; the remaining 28
are expert-routing counts), while the 512-token prefill keeps 2,526
dispatches (32 count calls removed, 32 split prep/apply calls added). The
earlier split-only package `ep4split` at `b4f7370` had matched digests and
improved prefill by 1.3%/1.2% but regressed all three decode metrics
(0.9891/0.9939/0.9879); its record remains at
[`results/2026-12-31-gdn-chunk-split-ab.json`](results/2026-12-31-gdn-chunk-split-ab.json)
for the split/loop ablation.
