# Remaining work — original 22-phase Loom compiler plan for MI100

This checklist covers the implementation at `294cf458b1` on the `gfx908`
branch as of 2026-12-28. Every phase received implementation work. Several
phases cover only a narrow subset of their intended functionality. Open
items include both missing capabilities and existing optimizations that
need broader integration or hardware qualification.

The largest outstanding work is **automatic computational optimization,
adaptive kernel generation, whole-region planning, and distributed execution**.

**Revision 2026-12-29 — int8-aiter integration first.** The hand-tuned MI100
kernels of the sibling
[int8-aiter](../../int8-aiter) fork of ROCm's AITER reach a depth of
optimization in the dense cores — matrix products, attention, packed experts,
collectives — that a launch-level auto-fuser will not reproduce in most
cases, and the served graph already loses most of its time in exactly those
cores. The remaining work is therefore reorganized around adopting them:
collect the graph, pick out the regions an int8-aiter kernel can implement,
and adopt those first, while automatic fusion concentrates on the glue
around the adopted kernels and automatic generation on the regions no
kernel covers. Part 0 below is the new priority; the measured hotspots, the
implementation order and the affected phases are reworked to match. The
decision follows the Loom agent guide, under which a reference
implementation supplies the instruction mix, data-reuse policy and
performance baseline a workstream starts from, never accuracy requirements
of its own.

**Revision 2026-12-31 — follow-up integration status.** The workstreams
below now have concrete artifacts and qualified/rejected records rather than
untouched placeholders:

- **Phase-selective placement** is implemented as an explicit opt-in
  (`--collective_phase_select`, coherent decode arena and placed prefill
  arena). The thermally settled single-pass AB was rejected by the unchanged
  strict gate on all three decode measures despite +15.7%/+13.3% prefill
  (`../tools/mi100/results/2026-12-31-phase-select-ep4r46p.{json,csv}`);
  a recheck on the exact qualified `ep4loop` package also matched digests
  and improved prefill (+2.4%/+1.9%) but still failed two decode metrics
  (0.9919/1.0034/0.9934;
  `../tools/mi100/results/2026-12-31-phase-select-ep4loop.{json,csv}`);
  rank telemetry now reports per-phase clock/power skew and PCIe topology.
  Rank clock/power topology balancing is implemented as an explicit opt-in
  `--collective_owner_ordinal=N` runtime option with a telemetry-driven
  `rank_telemetry.plan_owner` selector (highest mean core clock, then power
  headroom, PCIe-root sharing, temperature and rank) and manifest/gate
  coverage. The thermally settled single-pass AB of owner 2 against owner 0
  on `ep4loop` matched digests and improved four metrics but failed
  shared-prefix decode at 0.9912, so the strict gate rejected it and coherent
  storage plus owner 0 remain the qualified default
  (`../tools/mi100/results/2026-12-31-rank-owner-balance-ep4loop.{json,csv}`);
  the earlier lowest-power owner 3 policy regressed all five metrics
  (`../tools/mi100/results/2026-12-31-rank-owner-lowest-power-ep4loop.json`).
- **Packed Q8_0->GS128 and int8-G128 consumer/fused providers** are
  implemented and tested as opt-in providers with checked-in code objects
  (`tools/mi100/aiter_packed_projection.loom`,
  `tools/mi100/aiter_g128_projection.loom`,
  `tools/mi100/aiter_fused_collective.loom`). The fork prep kernels and
  bitwise helper tests are at `ca05fd1dc4` (formatted at `cd656082a8`). An
  opt-in Mistral5 graph branch (`fused-latent` at `5ac34cd`) wires the fused
  provider at the actual 768-wide routed-expert latent all-reduce site with
  a new `@collective.allreduce_rms_int8_g128` family and code object
  (`aiter_fused_ar_norm_int8_g128_f32_w4_h768`), feeding the INT8 codes and
  scales directly into the INT8 G128 latent-to-hidden consumer. Its GPU
  witness passes (zero code difference, 4.50e-4 max scale relative error,
  mean/max activation KLD 3.82e-6/4.70e-6;
  `../tools/mi100/results/2027-01-01-aiter-fused-h768-qualification.json`),
  and `ep4fl` boots and serves the four-rank probe. The strict
  `ep4loop` vs `ep4fl` AB gate rejected it and the output digests changed;
  absolute throughput was lower on all five metrics (`w5_decode_tok_s`
  72.2569 to 62.7027 tok/s, `w5_prefill_tok_s` 1703.5834 to 1624.9542 tok/s,
  `w1_warmed_decode_tok_s` 68.3426 to 59.9643 tok/s,
  `shared_prefix_prefill_tok_s` 1550.7781 to 1484.1764 tok/s,
  `shared_prefix_decode_tok_s` 68.1475 to 59.3161 tok/s;
  `../tools/mi100/results/2027-01-01-fused-latent-aiter-ep4loop.{json,csv}`);
  the profile shows 28 fused and 28 packed calls per submission, replacing
  the 28 latent all-reduces, while the prior `int8-fused` branch's
  `wide_residual` mode-2 bridge had far lower absolute throughput (for
  example 38.5857 tok/s `w5_decode_tok_s` and 1083.7179 tok/s
  `w5_prefill_tok_s`). The packed provider alone was also wired on an opt-in
  branch (`packed-q8` at `856eb6a`) and gated as `ep4pack`: it ran 120 MT=2
  and 32 MT=1 packed GEMMs per long-prefill submission but changed w5/w1
  digests and regressed four of five metrics
  (0.9931/0.9720/0.9929/0.9759/1.0024), so it remains non-default.
- **Attention and recurrence**: the int8 G128 KV writer matches the Triton
  writer byte-for-byte and is checked in as provider
  `tools/mi100/aiter_kv_cache_g128.loom` with code object
  `aiter_kv_cache_g128_gfx908.co`, an ABI test and a selection fixture
  (`../tools/mi100/results/2026-12-31-kv-cache-g128-provider.json`); the
  provider takes an arena `cache_origin` and `cache_bytes` so a model can
  share one state buffer. The opt-in Mistral5 model-source branch `int8-kv`
  at `64c5209` wires the writer into both sparse-attention commands with a
  matching packed int8 G128 K/V and fp16 group-scale read path
  (`@mistral5.publish_g128` staging plus the sparse_qk/attend kernels). The
  repacked gfx908 sparse witnesses (9/9) and TP4 witnesses (13/13) pass on
  the GPU. The strict `ep4loop` vs `ep4kv` AB gate rejected the candidate:
  the cold/warmed decode digests changed and all five throughput metrics
  regressed (0.9893/0.9927/0.9959/0.9916/0.9948;
  `../tools/mi100/results/2027-01-01-int8-kv-ep4loop.{json,csv}`), so the
  default remains the exact BF16 cache. Unified/QSA differentials pass 4/4
  on the node, and the three QSA FlyDSL
  targets are registered as automatic providers with code objects, ABI tests
  and a selection fixture. The GDN decode recurrence
  provider is registered and bitwise-validated but the served gate rejected
  it on decode throughput. The exact 39 ms prefill chunk replacement is now
  qualified and adopted: the exact f32 prep/apply split (`b4f7370`) matched
  digests and improved prefill but regressed decode, then reading the epoch
  span count inside fixed GDP grids (`1f5fcb6`) removed 32 decode
  launch-count dispatches (1,130 to 1,098). The strict `ep4q8` vs `ep4loop`
  gate matched every digest and passed all five metrics
  (1.0329/1.0155/1.0315/1.0131/1.0360;
  `../tools/mi100/results/2026-12-31-exact-gdn-split-loop-ab.json`). The
  source branch `chunk-split` was fast-forwarded into `exact`.
- **Decode dispatch**: the earlier shared-span hoist removed three dispatches
  but changed digests and failed `w5_prefill` (0.9968), so it was reverted.
  The accepted fixed-grid span loop instead removes all 32 GDP
  launch-count dispatches in decode (1,130 to 1,098; 60 to 28 total, with
  28 expert-routing counts left) and matches digests; the profile is
  `../tools/mi100/results/2026-12-31-exact-gdn-split-loop-profile.json`.
  An opt-in whole-region command-plan scheduler (`--launch_fusion=region`)
  was also implemented and gated on `ep4loop`. It scans complete transparent
  dispatch regions, proves the moving launch independent across every
  intervening launch, and solves non-overlapping weighted intervals by
  expected savings. The thermally settled single-pass AB matched every digest
  and reused two additional fusion products (entries 1,553 -> 1,555), but all
  five metrics regressed (0.9899/0.9967/0.9876/0.9965/0.9841), so the strict
  gate rejected it
  (`../tools/mi100/results/2027-01-01-region-schedule-ep4loop.{json,csv}`).
  An opt-in persistent command-stage workspace
  (`loom_runtime_execution_alloca_persistent` plus
  `--reuse_stage_workspace`) was also implemented and tested. It matched
  every digest in two single-pass gates but was rejected on throughput in
  both scopes: all command stages
  (`../tools/mi100/results/2027-01-01-reusable-workspace-all-stages.{json,csv}`)
  and row-1 decode stages only
  (`../tools/mi100/results/2027-01-01-reusable-decode-workspace.{json,csv}`).
  A device-chained multi-step decode batch schedule was then implemented
  on `.tmp/loom` branch `decode-batch` at `534aa1150b` and in the serving
  host at `6ba580b82a` (`--decode_batch_size=N`, opt-in, default off). One
  host invocation repeats the pre-recorded row-1 decode command while a
  three-binding `@mistral5.decode_batch_update` stage advances the
  pre-encoded packet between steps and compacts results on device. The unit
  test `epoch_test` covers remaining-credit capping, `ignore_eos`, and draft
  exclusion, and a known-answer `AB` smoke matched digests. Two thermally
  settled single-pass `AB` gates matched every digest bitwise and improved
  all three decode metrics, but both failed the unchanged strict gate on
  prefill: a same-package `ep4batch` off/on gate
  (`../tools/mi100/results/2027-01-01-decode-batch-ep4batch.{json,csv}`)
  improved decode by 1.52%-1.80% with prefill 0.47%-0.55% below control,
  and an `ep4loop` baseline vs `ep4batch` candidate gate
  (`../tools/mi100/results/2027-01-01-decode-batch-ep4loop.{json,csv}`)
  improved decode by 1.20%-1.63% with prefill 0.13%-0.25% below control.
  The feature remains opt-in/non-default. The opt-in persistent decode
  dispatch ABI was then implemented in the runtime and host (`00a6b331cb`)
  with package schedule support on `.tmp/loom` branch `decode-persistent` at
  `8d984b7` (`--persistent_decode_batch_size=N`, default 0).
  `loom_cmd_program_hal_command_buffer_create_repeated` records reusable
  repeated segments over an explicit rebindable-slot map;
  `loom_runtime_jit_persistent_dispatch_create` and
  `loom_runtime_persistent_dispatch_issue` expose the resulting persistent
  dispatch batch. Model link pre-records exact-step batches for every count
  2..N and allocates a resident 64-byte schedule metadata buffer bound at
  composite slot 6. The four-binding `@mistral5.decode_batch_update` advances
  `{remaining, step, active, emitted}` on device and clears the epoch packet
  on EOS or schedule exhaustion. Batched decode bypasses the control VM loop
  and queues one composite submission plus one feedback download. The full
  GPU `control_test` suite passed (30 tests, including the two recording-policy
  persistent-dispatch test), and the `ep4persist` known-answer smoke matched
  the digest. A thermally settled single-pass `AB` gate on `ep4loop` matched
  every digest and passed all five strict metrics
  (1.0377/1.0053/1.0431/1.0043/1.0426;
  `../tools/mi100/results/2027-01-01-persistent-decode-dispatch-ep4loop.{json,csv}`).
  An earlier max-step-only implementation was rejected on partial tails
  (`../tools/mi100/results/2027-01-01-persistent-decode-partial-batch-ep4loop.{json,csv}`)
  and an intervening repeat missed prefill by 0.19%
  (`../tools/mi100/results/2027-01-01-persistent-decode-repeat-ep4loop.{json,csv}`),
  so the feature remains opt-in/default-off. A device-resident worker,
  cancellation protocol, device-visible launch descriptor table, and complete
  region DAG/lifetime planner remain open items below.

## Implementation progress (2026-12-28)

The following work landed after the checklist above was written. Each
checked item has an implementation that is connected to the compiler,
runtime or tooling it describes and is covered by a CPU build and unit
test. No end-to-end performance claim is made in this revision.

- **Phase 2/3 measurement:** pass reports carry per-invocation arena used and
  reserved bytes. `tools/mi100/compiler_attribution.py` aggregates pass time
  and memory, checks compile budgets, reports a deterministic bootstrap
  confidence interval, and aggregates every static and dynamic instruction-mix
  field, including the byte counters. The report show view surfaces the same
  complete static and dynamic field set. Tests:
  `//loom/src/loom/pass:report_test`,
  `//tools/mi100:compiler_attribution_test`,
  `//loom/py/loom/reporting:reporting_test`.
- **Phase 2 hardware counters:** `tools/mi100/hardware_counters.py` joins
  multi-pass `rocprofv3` captures, aggregates HBM traffic, DRAM request counts,
  L2 hit/miss counts, waves and per-dispatch duration by kernel and geometry,
  emits `profile_counter` rows for `counter_gate`, and enforces traffic or
  hit-rate budgets. A real multi-pass MI100 capture of the Loom Q8 projection
  code objects is recorded in
  `tools/mi100/results/2026-12-28-q8-hardware-counters.csv`;
  the capture command and the 32/64-byte request caveat are in
  `tools/mi100/README.md#hardware-counter-capture`. Test:
  `//tools/mi100:hardware_counters_test`.
- **Phase 2 reference coverage:** `tools/mi100/reference_coverage.py` audits
  the standalone references and recorded hardware results for quantized GEMV,
  grouped INT8 GEMM, MoE, attention, paged attention and collective all-reduce.
  It checks each reference source and result file, its measurement columns and
  at least one data row; the report is recorded in
  `tools/mi100/results/2026-12-29-reference-coverage.json`. Test:
  `//tools/mi100:reference_coverage_test`.
- **Phase 2 track qualification:** `tools/mi100/track_qualification.py` runs
  the served gate against every deployment track from a JSON configuration,
  reporting regression and 400/4,000 target progress per track. A recorded run
  covers `ep4r40` and `ep4r46`; both selected `off`, passed their regression
  comparison and failed the performance targets. The report is
  `tools/mi100/results/2026-12-29-track-qualification.json`. Test:
  `//tools/mi100:track_qualification_test`.
- **Phase 2 dispatch geometry:** `tools/mi100/dispatch_delta.py` preserves
  profiler event metadata, resolves native aliases and direct and indirect
  dispatches, classifies dynamic launch geometry and summarizes repeated
  launches. Test: `//tools/mi100:dispatch_delta_test`.
- **Phase 22 compile budgets:** `loom-compile --pass-report=json` now emits
  the timed, per-pass-arena pass report artifact, matching `loom-opt`. The new
  `//tools/mi100:compile_budget_test` compiles four gfx908 fixtures and
  enforces memory and time ceilings through
  `compiler_attribution.check_budget`; it is part of the CPU presubmit gate.
  Test: `//tools/mi100:compile_budget_test`,
  `//loom/src/loom/tools/loom-compile:execution_test`.
- **Phase 3 specialization growth:** a regression test builds command-program
  products with up to 64 programs that each launch the same 16 kernels through
  one shared helper, and asserts that kernel requests follow the distinct
  kernels rather than the product of programs and launches. It is a
  deterministic count guard, not a timing or memory measurement. The same
  observation shows compiled kernel products are shared across command
  programs; whether that covers compilation-plan reuse depends on what the
  plan item means, so that item stays open. Test:
  `//loom/binding/c/test/target/cmd:specialization_test`.
- **Phase 3 fusion products shared across command plans:** compiled kernel
  products were already shared across the command programs of a session
  through the native source cache, but a fused kernel was built, linked and
  verified again for every plan that fused the same pair, since the
  realization's pair cache lived and died with one plan. A session's
  command compiler now owns a cache of fusion products beside its native
  sources. Its key names the pair without the plan: the two sites' indexed
  source ordinals and structural hashes, which stand for the specialized
  kernels as the plan's classes do, then the kind, the exchange, the
  bindings' hashes, the store and intermediate shapes and both grids. A
  plan that fuses such a pair takes the cached product through a record
  that borrows it and binds an entry of its own; a product the plan builds
  moves into the cache once built, and the record borrows it back, since
  the plan still compiles the fused kernel from it. The fused modules are
  freed when the plan's build ends, after its kernels are compiled, so no
  finished product references them and the cache outlives plans without
  coupling to them. A site that is not an indexed source kernel, such as a
  product an earlier round adopted, keeps its product private to the plan.
  The compile report counts products a plan built apart from those it took,
  and reuse counts both. Through the binding, two command programs over one
  pair report one product built and none reused, then none built and one
  reused; the generated code is the same module either way, and the device
  fixture still passes. The public build path, which passes no native
  source cache, keeps per-plan products. The first served benchmark in a
  fusion mode found the cache's first table of sixty-four slots full within
  one rank's plans and its probe walking a full table forever for an absent
  key: the server spent its whole first request comparing keys on every
  worker, and the request never completed. The table now doubles while more
  than half full, up to the size limit, the probe visits each slot at most
  once, and only a full largest table stops keeping. The cache does not evict.
  A program of seventy distinct fused pairs keeps seventy products and
  reuses them on its second build; against the earlier probe the test times
  out. Tests:
  `//loom/binding/c/test/target/cmd:specialization_test`
  (`FusionProductsAreSharedAcrossPrograms`, `FusionProductsGrowPastTheFirstTable`).
- **Phase 1 subview interval analysis in the launch graph:** the
  dependency analysis between two launches worked at the granularity of the
  buffer: a kernel's write to any byte of a parameter read as feeding, or
  conflicting with, any other kernel's access to the same buffer, so two
  kernels that each read and wrote their own half of one buffer took a
  vertical dependency they did not have. The body summary now records, for
  every parameter, the bytes its accesses reach: a hull over the accesses
  through views at constant byte offsets with static shapes, relative to the
  argument's own base in the buffer, and unknown for a parameter with any
  other access. In the conflict analysis of a pair, two accesses to one
  buffer whose ranges do not overlap neither feed nor conflict; an unknown
  range keeps the conflict; and an empty range touches nothing. The
  summarizer's view-region analysis already proves symbolic disjointness
  within a kernel; this brings the byte ranges to the launch graph, where
  the decision to fuse is made. Kernels on disjoint halves of one buffer
  now co-schedule on a combined grid as independent, while a second kernel
  reading what the first wrote in place keeps its vertical dependency with
  the stored value forwarded, and a view at an offset the lane derives, of
  unknown range, keeps the conflict. On an MI100 the disjoint pair and the
  in-place chain produced bitwise-equal results to references. The ranges
  are hulls of constant-offset, static-shape accesses, not per-access
  symbolic intervals, and a callee's ranges reach its caller through the
  merge of Part 0's sibling notes. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_disjoint`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 1 affine and strided memory-access proofs:** two accesses were
  proved to address the same element only by a canonical hash of their
  layout, so `4 lane + 2` and `(lane + 1) 4 - 2` were different elements
  and a shared load or a register forward between them was refused; and the
  fused-loop gate, which hands the first body's activation load to the
  second, required the induction variable alone to select the activation,
  since a lane-strided one might stride differently in the two bodies. An
  index expression is now read as a linear form over its leaves: the
  constant, the kernel's entry arguments, the launch coordinates and the
  induction variable of a loop, through sums, differences, products with
  constants, scales and multiply-adds with a constant factor. Two forms are
  equal when their constants agree and every coefficient does over the same
  leaf, two arguments being the same leaf when the launches pass the same
  value. The access proofs for shared loads and register forwards compare
  the forms of two top-level accesses as well as the layout hash, so that
  differently written but equal indices pair, and the fused-loop gate
  admits a lane-strided activation whose forms agree in the two bodies,
  which proves that both stride it alike. A division or remainder, a
  minimum or maximum, a bit operation, a product of two variables, a value
  another block argument carries, a load or a call leaves the fragment, and
  the proof falls back to the layout hash; accesses inside a loop pair only
  through the fused-loop gate, where the two inductions are one. Two
  projections whose activation indices are `8 lane + 4 k` and
  `4 k + (4 lane) 2` now run as one loop with one activation load per
  iteration, and two kernels whose load indices are the two spellings above
  share their load, while `4 lane + 1` and an index through a minimum stay
  apart. On an MI100 the fused loop and the shared load produced
  bitwise-equal results to references. Disjointness and overlap of views is
  the open interval item, and equivalence outside the linear fragment the
  open symbolic item. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_affine`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 1 specialization, predicate and aliasing coverage:** the host
  differential suite also covers command scalar specialization, kernel
  launch-config specialization, `scf.select`/`scf.if` predicates with guarded
  stores, and overlapping view arguments whose write crosses two launches.
  Test: `//loom/src/loom/transforms/kernel/test:command_plan_edge_cases_test`.
- **Phase 1 command-plan differential coverage:** the new
  `//loom/src/loom/transforms/kernel/test:command_plan_equivalence_test`
  executes standalone kernels and command plans through the host x86 task
  profile and compares both against independent semantic function oracles.
  Scenarios cover a plain copy, a dependent two-kernel plan with a private
  intermediate buffer, independent no-alias output kernels, and their
  standalone counterparts.
- **Phase 12 integer division reductions:** scalar and static-vector signed
  power-of-two division and remainder reductions cover 8-, 16-, 32- and
  64-bit carriers; floor and ceiling division lower to truncating division
  with a remainder-sign correction, and positive power-of-two floor divisors
  lower to an arithmetic shift. Tests:
  `//loom/src/loom/ops/scalar/test:divrem`,
  `//loom/src/loom/ops/vector/test:divrem`,
  `//loom/src/loom/ops/scalar/test/fold:rounding_division_test`,
  `//loom/src/loom/transforms/kernel/test:rounding_division_execution_test`.
- **Phase 12 bitfield, permutation and fused-arithmetic idioms:** static
  32-bit shifted-mask and left-shift/right-shift fields reduce to
  `bitfield.extractu`/`bitfield.extracts`; masked clear-and-OR insertion
  patterns reduce to `vector.bitfield.insert`; consecutive vector shuffles
  compose and inverse shuffles cancel; vector `fmai` applies the scalar
  zero-multiplier, zero-addend and unit-multiplier identities while keeping
  overflow flags. Tests:
  `//loom/src/loom/ops/scalar/test:bitfield_canonicalize`,
  `//loom/src/loom/ops/vector/test:bitfield_canonicalize`,
  `//loom/src/loom/ops/vector/test:shuffle_canonicalize`,
  `//loom/src/loom/ops/vector/test:canonicalize`,
  `//loom/src/loom/transforms/vector/test:bitwise_legalization`.
- **Phase 4 recurrent recognition:** kernel body summaries recognize a
  read-modify-write of one parameter inside a loop and the carried form with
  a load before the loop and a store after it, report the `recurrent` idiom,
  and keep the row-like fusion match class for those bodies. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_match`.
- **Phase 4 activation and normalization:** kernel body facts classify an
  additive activation residual and a reduction flowing through subtraction,
  multiplication, division, FMA, epsilon and inverse square root as distinct
  idioms without relying on symbol names; the fusion policy prioritizes the
  normalization idiom when an affine epilogue is present. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_match`.
- **Phase 12 CSE:** common-subexpression elimination hashes and compares the
  two operands of a commutative binary operation as an unordered pair, so
  identical expressions from inlined calls with swapped operands share one
  result while noncommutative swaps remain distinct. Test:
  `//loom/src/loom/transforms/cleanup:cse_test`,
  `//loom/src/loom/transforms/cleanup/test:commutative_cse`.
- **Phase 12 LICM:** entry-path PURE leaf operations hoist out of loops proven
  nonempty without speculation, preserving loop-carried semantics. Tests:
  `//loom/src/loom/transforms/loop/test:licm`,
  `//loom/src/loom/transforms/loop/test:licm_fact_identity`.
- **Phase 12 symbolic address simplification:** complementary symbolic
  additions and subtractions cancel without exact constants:
  `(x - y) + y -> x`, `x + (y - x) -> y`, `(x + y) - y -> x`,
  `(x + y) - x -> y` and `x - (x - y) -> y`. The original value type and
  facts are retained; non-complementary forms stay observable. Test:
  `//loom/src/loom/ops/index/test:adjacent_add`.
- **Phase 12 device differential qualification:**
  `tools/mi100/device_qualification.py` runs the eight gfx908 differential
  fixtures through `loom-test`, records fixture and binary hashes, and fails on
  any failed trial, expectation, skip, planning issue or xfail. A fresh MI100
  run passed all eight fixtures and 38 bitwise trials; the report is recorded
  in `tools/mi100/results/2026-12-28-device-qualification.json`. Test:
  `//tools/mi100:device_qualification_test`.
- **Phase 6 forwarding:** scalar and vector producer-store to consumer-load
  forwarding, multiple forwarded values, redundant-load elimination and dead
  producer-store elimination for intermediates proven private to a launch
  pair, in the command-plan fusion path. Tests:
  `launch_fusion_forward_multi.loom-test`,
  `launch_fusion_forward_private.loom-test`.
- **Phase 6 intermediate-allocation elimination:** the `launch-fusion` pass
  removes fused entry arguments unused by the body and predicates, rewrites the
  launch site to pass only the retained arguments, and erases dead private
  intermediate views and their allocation roots. Command-plan realization now
  performs the same pruning after a local dead-op sweep removes pure
  `view.assume`/`buffer.view` chains left behind by forwarding. Regression
  coverage checks the fused launch drops the middle arguments and that the
  command program reports `transient: none`. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_forward`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_forward_multi`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_forward_private`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_shared`.
- **Phase 7 vector broadcasts:** lane-access and vector-footprint recognition
  covers rank-1 vector loads and stores with one global or local x lane axis
  and zero trailing origins. Subgroup broadcasts emit directly; wider launches
  use a workgroup scalar-element staging view, with load-byte and storage
  estimates. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_broadcast`.
- **Phase 21 tuning framework:** `tools/mi100/kernel_tuning.py` extracts
  features from compile reports, generates a bounded deterministic schedule
  space (threads, vector width, unroll, pipeline depth, prefetch, split-K,
  matrix tiles, register budget, collective, memory space and layout),
  validates versioned tables, selects by measured gain with a deterministic
  fallback, and fits cost coefficients to measured observations. The compiler
  does not yet consume these tables. Test: `//tools/mi100:kernel_tuning_test`.
- **Phase 22 diagnostics:** compile reports expose the forwarded values and
  elided stores of each fusion decision, `loom/py/loom/reporting/compile_report_fusion.py`
  renders them, and `tools/mi100/dispatch_delta.py` joins predicted savings
  with observed pair deltas to report prediction error. Tests:
  `//loom/src/loom/target/reporting:format_test`,
  `//loom/py/loom/reporting:reporting_test`,
  `//tools/mi100:dispatch_delta_test`.
- **Phase 22 predicted resources, cost and memory:**
  `loom/py/loom/reporting/compile_report_resources.py` compares scheduled
  pressure peaks with final register counts and overhead and planned spills
  with materialized storage, stores and reloads. `tools/mi100/cost_model.py`
  reports calibrated predicted execution-cost breakdowns and identifies missing
  evidence. `tools/mi100/memory_delta.py` joins compile-report byte estimates
  with recorded counter deltas without conflating their bases. Tests:
  `//loom/py/loom/reporting:reporting_test`,
  `//tools/mi100:cost_model_test`,
  `//tools/mi100:memory_delta_test`.
- **Phase 5 instruction-mix costing:** `tools/mi100/cost_model.py` optionally
  weights the per-workitem instruction mix by scalar, vector, matrix, memory,
  conversion, control, register-move and other latency classes, scales the
  class breakdown by dispatch workitems, and retains the flat four-coefficient
  model as a fallback. Test: `//tools/mi100:cost_model_test`.
- **Phase 5 occupancy-tier costing:** the cost model optionally prices each
  residency constraint by resource name and independent tier, including VGPR,
  AGPR, SGPR and LDS, and adds the tier total to the dispatch breakdown. The
  per-constraint costs and uncosted resources stay explicit; the flat model
  remains the fallback. Test: `//tools/mi100:cost_model_test`.
- **Phase 5 register-pressure prediction:**
  `tools/mi100/register_pressure.py` fits per-class linear models from compile
  reports, predicting final allocated SGPR/VGPR counts from scheduled peak live
  units and reporting mean and maximum absolute error. A recorded fit on eight
  gfx908 Q8 projection reports gives 0.75 SGPR and 1.125 VGPR mean absolute
  error; the report is
  `tools/mi100/results/2026-12-29-register-pressure.json`. Test:
  `//tools/mi100:register_pressure_test`.
- **Phase 5 memory hierarchy and cache reuse:**
  `tools/mi100/memory_hierarchy.py` splits gfx908 L2 traffic into bytes served
  by cache (`TCC_HIT`) and bytes reaching DRAM (`TCC_MISS`, validated against
  the DRAM request counter and `FetchSize` at one 64-byte line per request),
  then fits per-level byte costs under the physical order
  `0 <= l2_hit_byte_ns <= dram_byte_ns` with an exact active-set solver. The
  recorded calibration on seven Q8 kernel and grid combinations lands on the
  `l2_hit_byte_ns = dram_byte_ns` boundary at 0.0011219 ns per byte with a
  6,484 ns intercept, so it reports `levels_separated: false` rather than
  inventing a cheaper cache level; two 40 MB dispatches measure 116 µs and
  69 µs, which no per-byte model separates. `estimate_execution_cost` consumes
  the tables, splitting dispatch-issued reads at the measured hit rate of the
  same kernel and grid and naming the basis (`row`, `function_default` or
  `default`). A combined `total_bytes` reports `memory_read_write_split` as
  missing, and kernels launched with runtime-dependent grids report
  `dispatch_workitem_count` missing, because the compiler records that count
  only for static workgroup counts. The report is
  `tools/mi100/results/2026-12-29-memory-hierarchy.json`. Test:
  `//tools/mi100:memory_hierarchy_test`.
- **Phase 5 synchronization and communication costing:**
  `synchronization_breakdown` in `tools/mi100/cost_model.py` prices execution
  barriers from the instruction mix and wait actions from the wait plan by
  kind (`full_drain`, `partial_wait`) and by wait counter, so waits on the
  `lds` counter, which synchronize workgroup communication through shared
  memory, are priced apart from `smem` and `vmem_*` global-memory waits. On
  the captured Q8 `gemv_q8_0_staged` report the per-counter rows reconcile to
  the wait plan's 33 actions per workitem, 24 of them `lds` waits, against 3
  barriers. Actions without a cost are listed as uncosted, never assumed free,
  and a missing barrier count or wait plan is reported as missing evidence. The
  table is supplied by tuning and has no recorded hardware calibration. Moving
  the module's `unittest.main()` block, which an earlier revision had left in
  the middle of the test class, made the two occupancy-tier tests and the
  three memory-hierarchy cost tests execute for the first time and exposed a
  grid lookup that ignored report-level workloads. Test:
  `//tools/mi100:cost_model_test`.
- **Phase 5 execution-frequency-weighted decisions:** every source row of the
  captured Q8 reports has an unknown execution count, because the projection
  loop bounds are runtime arguments, so the only real execution frequency is
  the measured dispatch count per kernel and grid.
  `tools/mi100/execution_frequency.py` joins those measured counts to
  per-dispatch costs, measured or predicted by `estimate_execution_cost`, which
  now accepts a measured `execution_count`. It reports each kernel's share of a
  step, the step-time ranking and every row whose step rank differs from its
  per-dispatch rank; joins are conservative and ambiguous or unweighted rows
  are listed with reasons. On the seven measured Q8 combinations
  (1,846.9 ms of dispatch time) `gemv_q8_0_staged` at grid 262144 is slower per
  dispatch than `gemv_q8_0_tiled`, but the tiled kernel runs 13,328 times
  against 6,664 and costs 43% more per step, moving it from fourth to third.
  Dispatch frequency is runtime information, so the compile-time fusion policy
  keeps its per-launch estimates; the weighting applies where the frequency is
  known. The report is
  `tools/mi100/results/2026-12-29-execution-frequency.json`. Test:
  `//tools/mi100:execution_frequency_test`.
- **Phase 5 automated calibration (still open):**
  `tools/mi100/calibration.py` joins measured kernels to compile reports by
  function and workgroup size, but only when every report of that function
  agrees on its per-workitem counts, and scales those counts to a dispatch by
  the measured grid. It reports which cost coefficients the joined evidence can
  identify before fitting, names collinear ones instead of fitting them to an
  arbitrary solution, and fits the base coefficients by exact non-negative
  least squares when the design has full rank. On the current captures it does
  not calibrate them: four of seven kernels join, the design has rank 3 of 4
  because the three `gemv_q8_0_staged` grids share identical per-workitem
  counts, and only `fixed_ns` is identifiable. `gemv_q8_0_tiled` and both
  `gemv_q8_0_longstaged` grids are ambiguous, since their reports were compiled
  for different K. The memory hierarchy and cache reuse do calibrate from the
  same summary. Closing the item needs captures with static dispatch grids from
  more than one kernel family. The report is
  `tools/mi100/results/2026-12-29-calibration.json`. Test:
  `//tools/mi100:calibration_test`.
- **Phase 5 general execution-time cost model:** the fusion policy's gain
  estimate is now one table-driven model instead of inline bands. Savings are
  the launch overhead a fusion removes, less grid-scale tail and imbalance
  costs, the barrier loss of a workgroup spanning several waves, and remap,
  guard and tiling priors, all selected by provider subgroup size, fusion
  kind, host thread count and match class through
  `loom_kernel_fusion_find_cost_model`; un-tuned classes keep one flat launch
  overhead. The gfx908 coefficients are the same measured per-occurrence
  deltas from 132 matched decode rank-steps, moved from code into the cost
  table as data, so every decision is unchanged and no performance gain is
  claimed; 53 fusion, command-plan and reporting tests pass as before. Two
  new policy tests pin the rows and each component's arithmetic. Test:
  `//loom/src/loom/analysis:kernel_fusion_policy_test`.
- **Phase 6 conversion folding across kernel boundaries:** forwarding a value
  through a fused kernel boundary pairs the producer's conversion before its
  store with the consumer's conversion after its load. When the consumer
  conversion exactly inverts the producer one, the fused body now uses the
  producer's original operand and keeps neither conversion: a narrowing
  recovers its operand only through an exact widening (`fptrunc` after
  `extf`, `trunci` after `extsi`/`extui`, or a bitcast pair), for scalar
  values and lane for lane for vectors. The rule stays with the scalar
  canonicalizer, which already folded such pairs inside one body, through
  `loom_scalar_conversion_inverse_source`; the builder plans the fold on the
  source bodies before cloning so a dead pair is never created, and skips the
  producer conversion only when its store is elided and nothing else uses
  the converted or loaded value. The lossy direction, a widening after a
  narrowing, is retained. Test: `//loom/src/loom/transforms/kernel/test:launch_fusion_conversion`.
- **Phase 6 precision-aware forwarding through reduced-width storage:** the
  reverse direction folds only on a proof. When the producer narrows a value
  that it just widened from the narrow type, that narrowing loses nothing,
  so a consumer that widens the stored value back recovers the widened
  operand directly even though a plain widening after a narrowing is not
  exact. The proof requires the narrowing and the widening it undoes to be
  free of subnormal flags and the consumer's conversion to be the same
  flag-free kind; a `scalar.fptrunc<ftz>` keeps the consumer's own widening.
  No source contract lets a deliberate narrowing be bypassed, so a narrowed
  value without the proof is still forwarded as stored. Through a private
  intermediate the elided store leaves the narrowing with no use, and the
  fused product keeps only the widening the consumer needs. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_conversion`.
- **Phase 7 general reduction-result forwarding:** a workgroup reduction
  stores its workgroup-uniform result at one element and the next kernel
  reads that element back in every lane. The register forward previously
  accepted a constant element only for a single-thread workgroup, because
  lanes could disagree about what the element holds. The body summary now
  records `output_uniform` when the single scalar store carries the direct
  result of an operation whose result is workgroup-uniform by contract
  (`kernel.workgroup.reduce` or a workgroup vote), and a single-workgroup
  pair with equal workgroup sizes then forwards each lane's own copy, which
  is the value any lane would reload. The observable store is kept. A
  lane-varying value stored the same way still fuses through memory with a
  workgroup barrier and a reload. The forward reaches both the portable and
  the gfx908 wave64 vertical providers. Per-workgroup results indexed by
  workgroup id are not yet recognized and stay with
  "Arbitrary lane-to-lane exchange recognition". Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_reduction`.
- **Phase 7 LDS lifetime sharing between fused operations:** lowering
  already packs two workgroup allocations into one range when a workgroup
  acquire-release barrier separates their access phases, but a fused kernel
  never had one between the producer's and the consumer's storage: the
  register-forward path inserted no barrier and the memory exchange inserted
  only a global one, which fences only global memory. The builder now
  inserts `kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)`
  between the two bodies of a vertical fusion whenever both carry workgroup
  storage, so every use of the producer's storage retires before the
  consumer's begins. The storage interference proof then shares the ranges
  and the arena holds the larger body's storage instead of the sum; the
  policy and the command-program report now cost a vertical fusion at that
  larger body, while a horizontal fusion runs both bodies at once and keeps
  the sum. Evidence: a single-workgroup pair staging 256 bytes each reports
  `workgroup_storage_bytes=256` and lowers to a 256-byte arena, where the
  same shape without the barrier lowers to 512. Dynamic storage still
  rejects. No occupancy gain has been measured on hardware. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_storage`,
  `//loom/src/loom/analysis:kernel_fusion_policy_test`.
- **Phase 7 barrier minimization across fused regions:** the seam between the
  two bodies of a vertical fusion now carries no redundant barrier. The
  builder tracks which workgroup and global acquire-release barriers the seam
  run provides: a producer's trailing barrier, with only pure ops after it,
  or a consumer's leading barrier, with only pure ops before it, separates
  the phases as well as an inserted one, so the exchange barrier or the
  storage-separating barrier is omitted when either exists; a global barrier
  never stands in for a workgroup one, because it fences only global memory.
  The consumer's leading barriers that the run already provides are then
  dropped, since only barriers and pure ops stand between them and an
  equivalent barrier. In a pair where the producer ends with a workgroup
  barrier, the consumer begins with one, or both, the fused product keeps
  exactly the original bodies' barriers, and lowering still packs the two
  256-byte storage phases into one range. The minimization is local to the
  seam; barriers inside a body are the source program's. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_barrier`.
- **Phase 4 equivalent-opportunity testing:** a gate test compiles six
  independently authored programs and compares the fusion decisions the
  compiler reports. Writing the test exposed that the structural identity was
  an order-sensitive fold over op kinds: two programs with the same names
  renamed, constants reordered and views built in another order received the
  same decision but different identities, contrary to the header's claim. The
  body summary now sums each op's canonical hash, which already existed for
  endpoint index classification and covers op kinds, attribute values, operand
  structure and the parameters an access reaches, with commutative operands
  sorted. Neither names nor the order of independent definitions change the
  identity; a different dataflow or constant still does. The gate test
  asserts that the reference and its independent spelling, and an addition
  with commuted operands, produce identical rows down to the hash, while an
  added operation, a distinct operand and a changed constant do not; it fails
  against the previous fold. The product cache never used the hash as
  identity, so no cached product changes. Tests:
  `//loom/src/loom/transforms/kernel/test:structural_equivalence_gate_test`,
  `//loom/src/loom/transforms/kernel/test:structural_equivalence`.
- **Phase 11 register-resident reuse across larger computational regions:**
  register forwarding required bodies with exactly one scalar store and one
  scalar load, and those counts included accesses to kernel-private workgroup
  storage. A kernel that staged its tile through LDS before writing the
  intermediate could therefore never forward; the pair fell back to the
  memory exchange and the intermediate round-tripped through global memory
  behind a barrier. The body summary now counts only the accesses that reach
  a kernel parameter, plus any access whose root cannot be traced, and the
  forwarded load is the body's first load before any store, so a later load
  from private staging no longer replaces it. The builder binds only the
  accesses the analysis recorded as parameter endpoints and clones private
  staging as is; the command-plan path now passes its plan-analysis summaries
  into the builder, whose synthetic sites carried none. A single-workgroup
  pair staging 256 bytes each now reports `exchange=1` with three arguments,
  keeps the observable store and the separating workgroup barrier, and still
  lowers to one shared 256-byte range. The scope is straight-line bodies: the
  production `gemv_q8_0_staged` body contains loop control flow, is not
  single-block and remains out of reach. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_storage`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_barrier`.
- **Phase 7 shuffle and permutation selection:** the lane access
  classification now recognizes two permutations of the local lane in a
  consumer's index: a reversal, a constant minus the lane, and an xor of the
  lane with a constant. A candidate becomes a permuted exchange when a
  single-workgroup producer writes each lane's element and the consumer reads
  the element of a permuted lane, which requires the reversal constant to be
  the last lane and the xor constant to lie below a power-of-two width. On a
  wave64 target with the workgroup exactly one subgroup the policy selects a
  subgroup shuffle, which the builder emits from the forwarded value: the
  reversal names the source lane in index mode and the xor uses the xor mode
  with the constant itself. The exchange lowers to one hardware
  `ds_bpermute_b32` with no storage and no barrier. A permuted index is never
  treated as a lane-to-lane forward, a 128-lane reversal across two subgroups
  is not selected, and a constant that leaves the lane range unpermuted keeps
  the memory exchange. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_shuffle`.
- **Phase 6 epilogue fusion:** the general register forward refused a single
  scalar binding unless a vector was involved, so a consumer that loaded a
  bias, a scale or a residual of its own next to the intermediate could never
  forward and its epilogue went through memory. A single scalar binding is as
  sound as several under the conditions the path already checks: identical
  geometry, a matching footprint, every other read of a producer-written
  buffer bound and no consumer store into one. Relaxing it keeps an
  activation, bias, scaling and residual epilogue in registers, lets a
  normalization consume a forwarded workgroup reduction through `rsqrt`, and
  with the private intermediate elided feeds a `vector.table.quantize` and
  `vector.bitpack` epilogue straight from the producer's vector. Two hazards
  surfaced while relaxing it and are now guards with regression fixtures: a
  consumer that stores into a buffer the producer also writes would interleave
  its store with other workitems' producer writes once the launch boundary is
  gone, so such a pair keeps the memory exchange and its barrier; and a
  lane-varying store to one element that every lane reads must not be
  forwarded, since forwarding hands each lane its own value where the reload
  picked a winner, so a binding between two constant elements now requires a
  workgroup-uniform store. The first fusion example, a workgroup-indexed copy
  chain, now forwards and its golden changed accordingly. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_epilogue`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_write_conflict`.
- **Phase 7 workgroup-local intermediate allocation:** a memory exchange
  through a private intermediate wrote and read it in global memory behind a
  barrier even though nothing outside the pair could observe it. The
  classifier now walks both launches' intermediate arguments through their
  view chains to one allocation, requiring every use of every chain value to
  be one of the two launches or a chain op, no memory-space assertion and a
  static byte length; the policy moves the intermediate into workgroup
  storage when its frame fits beside the larger body's storage, and the
  builder allocates it there and maps both bodies' intermediate arguments to
  it, so the entry loses the intermediate and the command program loses its
  transient allocation. On a pair whose consumer reads its own element and the
  mirrored one, which keeps a materialized exchange, the fused kernel lowers
  to one `ds_write` and two `ds_read` with a single rendezvous, and only the
  input load and output store reach global memory. An observable intermediate
  and one of 256 KiB, beyond the target's workgroup storage, stay in global
  memory. In the command-plan path the decision travels with the row, since
  the apply pass only re-classifies the pair, and the product cache key
  gained a word for the storage choice; its slot array was sized by a literal
  and overflowed until a static assert tied the two together. No speedup has
  been measured on hardware. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_local`.
- **Phase 8 shared reduction traversal:** two kernels that reduce the same
  input, a sum and a maximum of one row, fused only as a combined grid in
  which each workgroup loaded the row for its own body. The shared-load
  exchange excluded any body with a collective. The shared-load condition no
  longer does: the fused workgroup runs both bodies in sequence and each
  collective converges on its own, so the row is loaded once and each
  reduction consumes that load, for scalar and vector payloads alike. Shared
  vector loads were never realized before, since the classification counted
  only scalar loads and the builder captured only a scalar load's result;
  both now accept a vector load. A scan shares the traversal the same way. An
  explicit barrier still keeps the combined grid, where each workgroup places
  its own rendezvous.
  Test: `//loom/src/loom/transforms/kernel/test:launch_fusion_reduction_share`.
- **Phase 8 shared weight decoding:** with the traversal shared, two kernels
  that decode the same packed row each still ran their own decode, since the
  shared-load exchange forwarded only the loaded value. The fused-kernel
  builder now reuses pure ops across the two bodies: while the first body is
  cloned, every op the cleanup CSE pass would reuse whose operands all map to
  tracked values is remembered; while the second body is cloned, an op with
  the same kind, attributes, result types and operands takes the earlier
  results instead of recomputing them. Tracked values are the results of
  remembered ops and the values the consumer receives in place of its own
  load. A pair that takes the low nibble of each byte of a row and reduces
  the decoded values by sum and by maximum now loads and decodes once; on
  gfx908 the fused kernel lowers to one `global_load_ubyte`, one
  `v_cvt_f32_u32`, and two reduction trees that both start from the decoded
  value. The eligibility is the cleanup pass's own predicate rather than a
  local trait mask: the first version of this change hand-rolled the mask,
  accepted a workgroup reduction as pure because collectives carry no memory
  flags, and mapped the consumer's reduction onto the producer's; a
  generated-program test caught it before any commit. Collectives, loads and
  contextual ops are never reused, duplicates inside one body are left alone,
  and the table stops one entry short of its capacity so a long body forgoes
  reuse instead of hanging. In the module pass, fused clones reuse the first
  body's constants and lane ids, which removed the `$NN` disambiguators from
  three goldens of `launch_fusion.loom-test`. On an MI100 the fused kernels
  for the decode pair, the scan-and-reduce pair and the existing shared-input
  pair produced bitwise-equal results to their reference functions. No
  speedup has been measured on hardware. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_decode_share`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_reuse_test`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 8 reuse of computed quantization scales:** a dequantization kernel
  loads a weight and a scale, so the shared-load exchange, which required
  exactly one parameter load per body, never applied to it; such a pair fused
  only as a combined grid in which each workgroup loaded both. The
  shared-load rule now pairs every parameter load of the consumer with a
  distinct producer load of the same footprint, projection, indices and
  element shape alike, for the same actual argument. The pairing must cover
  every parameter load of both bodies, neither body may write the paired
  buffers, and a candidate carries at most eight bindings. It follows the
  footprint rather than the order of the loads. The builder gives each
  producer load's result to the consumer's load of the same footprint. The
  decision travels in the candidate beside the store-to-load bindings, since
  the apply pass derives store elision from those; the builder takes one
  options struct in place of two entry points, and the product cache key
  gained the shared loads' hash. A pair that takes the low nibble of each
  byte of a row, multiplies it by a per-lane scale and reduces by sum and by
  maximum now loads the weight and the scale once and scales once; on gfx908
  the fused kernel lowers to one `global_load_ubyte`, one
  `global_load_dword`, one `v_cvt_f32_u32`, one `v_mul_f32` and two
  reduction trees, and the report counts 320 spared bytes for the 64-lane
  pair. A kernel that reads a different set of elements keeps the combined
  grid. On an MI100 the fused kernel produced bitwise-equal results to its
  reference. No speedup has been measured on hardware. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_scale_share`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **A pre-existing miscompile found on the way:** pairing loads by footprint
  hash exposed that the canonical hash identifies an entry argument by its
  ordinal alone, and the vertical store-to-load bindings compared only the
  actual argument of the view root. A producer storing at `mid[off + lane]`
  and a consumer loading at `mid[off + lane]` with different offsets passed
  through the same parameter were paired by the module pass, which forwarded
  the stored value in place of a load from rows the producer never wrote.
  Each endpoint now records the entry arguments its index expressions and
  view offsets read, and a pairing requires the same actual argument for
  every one of them; a footprint the walk cannot resolve is not paired. The
  command-program path had kept a memory exchange for that shape, so the
  device path was not exposed. With the footprint pairing in place the
  shared load also recognizes loads indexed by a workgroup id, which the
  lane-access rule could not classify: a row copy launched twice now loads
  each row once. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_index_arguments`,
  plus the `offset_argument` scenario of `fusion_execution_test` (device).
- **Phase 8 fusion involving three or more operations:** three kernels that
  read the same row produced three candidate pairs of which the selection
  took one, so the plan dispatched a lone kernel beside a fused pair. The
  pair mechanism already composed, since a fused kernel is itself a kernel
  the same analysis pairs with a neighbour, so both paths now repeat their
  round until a round fuses nothing. The module pass loops its graph build,
  selection and rewrite; the command-program realization loops its dispatch
  collection, evaluation and rewrite, lets a dispatch that survived keep the
  class the round before resolved so nothing is published twice, and adopts
  each fused product as a borrowed class of its entry so the next round can
  pair it with a neighbour. The report keeps every round's rows with site
  ordinals that count the rounds before them, and a product that a later
  round fused again is dropped rather than compiled or shipped, its rows
  saying so. Three readers of one row now dispatch once with one load and
  three stores; a three-stage chain through two private intermediates
  dispatches once, and through the module pass it forwards both links in
  registers with no barrier. Four dispatches of two maps of two buffers
  collapse to one combined grid. Each round re-evaluates every pair of the
  dispatches that remain, so compile time grows with the rounds; a round
  that fuses removes a dispatch, which bounds the rounds by the dispatch
  count and by a cap of sixteen. On an MI100 the fused three-reader kernel
  and the fused three-stage chain produced bitwise-equal results to their
  reference functions. No speedup has been measured on hardware. Through the
  command program the chain first fused as two memory exchanges with
  barriers; the note below records why and the fix, after which both links
  forward in registers there as they do through the module pass. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_rounds`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_shared`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Register forwarding through assumed buffers:** on the command-program
  path a chain link through a private allocation fused as a memory exchange
  while the module pass forwarded the same link in registers. Three causes,
  all to do with the alignment assumptions the materialized kernels carry on
  their buffers. The lane-access proof recognized a view of an entry argument
  or of a zero-offset projection of one and nothing behind an assumption, so
  the simple forward saw an unknown root; it now resolves the argument
  through assumptions that name the same buffer or view, which is what an
  alignment, aliasing, memory-space or duplicate assertion does. The
  footprint hash and the argument-dependence walk mixed in every operand of
  a multi-result assumption, so a buffer assumed beside a companion hashed
  differently from the same buffer assumed alone and the general bindings
  refused the pair; only the operand paired with a result counts now. A dead
  result of such an assumption kept an argument alive after forwarding
  removed its only use; the pruner rebuilds the assumption with the pairs
  whose results survive, in the fused kernel and in the command for the
  intermediate that reached the launches through an assumption, so the
  allocation falls away too. The view-root tracer now shares the one walk
  that defines the projection chain instead of carrying its own copy. A
  three-stage chain through two private allocations now forwards both links
  in registers on the command-program path, with one dispatch of three
  arguments and the one transient the first product still stores, where it
  took two memory exchanges, two barriers and two transients. Without the
  operand fix a producer that assumes its buffer beside another and a
  consumer that assumes its own alone take a memory exchange with a
  barrier. On an MI100 the fused chain produced bitwise-equal results to its
  reference. No speedup has been measured on hardware. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_assumed_buffers`,
  plus the `chained_stages` scenario of `fusion_execution_test` (device).
- **Phase 7 arbitrary lane-to-lane exchanges:** the shuffle recognized two
  permutations of the lane range, a reversal and an xor with a constant, and
  proved each a bijection over the launch width. An index-mode subgroup
  shuffle gathers from any lane, so it needs less: that the index be a
  function of the local lane alone and of non-negative constants, and that
  it stay below a known bound for every lane whatever the launch width. The
  lane-access proof now yields such a bound for a constant, for a remainder
  by a positive constant, an op defined for non-negative values only, and
  for a minimum of two bounded values; a kernel argument, a loaded value or
  any other operation leaves the proof. The classification accepts the
  exchange when the bound is at most the workgroup's lanes and the target
  promotion holds as before, and the builder emits the shuffle in index mode
  with the consumer's own index, which the fused body computed before the
  load. A consumer reading the element of lane modulo 32, the upper half of
  a wave gathering the lower half's values, of lane min(lane, 10) or of one
  fixed lane each fuse to one dispatch with the intermediate's argument
  gone, and lower on gfx908 to one `ds_bpermute_b32` with no barrier and no
  global load. A remainder by 128 in a 64-lane workgroup and an index read
  from memory both keep the memory exchange. On an MI100 the three fused
  kernels produced bitwise-equal results to their references. No speedup has
  been measured on hardware. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_gather`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 7 selection between registers, shuffles and workgroup storage:** a
  permuted exchange became a subgroup shuffle only when the workgroup was
  exactly one wave64, and any wider workgroup fell straight back to global
  memory, although workgroup storage carries a broadcast across waves
  already. The policy now selects in order of cost: the shuffle within one
  wave of the target's subgroup size, then a permutation through workgroup
  storage when the staging fits beside the bodies' storage, and only then
  memory. The builder extends the broadcast's staging: every lane stores its
  value at its lane behind one workgroup barrier, and each reads the element
  its own index names, the consumer's index computed before its load, which
  for a vector payload lies at the named lane's origin. A reversal in a
  256-lane workgroup fuses with one kilobyte of staging, in a 1,024-lane
  workgroup with four, and a lane-pure gather and a vector reversal move the
  same way; on gfx908 the exchange lowers to one store into workgroup
  storage, one rendezvous and one read, with nothing loading the
  intermediate from global memory. The shuffle fixture's control of a
  128-lane reversal, which kept its two dispatches for this reason, now
  fuses with 512 bytes. A control with 1,024 lanes of 32 values each needs
  128 KiB and does not fit; the exchange keeps its buffer and the cost model
  prices the sixteen-wave memory exchange above the launch it saves, so that
  pair still keeps its two dispatches. On an MI100 the fused four-wave
  reversal produced bitwise-equal results to its reference. No speedup has
  been measured on hardware, and the exchange is costed by the broadcast's
  constant. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_permute`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_shuffle`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 quantization pipeline recognition:** quantization was
  recognized by counting conversion operations, so any float widening made
  a matrix or dot body a quantized contraction, an f16 GEMM included, and
  no loop contraction was ever one; the fixture's own projection over
  integer weights with f16 scales read as a plain contraction. Pipelines
  are now followed as dataflow. A dequantization pipeline is a value
  loaded in a packed or integer representation and converted to float: an
  integer-to-float conversion of a loaded value, a float widening of a
  codebook lookup, or a decode whose result is already float with its scale
  as an auxiliary operand. Its scale is what the decoded value multiplies,
  found through the extracts and splats that move it, a constant operand
  over a loaded one, and the summary says whether the conversion sits in a
  loop. A quantization pipeline is a store to a parameter of a value that
  narrows from float, or an encode of float lanes, behind a scale; the
  summary records a rounding, a clamp against a constant bound and the
  packing on the way. Bodies that are not contractions take a
  dequantization or a quantization idiom, and they pair with any row-class
  body as an elementwise body does. A matrix, dot or loop body with either
  pipeline is a quantized contraction. The report row gains the two
  pipelines after its outcome, and only when a body has one, so every other
  row reads as before. The packed signed-byte dot with f16 scale of the
  checked benchmarks reports one pipeline with a loaded scale; the f16 dot
  beside it reports none; a vertical pair that decodes packed bytes to
  scaled floats and then doubles, rounds, clamps and narrows them for a
  byte store fuses with the epilogue reading the decode's registers, one
  dispatch and nothing transient, and on an MI100 produced bitwise-equal
  floats and bytes to a scalar reference. Recognition only: no body is
  costed by its pipeline yet, a quantized pair keeps the contraction or row
  match it had, and no speedup has been measured. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_quantization`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 loop-contraction recognition:** a kernel that computes one row
  of a matrix-vector product, a loop that multiplies the activation by a
  weight row and accumulates, was filed as row-elementwise work, the class
  of an elementwise map, and matched as a row-elementwise chain. The body
  summary now recognizes the contraction: every value the loop carries
  forward is a product of two loads added to it, or a fused multiply-add
  with it as the addend; each load reads a kernel parameter at an index
  that follows the induction variable, through pure ops, so a decoded or
  rescaled weight counts and a load from private staging does not; and each
  loop result reaches a store to a parameter, through a short pure epilogue
  such as a bias. The summary keeps the trip count when the bounds and step
  are constants, the activation and weight parameters, and whether the
  weight index follows the lane. Two contractions match as a
  loop-contraction chain. Beside another row-class body a contraction keeps
  pairing as a row-elementwise body, so a projection and its epilogue keep
  the match and the providers they had, and on gfx908 a contraction provider
  mirrors the row-elementwise one. No fused body changes, which the upstream
  package gate confirms for the production pairs. The staged Q8 GEMV is not
  a straight-line loop: an `scf.if` guards its body and it decodes weights
  through called helpers into workgroup storage, so it is not recognized.
  Complete GEMV and GEMM structural recognition therefore stays open, along
  with nested or tiled GEMM loops and contractions that live in callees.
  Test: `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`.
  The same served benchmark found the recognizer aborting the compiler when
  it reached, through the pair evaluation a fusion mode performs on every
  body, a loop that carries several values and updates one of them by an add
  that does not involve that carry: it took the operand that was not the
  carry and, when neither was, looked up an invalid value. Such a yield is
  now not a contraction, and the body files as row-elementwise. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_two_carries`, plus
  the `two_carries_execution` scenario of `fusion_execution_test` (device).
- **Phase 4 cooperative contraction recognition:** the block-unrolled Q8 GEMV
  of the HIP-shaped corpus splits one row's blocks across eight lanes of a
  workgroup, accumulates a dot of decoded, scaled weights into the carried
  value from a lane-dependent lower bound, reduces the sum across the
  workgroup and stores it under a lane-zero guard, reading each weight word
  through the byte offset of a one-word view. None of that was recognized:
  the accepted accumulations were a product added to the carried value and a
  fused multiply-add, a load followed the induction only through its
  indices, and the result had to reach its store through pure operations.
  The recognizer now accepts a dot product accumulating into the carried
  value, a load placed by its view's byte offset, and a result reduced
  across the workgroup or a subgroup before its store, which may sit under a
  lane guard. When both loads follow a launch coordinate the lanes split the
  sequence, and the operand decoded from a packed field is taken as the
  weight. The summary records a cooperative contraction and a lane-strided
  activation, and the report names both. Fused loops hand the first body's
  activation load to the second, which reads the same element only when the
  induction variable alone selects it; that contract is now enforced rather
  than assumed, so two such projections co-schedule on a combined grid but
  their loops stay apart, and the fused-loop fixtures, whose activations
  read by the induction alone, fuse as before. A straight-line projection
  accumulating a dot fuses its loops. On an MI100 the two-dimensional
  cooperative pair on its combined grid, the constant-bound pair and the
  fused dot pair produced bitwise-equal results to scalar references under
  inputs whose sums are exact in any order. The staged Q8 GEMV, with its
  guard, its callees and its workgroup window, is still unrecognized, and
  fused loops for lane-strided activations, which need a proof that two
  bodies stride the activation alike, remain open; no speedup has been
  measured. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_cooperative`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 analysis through callees:** a kernel body that called a local
  function read as opaque memory to the summary, since a call has memory
  traits but no view to trace, so no pair containing it fused; the top-two
  routing kernel of the checked benchmarks, whose selection lives in an
  inline helper, was rejected as opaque on the command path and kept its two
  dispatches. The command plan inlines configuration helpers in command
  roots, not kernel bodies, so nothing opened the call before launch fusion.
  A local function is now summarized over its own arguments and merged into
  its caller: each argument the callee reads or writes is placed through the
  call's operand, so an effect on a buffer the caller passes lands on the
  caller's parameter and one on a private allocation lands nowhere; its
  counts and flags are added, and the body records that it calls. A callee
  that cannot be followed or placed, or that is itself opaque, leaves the
  body opaque as before, and nesting is cut off after four levels, so a
  recursive callee is not followed. The fused product is the kernel's
  reachable closure, so a fused kernel keeps its calls and the product
  carries their definitions. Forwarding exchanges pair the accesses they can
  see, so a body that calls keeps its launch boundary for them and only
  co-schedules; on an MI100 the routing pair with its calls intact ran as
  one combined dispatch and produced bitwise-equal routes, scores and rows
  to a reference through the same helper. Loops, contractions and recurrent
  updates inside callees are not yet recognized through the call, and no
  speedup has been measured. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_routing`.
- **Phase 4 routing, top-k and scatter recognition:** routing was followed
  only as the gather and scatter operations of the vector dialect, and a
  load or store at an index that a load produced was filed as elementwise
  work; a running best with its identifier, compared and selected step by
  step, was elementwise work too. Routing is now followed as dataflow. An
  access at an index that a load, a selection or a call produced is a routed
  gather or scatter, through its indices or the byte offset of its view. A
  comparison that drives several selections at once, one of them moving a
  value the comparison read, over values that are not both constants, is a
  selection update; the updates linked through the values they track form a
  chain, counted with the updates. A product of a routed load and a loaded
  weight inside a loop is a routed accumulation. The summary records these,
  the report names them after the quantization pipelines, and bodies take a
  routing or a top-k idiom, with scatter extended to routed stores; a clamp
  built from selections against constants is none of them. The top-two
  routing kernel reads as routing with two routed gathers and eight
  selection updates in four chains, one per call, or in one chain once
  inlined; the routed combine loop of the checked benchmarks, which gathers
  an expert's row by a loaded identifier under a validity guard and scales
  it by a loaded weight, reads as routing with one gather and one
  accumulation; a store by a loaded identifier reads as scatter; and an
  unrolled argmax over loaded scores reads as top-k, one chain of three
  updates. Each pairs as row-class work. On an MI100 the routing pair, the
  combine pair and the scatter pair each ran as one combined dispatch and
  produced bitwise-equal results to references. Sort-based or approximate
  top-k, expert grouping and callees that are templates are not recognized,
  nothing is costed by these facts yet, and no speedup has been measured.
  Tests: `//loom/src/loom/transforms/kernel/test:launch_fusion_routing`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 contractions through callees and unrolled dots:** the staged Q8
  GEMV's contraction is not a loop. Its row sums call a block dot per round,
  and that block dot is straight-line: two staged words decoded to four
  signed bytes, multiplied against four activation lanes through fused
  multiply-adds and scaled once by the block's f16 scale. Nothing recognized
  a straight-line dot, so the kernel read as a row reduction with twelve
  decoded loads and no contraction. A chain of fused multiply-adds, or of
  adds of products, whose terms are lanes of two vectors is now an unrolled
  dot; it counts as a dot to the idiom, the summary keeps its length, and
  records whether its weights were decoded and whether a loaded or constant
  scale multiplies its result. A converted lane that becomes a term of a
  dot carries its scale at the dot's end, so the pipeline's scale is found
  through the chain. A loop contraction inside a callee is the caller's: the
  helper's result may be returned rather than stored, its two parameters are
  placed through the call's operands, and when its weight index reads an
  argument the caller fills with a launch coordinate the weights follow that
  coordinate; the loop stays in the callee, so no fused loop is built from
  it. The staged Q8 GEMV now reads as a quantized contraction with twelve
  four-term decoded dots scaled by loaded scales and twelve scaled
  pipelines. A GEMM spelled as nested loops, its contraction inside a row
  loop, aborted the pass with an internal error when paired, because the
  builder searched the body block for a loop that sits in another; a nested
  loop now has no ordinal and the pair co-schedules with its loops apart. On
  an MI100 the straight-line block dot pair, a miniature of the staged
  structure with a workgroup window behind a barrier read by a helper, and
  the helper-loop projections each ran as one combined dispatch and produced
  bitwise-equal results to references. The long-staged variant streams
  weights through a loop in the kernel while each product is a callee's dot
  and the activation slice is held in registers, a shape the contraction
  model does not fit; complete GEMV and GEMM recognition stays open for it,
  and no speedup has been measured. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_callees`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 GEMV and GEMM structural recognition, closed:** the long-staged
  Q8 GEMV streams its weights through a loop in the kernel while each
  product is a callee's dot: every round loads the activation slice for the
  iteration and calls the block dot on a slot of the workgroup window; the
  accumulators go into the window and the waves reduce them. The contraction
  recognizer required the accumulated product to be a multiply in the loop
  and the result to reach a store to a parameter. A term that is a call's
  result now names the callee as the product when the callee computes a dot
  and the caller passes it an activation loaded for the iteration; the
  weights are the callee's buffer reads, placed through the call at the
  window, so the report says the weights are staged. A loop result stored
  into a private buffer that the body reads back, as a reduction staged
  through workgroup storage, reaches its output. Both decode kernels of the
  library now name their contraction: the staged kernel as twelve unrolled
  block dots scaled per block, the long-staged as a loop over callee dots
  with the weights staged and the activation strided by the lane. With the
  straight-line, dot-accumulating, byte-offset, cooperative, nested and
  callee-resident forms before it, the body summary recognizes a
  matrix-vector product in each shape the decode path is written in, and a
  matrix product per lane as nested loops or as matrix operations. On an
  MI100 a miniature of the streaming shape, its loop over a helper's dot on
  a workgroup window and its result read back, ran as one combined dispatch
  and produced bitwise-equal results to a reference; the same loop around a
  helper with no dot accumulates no contraction. Structural recognition
  names the shape and its operands; it chooses no implementation, tile size
  or provider, which the selection items own, and the module pass cannot
  resolve the grid the production kernels compute through a helper, which
  the command path inlines first. No speedup has been measured. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_callees`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 4 shared-input projection recognition across differing geometry:**
  the classifier, which alone sees both launches' actual arguments, marks a
  horizontal pair as a shared projection when both bodies are lane-varying
  contractions, their activation parameters receive the same actual
  argument, and their reduction dimensions agree, as equal constant trip
  counts or as two unknown ones. Their grids may differ. The flag travels
  with the candidate, the realization row and both report formats, and the
  module pass reports it beside each body's contraction facts. A 64-row and
  a 128-row projection of one activation are recognized across grids of
  1x1x1 and 2x1x1 while they co-schedule in one launch of three workgroups;
  two projections of different activations are not. The recognition changes
  no generated code by itself: each body still reads the activation inside
  its own loop. The note on fused loops below records how projections of one
  geometry come to share those reads, and what remains for differing
  geometry. Test:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`.
- **Phase 8 fused loops for shared projections:** two projections of one
  activation co-scheduled in a combined grid, each workgroup loading the
  activation inside its own loop. When the two contractions have the same
  constant loop bounds and step and the same workgroup geometry, the fused
  workgroup now runs them as one loop: it takes the first body's bounds and
  both bodies' carried values, holds the first body's loop body and then the
  second's with the activation load replaced by the first body's, and yields
  both accumulators. Each accumulator sees its operations in its original
  order, so the results are bitwise those of the separate loops. The second
  body's pure preparation is reused, and inside the loop its index
  arithmetic matches the first body's, since the loop's own arguments and
  the values computed before it are known there. The fused kernel keeps the
  first body's grid and drops the second body's activation argument, and the
  report counts the spared activation loads, 65,536 bytes for a 64-lane
  pair over a 256-element reduction. Because a fused loop may carry several
  accumulators over different weight matrices and still be recognized as a
  contraction, the rounds compose: three projections of one activation, as
  query, key and value are, fuse into one loop with three accumulators and
  one activation load per iteration, with one dispatch of seven arguments.
  A shorter reduction, a different lower bound, a store inside the loop body
  or different workgroup sizes each keep the pair on the combined grid; the
  first two are not even recognized as one projection pair when the trip
  counts differ. On gfx908 the lowering unrolls the loop by four, with one
  activation load per iteration serving both products and no barrier. The
  backend already fuses adjacent loops of one trip count within a kernel,
  so the gain is in bringing two separately launched kernels' loops
  together, which nothing else does. On an MI100 the fused two- and
  three-projection kernels produced bitwise-equal results to references
  computing every dot product separately. The exchange is costed by the
  same constant as a shared load, no speedup has been measured on hardware,
  and the scope is straight-line loop bodies reading kernel parameters: the
  staged production kernel, guarded and staging through workgroup storage,
  does not qualify. Projections whose output rows differ in number are the
  subject of the next note. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_loop_fusion`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Phase 8 differing output geometry with common reduction dimensions:** a
  projection with 64 output rows and one with 128 read the same activation
  over the same reduction dimension, but their grids differ, and loop
  fusion required one geometry. With one-dimensional grids the fused kernel
  now dispatches in the larger grid and branches on the workgroup id: the
  workgroups the two launches share compute a row of both and run the fused
  loop, and the workgroups beyond the smaller grid run the larger
  projection's own loop as it was. Each body keeps its own row mapping, the
  larger projection still receives the activation for its lone branch, so
  the entry keeps six arguments, and the report counts the spared
  activation loads over the shared workgroups alone. The order of the pair
  decides which body the lone branch holds, and both orders fuse. When the
  larger projection spreads its rows over a second grid dimension the
  workgroups do not line up one to one, and the pair keeps the combined
  grid. On gfx908 the fused kernel lowers to a workgroup-id guard between
  the fused loop and the single one, with no barrier. On an MI100 the fused
  kernel produced bitwise-equal results to a reference computing both
  projections separately. No speedup has been measured on hardware. Tests:
  `//loom/src/loom/transforms/kernel/test:launch_fusion_loop_fusion`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_contraction`,
  `//loom/src/loom/transforms/kernel/test:fusion_execution_test` (device).
- **Dispatch geometry attribution:** `tools/mi100/dispatch_delta.py` labeled an
  exactly matching command-program dispatch `partial-static` and could never
  emit `command-direct-exact`, because command records carry no workgroup
  size and the exact branch required both grid and size. A command program is
  authoritative on the grid alone, so exactness now depends on the grid for
  command source. The three `GeometryAttributionTest` tests had never executed
  under Bazel because the module's `unittest.main()` block sat before the
  class; the block now ends the file, one self-inconsistent ordering assertion
  was corrected to the event-order contract, and the target runs 19 tests
  instead of 16. Test: `//tools/mi100:dispatch_delta_test`.
- **Phase 22 fallback explanations:** the compile-report show view aggregates
  fallback and rejection reasons across fusion, boundary projection, memory,
  residency, scalarization, economics, suggestions, subgroup access, bank
  service, native layout, target legalization, target insertion and target
  capability families. Each row retains the producer's reason and evidence
  path; wait reasons stay in their dedicated view. Test:
  `//loom/py/loom/reporting:reporting_test`.
- **Phase 22 implementation alternatives:** fusion decisions now enumerate the
  capable providers other than the selected one. Module-pass report details
  include the match, selected provider, alternative count and names;
  command-program rows and JSON/text carry `alternative_provider_count` and
  `alternative_providers`; the Python fusion view exposes per-row alternatives
  and `candidates_with_alternatives`. Tests:
  `//loom/src/loom/analysis:kernel_fusion_policy_test`,
  `//loom/src/loom/transforms/kernel/test:launch_fusion_broadcast`,
  `//loom/src/loom/target/reporting:format_test`,
  `//loom/py/loom/reporting:reporting_test`.
- **Fusion prefill profile and policy:** a gfx908 dispatch profile of
  `--launch_fusion=off` versus `both` on `ep4r46` attributed the prefill
  regression to horizontal row-reduction epilogues whose source grids had more
  than one non-unit dimension, while one-dimensional decode Q8 GEMV pairs and
  other match classes improved. The gfx908 policy now rejects that
  multi-dimensional reduction-epilogue class and keeps one-dimensional
  reduction pairs eligible. A fresh A–B–B–A crossover still selected `off`:
  decode improved 2.66% and prefix decode 1.83%, but prefill regressed 0.45%
  and prefix prefill 0.47%. The repeatable-fusion-gain item remains open. The
  profile and crossover evidence are in
  `tools/mi100/README.md#prefill-fusion-profile`. Test:
  `//loom/src/loom/analysis:kernel_fusion_policy_test`.
- **Phase 18 overlap recheck:** a fresh `tune_fusion.py --modes overlap`
  crossover on `ep4r46` selected `off`. Concurrent dispatch grouping reduced
  every rate: decode 0.9945, prefill 0.9930, warmed decode 0.9989, prefix
  prefill 0.9926 and prefix decode 0.9968. The overlap mode remains opt-in and
  is not profitable for this workload; the concurrent-dispatch item stays
  open. Evidence: `tools/mi100/README.md#concurrent-dispatch-recheck`.

- **Phase 2 pass controls:** every pass in a target pipeline can be omitted by
  key through the pipeline options, the `loomc_disabled_pass_options_t`
  option-chain descriptor and `--disable_pass` on `loom-opt`, `loom-run`,
  `loom-benchmark` and `loom-serve`. The pipeline builder filters the built
  pass IR once, so the main, called and worker pipelines are covered together
  with the `pass.if_changed` body a removed pass triggered, and a key the
  pipeline never runs fails the request. A key of the form
  `combine.<provider>` removes no pass: it sets a `disable-providers` option
  on every combine run, and the pass composes its pattern registry without
  that provider, rejecting a name that matches none. The compiler names its
  transformations as passes and as the six source-combine providers, so that
  is the granularity these controls reach; individual patterns inside a
  provider stay together. The keys also join the serving compilation identity
  and the native domain key. Tests: `//loom/src/loom/target:pipeline_test`,
  `//loom/binding/c/test:target_test`, `//loom/src/loom/pass:builtin_registry_test`,
  `//loom/src/loom/transforms/cleanup/test:combine_providers`,
  `//loom/src/loom/tools/loom-opt:execution_test`,
  `//loom/src/loom/tools/loom-run:execution_test`,
  `//loom/src/loom/tools/loom-benchmark:loom_benchmark_test`,
  `//loom/src/loom/tooling/target/cpu/serve:jit_test`.

Also landed but not sufficient to check an item: vector division and
remainder by a uniform divisor reduce to a shift, a mask or an identity under
the scalar rules' guards (`//loom/src/loom/ops/vector/test:integer_division`);
scalar and static 32-bit vector shifted-mask and left-shift/right-shift field
patterns reduce to `bitfield.extractu`/`bitfield.extracts`, and masked
clear-and-OR patterns reduce to `vector.bitfield.insert`, while wider and
dynamic carriers keep the explicit operations because target contracts reject
the bitfield forms (`//loom/src/loom/ops/scalar/test:bitfield_canonicalize`,
`//loom/src/loom/ops/vector/test:bitfield_canonicalize`); consecutive vector
shuffles compose into one map and inverse maps cancel
(`//loom/src/loom/ops/vector/test:shuffle_canonicalize`); affine iota-base
gather canonicalization and fact-proven uniform gather sharing
(`ops/vector/test:canonicalize`, `transforms/vector/test:gather_share`); and
`tools/mi100/counter_gate.py`. None of these rewrites has a hardware
measurement.

Reverted in this revision after review, because each was unsound, changed
compiler behavior without measurement, or had no consumer: float and integer
conversion-chain folding, whose round-trip rule built a float-to-integer
conversion of an integer operand that the SPIR-V target rejects and whose
extend rules cost two x86 instructions (`1db4ecf42e`); a launch-fusion policy
edit that added nine gfx908 providers and let fixed cost constants decide
marginal pairs (`2a24e12e19`; the measured gain bands are restored, and
forwarding only changes the body of pairs the baseline already selects); a
load-coalescing extension that reordered authored loads on XDNA (`6da509d6c1`);
and unconsumed index-vector, view-region and expression-hash analyses
(`ff03095344`).

Standalone region, distributed, resource, collective, draft-depth and
dispatch-barrier planners were written in this revision and then removed
(`d672c9d4c6`). None had a production consumer, so none qualified as an
implemented capability. The live owners are `loom_kernel_fusion_plan_pairs`
for fusion selection, `target/arch/cmd/lower/transients.c` for intermediate
lifetimes and the compile-time wave scheduler for independent dispatch.

**Test baseline.** A full-tree run at `4824ac0681` — `//loom/src/...`,
`//loom/binding/c/test/...`, `//loom/py/...` and `//tools/mi100:all` — reports
3,741 tests passing, 109 failing and 592 skipped. Fifty-five of the failing
targets need no device. Fifty-one of them fail as well at `6facb138fa`, the
commit before the external-kernel work, so they predate it: lowering goldens
for the x86, SPIR-V, VM, scf and XDNA targets, which those sampled differ by
block numbering and eliminated copies, and at least four logs that carry
launch fusion's default of `71c4fa2ed9` — the two `loom-benchmark` tests, a
CPU serve text test and the command-scenario harness, where a fused kernel's
`kernel.barrier` is rejected. This work does not address them. Four Python
tests passed there and failed at `4824ac0681`: `kernel.launch.config` had
gained a second `HasParent` trait for `kernel.extern`, which the generated C
metadata reads as an alternative parent and the Python verifier, used by the
exporter and the importers, read as a second requirement that no parent could
satisfy. The verifier now reads the traits as the C metadata does, with a test
for either parent and for one outside them. Three command-program goldens in
`target/arch/cmd/test` that predate the fusion default and format version 4
are refreshed to the plans the compiler emits. The AMDGPU serve `jit_test`
keeps its eight pre-existing workspace failures and the
`program_plan_benchmark_test` abort remains.

Checklist status after this revision: **80 of 257 task items checked**, 177
open. Part 0 adds 18 items for the int8-aiter integration, which is now the
priority and begins with the coverage inventory; one is checked.

## Current performance gap

The qualification workload is NemoChonk UD-Q4_K_XL on four AMD Instinct
MI100 GPUs at 105 W each. The measurements below use one logical stream
and the unmodified Round 46 package in the greedy C1 diagnostic.

| Metric | Measured candidate | Target | Required speedup |
|---|---:|---:|---:|
| Decode | 65.96 tok/s | 400 tok/s | 6.06× |
| Warmed decode | 62.72 tok/s | 400 tok/s | 6.38× |
| Prefill | 1,625.14 tok/s | 4,000 tok/s | 2.46× |
| Long-context prefill | 1,464.00 tok/s | 4,000 tok/s | 2.73× |
| Decode latency | 15.16 ms | 2.50 ms | 6.06× |

**Both final qualification gates failed.** The frozen Round 40 candidate
regressed on cold and shared-prefix prefill. The Round 46 candidate
regressed on shared-prefix decode, from 62.12 to 61.91 tok/s. Its 14.09%
cold-prefill gain included opt-in peer-memory placement. Each final
comparison used two fresh servers per arm in A–B–B–A order. The
[final compiler replay](../tools/mi100/README.md#final-compiler-replay)
records all five rates and compilation measurements for both packages.

## Part 0 — int8-aiter kernel integration

### Phase 0. Adopt the MI100 kernels of int8-aiter

**Status — Priority, not started**

[int8-aiter](../../int8-aiter) is a downstream fork of
[ROCm/aiter](https://github.com/ROCm/aiter) with one purpose: making
AITER's inference path run correctly and fast on MI100 (gfx908, CDNA1),
which upstream does not support. It tracks upstream by merges, and its
gfx908 op tests verify the kernels the serving stack calls:

| Kernel family | What is verified on MI100 |
|---|---|
| INT8 W8A8 GEMM | Composable Kernel instances; 1.8× at M = 64 to 6.8× at M = 8 faster than vLLM's Triton W8A8 path against a dequantized reference at mean relative error ~1.8e-4. Accepts per-token activation scales `[M, 1]` and per-channel weight scales `[N, 1]`, fp32; blockwise scales are not supported by these instances. |
| Norm and quantization | A dual-output RMSNorm with a GS128 INT8 quantizer. |
| Packed experts | A packed-expert MoE path: route tiles, an expert cache over packed IQ2 weights, a dense cache, single-launch resident-expert prefill, and a combine that fuses the route product and reduction. |
| Custom all-reduce | A four-rank custom all-reduce hardened for graph capture, with fused all-reduce, RMSNorm and INT8 quantization. |

Its recent commits are MI100 attention work — a q4 attention prefill kernel
over full MFMA tiles, and a unified 2D/3D attention with staged pipelining,
written through FlyDSL. The fork's own op tests do not cover it; the
companion [int8-vllm](../../int8-vllm) fork does, in its `scripts/`:
numerical differentials against references on production shapes for the
multi-row speculative read over an int8 per-token-head KV cache and for the
sliding-window verify window, decode-versus-verify mask checks at long
context, and a T-shape A/B of decode, verify and prefill queries over one
int8-g128 KV cache. Several were written while chasing a divergence of the
verify path that the fork's latest commit addresses, a fully masked row
keeping its score at negative infinity.

**Default-adopted kernels.** The fork calibrates some kernels for speed at
a small, measured cost in accuracy. Those trade-offs are accepted as the
workload's numerics for the regions they serve — an owner's decision under
the Loom guide, where numerical acceptance comes from the workload and not
from a competitor's errors or a convenient tolerance — and these kernels
are adopted by default:
- **The custom all-reduce**, with its fused norm and quantization, verified
  on four MI100s and hardened for graph capture. All-reduce is the largest
  measured decode cost.
- **The unified attention**, qualified by the int8-vllm scripts above over
  int8 KV caches, per-token-head and g128.

Accepting a calibrated trade-off is not accepting a defect. Before use,
each default-adopted kernel passes a differential check against the fork's
own qualified results; the accuracy it gives up is recorded; and the
end-to-end gate of the serving stack, the KLD boot check and the iso-bench
protocol, remains the final arbiter. Default-adopted kernels are not
microbenchmarked against Loom's candidates except for the record.

**The division of labor.** An int8-aiter kernel is adopted as a provider
for the idiom it implements, and the compiler selects it as it selects a
generated kernel. A native kernel is body-blind to launch fusion, so an
epilogue cannot be fused into one; the gains fusion would have made across
that boundary must come from the fork's own fused variants, which is why
patterns that map to a fused op — norm with quantization, all-reduce with
norm and quantization, the packed experts — rank above those that map to a
single op. Launch fusion keeps the regions around the adopted kernels.

**Decisions the integration needs.** The scale contract is the first: the
production decode path is Q8_0, an f16 scale per 32 weights, where the
verified GEMM takes per-channel weight scales; adopting it for the
projections means re-quantizing weights, waiting for blockwise epilogue
variants the fork lists as unwritten, or keeping Loom's generated GEMV,
which already beat the fastest tested HIP reference on four of eight
shapes. The weight format of the packed experts (IQ2) against the deployed
MXFP4 experts is the second. Selection must be shape-aware rather than
unconditional — a tuned GEMM library kernel often loses to a fused GEMV at
decode's M of 1 to 16 — and every candidate region carries the cost of the
adapters that feed a kernel its layout: transposes, padding and
re-quantization can spend what the kernel saves.

#### Inventory and decisions
- [x] Region coverage inventory of the production command programs against the int8-aiter op set.
- [ ] Scale-contract reconciliation per region: settled for the projections by
  the inventory, which found the fork's packed kernel consumes Q8_0 natively.
  Known gaps for the rest: the KV cache is BF16 in Loom and int8 G128 in the
  fork's attention kernels, which the unified attention's adoption closes by
  quantizing the cache; and the experts are MXFP4 with F16 activations in the
  model and W4A8 affine on MI100 in the fork, which needs the owner's decision
  between a weight conversion and a W4A16 MXFP4 kernel.
- [ ] Adapter cost accounting for every candidate region: layouts, transposes and re-quantization.
**The inventory** is [docs/mi100-aiter-coverage.md](mi100-aiter-coverage.md).
Its findings: every region above 0.5 ms in either graph has a kernel in the
fork except Loom's own fused products; the dense projections' scale
contract is settled, since the fork's packed kernel consumes the model's
Q8_0 blocks natively and requantizes to GS128 inside at a measured relative
L2 of 0.25% to 0.52%, and the crossover is measured too — at M = 1 on
K = 3,072 by N = 4,096 Loom's GEMV takes 42.9 µs against the fork's best
51.2 µs, so Loom keeps decode's projections there and the fork's kernels
are candidates from M = 16 up; the fork's `qsa_union_gfx908.cu` is the
model's indexed sparse attention on MI100 — three FlyDSL kernels, an
indexer scorer, a union planner and the union attention, with Loom's
geometry of four heads of 256 and four-token blocks — untested on gfx908;
the experts are blocked on the weight format, the recurrence on
qualification; and the fork's older paged decode kernel, which this project
measured, produced nonfinite values in 50 of 168 configurations and is not
to be adopted. A revision the same day read the fork's FlyDSL
`gfx908_*` directory, eighteen model-specific kernels the first pass had
missed, and settled two contracts. The experts: the fork's existing MXFP4
kernels need gfx950's FP4 convert instructions and trap on MI100, and its
MI100 experts were W4A8 affine against the model's MXFP4 weights; a new
W4A16 FlyDSL kernel, `aiter_mxfp4_experts_gfx908`, has since been
commissioned for the model's MXFP4 weights and unquantized F16 activations
and is now selected for the grouped large path (below). The KV cache:
Loom stores BF16 today and the fork's attention reads int8 G128,
so the unified attention's adoption includes quantizing the cache.

#### Build and packaging
- [ ] A gfx908-only build profile of int8-aiter with a pinned, recorded artifact set; the fork's full build takes about six hours and its pruning plan is unimplemented.
- [ ] Native-source packaging of int8-aiter code objects with their launch contracts in the kernel library.
  **The declaration form** is in place; the packaging is not. A kernel whose
  body is a kernel of a code object compiled outside Loom is declared as
  `kernel.extern code_object("…") code_symbol("…") @name(…) { … } launch(…)`:
  the launch configuration region of a `kernel.def`, a launch signature, no
  body, the code object as a package-relative path and the entry's symbol in
  it. The op is a symbol definition of the definition kind, so a declaration
  or launch resolves to it as to any kernel, and the launch configuration
  machinery accepts it as a parent. Both names must be non-empty. It parses,
  prints and survives the bytecode form; the fork's HIP, FlyDSL and Triton
  kernels all yield gfx908 code objects with the AMDGPU metadata the HAL
  driver already admits. What remains is everything past the declaration:
  a launch of an external kernel must bind to a product that carries the
  code object's image instead of compiling a body, the package must embed
  and load the image, the command layer must check the declared signature
  against the image's arguments, and a device test must dispatch one. Test:
  `//loom/src/loom/ops/kernel/test:extern`.
  **The launch site projects it.** A launch that depends on a kernel selects
  its contract and configuration facets; for an external kernel that is every
  facet it has, which first read as a complete selection and cloned the
  definition into the plan, where launch resolution asserts for its
  declaration. A kernel dependency with a configuration region and no
  implementation facet is now always projected into the declaration beside
  the configuration function, as an ordinary definition's partial selection
  is; a dependency whose implementation is selected, and a root, merge or
  provider selection with every facet, stay complete.
  **The request and its product.** An external kernel has no body to
  classify, specialize or compose, so its kernel request is one class with
  every launch site of the kernel as a member, published without a
  classifier from the materialized source, and its product is the
  definition cloned standalone: the code object, the entry symbol, the
  launch signature and the configuration region. Through the binding a
  program that launches an external kernel now plans in full: the launch
  resolves against the projection, the grid comes from the configuration
  function, and the plan dispatches the kernel with the launch's arguments.
  **It runs on the device.** The binding reports an external kernel through
  the module's functions, with the code object and entry it names, and the
  request keeps them through serialization. A request whose one root is an
  external kernel binds instead of compiling: the runtime's result is the
  bytes of the code object, opened through the sources against the module's
  directory, and the entry symbol. Both the serving JIT and the test harness
  bind it so. On an MI100 an OpenCL C kernel compiled by clang to a gfx908
  code object — two buffers and a scalar, a required workgroup size of 256 —
  doubles 64 rows through a `kernel.extern` and matches a Loom reference
  bitwise in both trials; pointed at a missing file the same test fails with
  the locator it could not open. An external kernel is classified as an
  ordinary definition is in every link plan: projected at its launch under
  the requested-facets policy, whole as a root and in a whole-module link.
  **The launch facts travel with the dispatch.** A kernel compiled outside
  Loom may reflect neither of the two facts a dispatch needs besides its
  grid. The Triton code objects of the fork's unified attention and QSA
  sparse attention for gfx908 carry only a maximum workgroup size, and a
  dispatch that carries no size launches one lane per workgroup;
  `tools/mi100/stamp_code_object.py` writes the size the `kernel.extern`
  declares into the code object, moving the note segment and section the
  driver reads, and refuses a kernel that declares a different size. The
  second fact cannot be stamped: a Triton kernel takes its shared memory as
  dynamic local storage, 4,096 bytes for the fork's `rms_norm_g128`, which
  the dispatch provides. So a `kernel.extern` also declares
  `workgroup_storage_bytes(N)`, and the command program carries per entry
  the launch facts its kernel declares, the workgroup size and that
  storage, in a table of format version 4; the recording of a dispatch
  passes both to the HAL, as the direct launch path already did. Entries of
  Loom's own kernels declare nothing and keep taking both from their
  executable's reflection. On an MI100 a HIP kernel that stages its row
  through dynamic shared memory — compiled without a size, stamped, declared
  with 1,024 bytes of storage — doubles its neighbour's value through a
  `kernel.extern` and matches a Loom reference bitwise in both trials; with
  the declaration's storage removed the same module fails that scenario
  alone, reading unallocated local memory.

  **The first kernel of the fork runs through a `kernel.extern`.** The
  fork's `_rms_norm_g128` for FP32 input, weight and output is Triton
  3.8.0's compilation of the kernel at revision `c196c597f7` of
  `int8-aiter`, for gfx908; it is checked in under
  `tools/mi100/testdata/aiter` beside a record of its provenance, its
  arguments and its launch facts. `tools/mi100/aiter_code_object.py` compiles
  the kernel in an isolated cache on the node, refuses arguments other than
  its recipe's and writes the record; the compile is reproducible, the same
  bytes from two runs. The build stamps 256×1×1 into the code object and the
  `kernel.extern` declares its 4,096 bytes of storage. The scenario
  dispatches it as the fork does, a grid of 120 programs over 256 rows of
  4,096, and compares it with a reference written in Loom's own arithmetic
  from the fork's definition of the operation: the reciprocal square root of
  the mean square, the weighted row, and for each group of 128 the scale
  `max(|y|)/127` and the rounded quotients. Over eight trials of random
  input all 32 expectations pass on the MI100. The comparison is not
  vacuous. With the float tolerances removed all three fail in every trial,
  and bracketing over 32 trials puts the largest relative difference of each
  float output between 1.6e-6 and 2e-6, the order of the row's reduction,
  which the row and the scales inherit; the tolerance is 2^-16. With the
  code tolerance removed, seven of eight trials differ by one code. With the
  declared storage removed every trial fails, and a reference wrong by one
  part in 127 fails every trial. The declared signature is checked where the
  dispatch is recorded, against the image: a thirteenth argument, a 64-bit
  row count where the kernel takes 32 bits and a buffer where it takes a
  scalar are each refused on the MI100, where the host plan and the link take
  the declaration at its word.

  **The served package declares its code objects.** A deployment document
  lists them in `definition.code_objects` beside `sources`, and a card's
  providers list them as `data`. A catalog opens each as it is built, so one
  missing or empty fails the model before the first request; a request binds
  only a declared code object, from the bytes read then, and those bytes join
  the compilation generation's identity, so a replaced code object is a new
  generation rather than a stale stage. They are declared rather than
  discovered because the served `model.loombc` carries ops of dialects the
  JIT context does not register, `llm` and `mistral5`, in functions it never
  materializes: a catalog cannot read its modules to learn which code objects
  they name. On the MI100 the serving JIT binds the fork's kernel through a
  catalog over a package that declares its code object, dispatches it with
  eight bindings and matches a reference in double precision, floats within
  2^-16 relative and codes within one; a module naming an undeclared code
  object is refused at its binding, and a declared code object the package
  lacks fails the catalog. What remains: no served model applies a family an
  external kernel provides, so `ep4r46` declares none. Tests:
  `//loom/src/loom/link:plan_projection_test`
  (`KernelDependencyWithoutImplementationProjects`),
  `//loom/src/loom/transforms/kernel:kernel_class_materializer_test`
  (`ExternProductIsTheDefinition`),
  `//loom/binding/c/test:module_test`
  (`ExternalKernelNamesItsCodeObjectThroughARequest`),
  `//loom/src/loom/transforms/kernel/test:extern_entry`,
  `//loom/src/loom/transforms/kernel/test:extern_execution_test` (device;
  needs `--repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm`),
  `//loom/src/loom/transforms/kernel/test:extern_aiter_norm_test` (device;
  stamping needs no toolchain),
  `//loom/src/loom/transforms/kernel/test:extern_fit` (selection by shape and
  target, the fallback, and a refused site),
  `//tools/mi100:stamp_code_object_test`,
  `//tools/mi100:aiter_code_object_test` (the bytes against their digest,
  the record against the bytes, and the declaration and the stamping
  against the record),
  `//loom/src/loom/runtime/command:program_test`,
  `//loom/src/loom/runtime/program:source_index_test` (declared bytes join
  the identity; missing and empty fail the index),
  `//loom/src/loom/runtime/program:sources_test` (the clone owns them; a
  resolved card declares its providers' data),
  `//loom/src/loom/serve/server:configuration_test`
  (`DeclaredCodeObjectsAreOwnedBesideTheSources`),
  `//loom/src/loom/tooling/target/amdgpu/serve:jit_test` (`JitExternTest`;
  device; the catalog's binding of the fork's kernel and its two refusals),
  `//tools/mi100:served_experiment_test` (`input_hashes`).

  **The served all-reduce provider is integrated and qualified by the strict
  gate after the 2027-01-01 grid and placement fix.** `tools/mi100/aiter_collective.loom`
  lifts the direct `@llm.collective.allreduce` and `_large` launches to two
  families gated on world four, 16-byte packs and a 16 MiB arena; the small
  family additionally requires at most 16,384 elements, and the reference
  provider keeps the fallback. Two stamped gfx908 code objects are built by
  `tools/mi100/aiter_allreduce_code_object.py` from the fork's Signal,
  barrier and Pack4 reduction protocol; the runtime reserves and zeroes a
  64 KiB coherent signal tail after every shared arena. The one-stage kernel
  uses one 1024-lane program per rank, two world-sized slots in the coherent
  prefix at 4 KiB, one rank-level generation barrier per call and a direct
  local-source fold. The two-stage kernel uses 512-lane programs capped at
  sixteen, one 2 MiB payload stripe per rank with partials after the slice,
  release/acquire start/end barriers and four-load peer gather. The harness
  `//loom/src/loom/tooling/target/amdgpu/serve:aiter_allreduce_test` checks
  3,072, 393,216 and 1,572,864 elements on placed, coherent and striped
  arenas with per-rank local pools like serving, repeated replay, mixed
  launch sizes and a mixed external/generated command. Final host-batched
  harness timings are 28.0996 µs / 27.1521 µs / 27.5347 µs for 3,072 elements,
  182.557 µs / 572.021 µs / 79.8591 µs for 393,216 elements and 642.111 µs
  for the 64 MiB full chunk across placed / coherent / striped arenas
  (`../tools/mi100/results/2027-01-01-aiter-allreduce-grid-striped-harness.json`).
  The final profile records 1,024 two-stage calls at a 77.28 µs median
  (72.64 µs p25, 165.60 µs p75) and 4,352 one-stage calls at an 18.40 µs
  median (23.30 µs mean) with the server's 2,097,152-byte control prefix and
  2,097,152-byte payload stripes
  (`../tools/mi100/results/2027-01-01-aiter-allreduce-grid-striped-profile.json`).
  A single-pass strict `AB` of `ep4loop` against `ep4loopar` matched every
  output digest bitwise and passed all five metrics: `w5_decode_tok_s`
  66.9580 to 69.9535 tok/s, `w5_prefill_tok_s` 1615.1276 to 1749.9372 tok/s,
  `w1_warmed_decode_tok_s` 63.5274 to 66.6389 tok/s,
  `shared_prefix_prefill_tok_s` 1458.6287 to 1568.1010 tok/s and
  `shared_prefix_decode_tok_s` 63.0530 to 64.8053 tok/s
  (`../tools/mi100/results/2027-01-01-aiter-allreduce-striped-ep4loop.{json,csv}`).
  The provider source and code objects must be supplied in the served
  package's `sources` and `code_objects`; otherwise the model compiles with
  the Loom reference kernels. The earlier 2026-12-30 64 MiB and 2027-01-01
  coherent-arena gates rejected older adapters and remain recorded. Tests:
  `//loom/src/loom/transforms/kernel/test:aiter_collective`,
  `//tools/mi100:aiter_allreduce_code_object_test`,
  `//loom/src/loom/tools/loom-serve:options_test`,
  `//tools/mi100:served_experiment_test`, and the device harness above.
  Rank/clock follow-up: the placed paired profile shows one rank at 267 ms
  non-collective against 239 to 241 ms on the others (31 ms versus 59 to
  63 ms collective wait, all totalling about 300 ms); coherent storage
  reduces the compute spread to 4 ms but raises collective time from 52 to
  130 ms.
  Alternating payload ownership across the two ring slots also failed the
  strict gate (ratios 0.9972, 0.9593, 0.9941, 0.9553, 0.9827) and was
  reverted. Decode remains 1,226 dispatches; `both-overlap` against `both` on `ep4r46`
  regressed all five metrics with ratios 0.9918, 0.9958, 0.9911, 0.9929 and
  0.9958, so overlap remains opt-in and no qualified decode dispatch
  reduction was obtained in this pass. A fresh best-configuration profile
  at `2ac99c7249` (coherent A against placed B, `--launch_fusion=both`,
  profiling binary sha `815f39f9c5f8`) reproduced the trade: coherent
  against placed 512-token prefill busy 337.900 against 307.771 ms with
  large all-reduce 123.121 against 58.657 ms (median call 629.9 against
  162.2 µs) and non-collective work 214.779 against 249.114 ms (+16.0%);
  decode busy 12.546 against 12.577 ms. In the placed capture rank 1 did
  274.72 ms non-collective against 236.37 to 243.91 ms on the others and
  waited 32.59 ms against 63.22 to 73.15 ms; coherent non-collective spread
  was 5.52 ms. The capture is recorded in
  `tools/mi100/results/2026-12-30-best-config-profile-2ac99c.{csv,json}`.
- [ ] An independent numerical oracle for every adopted kernel.

  The fused AITER provider has one: `tools/mi100/aiter_fused_collective.loom`
  registers `@collective.allreduce_residual_rms_int8_g128` for four-rank
  FP32 3,072-wide rows and group 128; its gfx908 code object is built by
  `tools/mi100/aiter_fused_code_object.py`. The four-GPU
  `//loom/src/loom/tooling/target/amdgpu/serve:aiter_fused_test` checks rows
  1, 32 and 512 against an independent reference, recording at most one INT8
  code difference, 4.52e-4 maximum scale relative error and mean/max
  per-row dequantized-activation KLD 4.72e-6/5.17e-6
  (`tools/mi100/results/2026-12-30-aiter-fused-accuracy.json`). A second
  768-wide fused provider, `@collective.allreduce_rms_int8_g128`, has its
  own GPU witness (`aiter_fused_h768_test`: zero code difference, 4.50e-4
  max scale relative error, mean/max activation KLD 3.82e-6/4.70e-6) and is
  wired with the INT8 G128 projection consumer on the opt-in `fused-latent`
  branch (`ep4fl`). That is activation-level qualification; the opt-in
  branch is rejected by the strict digest/throughput gate and the default
  served graph does not consume INT8 activations.
  The first is the reference of `extern_aiter_norm_test`: written in Loom's
  own arithmetic from the fork's definition of `rms_norm_g128`, run on the
  device beside the kernel, with the tolerances' margins measured. It covers
  one kernel, and that kernel is bound in a test rather than adopted.
#### Selection
- [ ] Providers from every source — Loom-generated, int8-aiter and hand-written HIP — registered per computational idiom.
  **The first int8-aiter provider is registered, and sites select it by
  shape.** No model names a kernel. A program applies a region family, and a
  kernel registers as a provider of that family: the family states the
  region's signature; the provider's `where` states the shapes its code object
  was compiled for and its `requires` the target facts it needs, proven
  against the target the site's command declares; and the provider's body
  fits the family's signature to the kernel's — for the fork's
  `rms_norm_g128`, contiguous row strides from the width, the row count,
  epsilon, the kernel's side output and Triton's scratch as the program's
  transient storage, and the grid it strides its rows by. The machinery is
  Loom's own template selection; nothing was added to it. On an MI100 a site
  4,096 wide dispatches the fork's kernel and matches the Loom reference over
  eight random trials; a site 2,048 wide keeps the generated
  implementation; with both providers registered the generated one takes
  every other shape; under a wave32 target's facts the wide site falls back
  to it as well; and with no fitting provider a site is refused when its
  program is planned. The kernel has now run through both paths, the test
  harness's and the serving JIT's, where selection happens as the command
  program is compiled. Mutations confirm the fixture: widening the `where`,
  swapping the priorities and changing the target facts each fail it.

  **The model's direct launches meet the same selection.** One provider of a
  family is marked `reference` and launches the region's reference kernel,
  the model's implementation. A command program's launch of that kernel is an
  application of the family with the launch's arguments: the planner records
  the demand when a reachable symbol names a family's reference kernel and
  keeps the family declaration and providers linked, the index materializer
  lifts the launch in its analysis module, and the command plan lifts it
  before kernel resolution rewrites it. The link path and the materializer
  each use it; the module verifier holds a reference to exactly one launch of
  one kernel whose argument types and count are the family's, and a family to
  at most one reference (`STRUCTURE/075`–`077`, `TYPE/024`).
  `reference_launch.loom-test` covers selection by shape, the reference
  fallback, a launch in a loop body, and the diagnostics. What remains: the
  served programs launch `@llm.mistral5.rms_rows` directly, and that region
  consumes no int8 quantization, so the library must express the region as a
  family with a reference provider and the fork must provide kernels that fit
  the regions it has; the selection's per-provider evidence is a pass report,
  which the served compile report does not yet carry, and the guardrail below
  needs it. Tests:
  `//loom/src/loom/transforms/kernel/test:extern_fit`,
  `//loom/src/loom/target/arch/cmd/test:reference_launch`,
  `//loom/src/loom/transforms/kernel/test:extern_aiter_norm_test` (device),
  `//loom/src/loom/tooling/target/amdgpu/serve:jit_test` (`JitExternTest`;
  device).

**Selection policy.** A qualified int8-aiter kernel is expected to win its
region whenever it exists: its cores are tuned to a depth generated kernels
will not reach, and the measured hotspots are those cores. So it is adopted
by default, without a measurement, whenever its input layouts need no
adapters. The microbenchmark is kept as a bounded check where the default is
in doubt, and as the measured record of the gap that Loom's generation is
held to. It runs at graph compile, for the slot's shape class, only for:
- **Decode's small M.** At M of 1 to 16 a fused GEMV is bandwidth-bound on
  the weights and can beat a tiled GEMM, above all when it fuses an epilogue
  the native kernel cannot; Loom's GEMV already beat the fastest tested HIP
  reference on four of eight shapes. The crossover is measured once per
  node.
- **Regions with adapters.** Transposes, padding or re-quantization in front
  of a kernel can spend what it saves; the region is timed with them.
- **The record.** Each adopted kernel's timing and instruction mix against
  Loom's best candidate is the oracle evidence the Loom guide requires of a
  tuning task.

A slot is a region of the graph with a recognized idiom, and Loom's fused
product is the candidate beside the unfused and the native kernel.
- [ ] A persistent cache of results keyed by the region's structural hash, shape class and target, so a slot is measured once per node and the compile cost stays bounded: natives are prebuilt, and at most the two highest-prior Loom candidates are compiled.
- [ ] A measurement protocol that survives MI100 clock ramp and microsecond decode kernels: warm-up, interleaved repetitions, a median or minimum over enough launches, and a noise floor below which the default stands.
- [ ] Every provider qualified before it may be adopted or compete: a generated or HIP kernel against its independent oracle within the workload's error envelope, and a default-adopted calibrated kernel by a differential check against the fork's own qualified results. A faster kernel that misses the envelope is not a candidate, and a weight re-quantization that changes the model's accuracy is a quality decision, not a speed contest.
- [x] The qualification record of the unified attention: the int8-vllm scripts' differential tests ran once on the node and passed 4/4; the record and measured reference comparison are in `tools/mi100/results/2026-12-31-attention-g128-qualification.json`. The int8 G128 KV writer is checked in as an opt-in provider (`tools/mi100/aiter_kv_cache_g128.loom`) with its code object and record. The opt-in model-source branch `int8-kv` at `64c5209` wires the writer and a matched int8 G128 K/V read path into Mistral5 sparse attention; its 9 sparse and 13 TP GPU witnesses pass, and the strict `ep4loop` vs `ep4kv` AB gate rejected it (cold/warmed decode digests changed; ratios 0.9893/0.9927/0.9959/0.9916/0.9948), so the default remains the exact BF16 cache.
- [ ] The calibrated accuracy trade-off of each default-adopted kernel recorded as the workload's accepted numerics.
- [ ] A compile without a device adopts the default and otherwise falls back to the recorded tables and then to provider priority, keeping the offline path deterministic.
- [ ] Region-level replacement of multi-dispatch regions by one fused int8-aiter op: norm with quantization, all-reduce with norm and quantization, the packed experts.
- [ ] Adoption of the custom all-reduce in the TP4 decode path with graph-capture-safe buffers.
#### Guardrails
- [ ] A compile-time warning when an expected premade region is auto-fused or generated instead: for a region recognized as attention, the MoE experts, the gated-delta recurrence, the collective or the dense projections, a compile report row and a diagnostic with a stable code name the region, the qualified int8-aiter provider that applied and was not taken, and the reason — a contract or format mismatch, an adapter cost, no device to measure, a measured loss at the shape class, or an explicit waiver. A region with no applicable provider is reported without the warning, and a measured loss cites its record, so only an unexplained miss warns. A waiver is a list keyed by the region's structural hash with a reason and an owner, and the default-adopted kernels of Part 0 may not be waived below the rank of the owner. The diagnostic is gated in CI like the counter gate, so a regression in adoption fails a build rather than a profile review. The warning depends on the matcher recognizing the region: the recurrence and the routing are recognized today, attention and the collective are open items of Phases 4 and 16, and until they close the warning covers the regions the matcher names.
#### Oracle use
- [ ] The instruction mix, tile sizes, data-reuse policy and timing of each adopted kernel recorded as oracle evidence for the generated alternative.
- [ ] The FlyDSL and Triton sources of the fork used as algorithmic evidence for Loom's attention, MoE and GEMM generation.

## Part I — Compiler infrastructure

### Phase 1. Unified analysis and correctness

**Status — Substantially implemented, incomplete generalization**

The original major fusion correctness defects have received fixes. The
analysis remains conservative on more complicated programs.

- [ ] General multidimensional symbolic index equivalence.
- [x] Precise overlapping and disjoint subview interval analysis.
- [x] More general affine and strided memory-access proofs.
- [ ] Dependency classification across complex control flow.
- [ ] Generalized synchronization-scope inference.
- [x] Broader differential coverage of standalone and command-plan equivalence.
- [x] Expanded specialization, predicate and aliasing edge-case coverage.

### Phase 2. Performance measurement infrastructure

**Status — Substantially implemented**

- [x] Independent controls for every compiler transformation.
- [x] Per-pass compilation time and memory attribution.
- [x] Comprehensive generated-instruction breakdowns.
- [x] Actual DRAM traffic and cache-hit measurements using hardware counters.
- [x] Accurate dynamic dispatch geometry attribution.
- [x] Comparable external references for every major computational family.
- [x] Automated qualification against both deployment tracks.
- [x] Larger sample sizes and statistical confidence reporting.

### Phase 3. Specialization and compilation efficiency

**Status — Substantially implemented**

The original compilation explosion has largely been addressed. Round 46
compiled 2,132 kernels against 2,131 in the reference build, with comparable
startup times.

- [x] Broader compilation-plan reuse beyond individual command plans.
- [ ] Further lazy materialization of unused specialization products.
- [ ] Elimination of residual repeated analysis and IR traversal.
- [x] Compilation memory regression thresholds.
- [x] Stress testing specialization growth across larger programs.

## Part II — Automatic computational fusion

### Phase 4. Structural matcher and provider registry

**Status — Partial**

The current matcher recognizes several structural patterns. Much of the
planned computational provider architecture remains open.

- [ ] Full computational expression canonicalization.
- [x] General activation and residual recognition.
- [x] General normalization recognition.
- [x] Complete GEMV and GEMM structural recognition.
- [x] Quantization and dequantization pipeline recognition.
- [x] Shared-input projection recognition across differing geometry.
- [x] Scatter, routing and top-k recognition.
- [x] Recurrent state-update recognition.
- [ ] Distributed collective recognition.
- [ ] Multiple competing executable providers per computational idiom. This is
  the mechanism Phase 0 adopts int8-aiter kernels through, and it is now
  priority work.
- [x] Equivalent-opportunity testing for independently authored programs.

### Phase 5. Profitability planner

**Status — Partial**

The dynamic programming solver and calibrated rejection rules address
several demonstrated regressions. The fusion gain estimate is a table-driven
execution-time cost model, but its gfx908 coefficients are still measured
heuristic bands and the base cost coefficients have not calibrated from
hardware captures.

- [x] General execution-time cost model.
- [x] Instruction latency and instruction-mix costing.
- [x] Actual register-pressure prediction.
- [x] VGPR and AGPR occupancy-tier costing.
- [x] Memory hierarchy and cache-reuse costing.
- [x] Synchronization and communication costing.
- [x] Execution-frequency-weighted decisions.
- [ ] Multi-operation and independent-branch selection.
- [ ] Automated calibration from hardware measurements, through the
  compile-time microbenchmarks of Part 0.

### Phase 6. Register-level producer-consumer fusion

**Status — Partial, critical remaining work**

Register forwarding covers scalar and vector pairs with identical footprints,
epilogues that read buffers of their own, bodies that stage through private
workgroup storage and exact conversion round trips. Observable producer stores
are deliberately retained, and general epilogue inlining stays open.

- [x] General vector store-to-load forwarding.
- [x] Multiple forwarded values between kernels.
- [x] Intermediate allocation elimination.
- [x] Dead intermediate store elimination.
- [x] General redundant load elimination across fused bodies.
- [ ] General epilogue inlining.
- [x] Conversion folding across kernel boundaries.
- [x] Precision-aware forwarding through reduced-width storage.
- [x] General activation, bias, scaling and residual fusion.
- [x] Normalization and reduction epilogue fusion.
- [x] Quantization and packing fusion.

### Phase 7. Subgroup and LDS fusion

**Status — Early implementation**

The implemented broadcast cases, the workgroup-uniform reduction forward, the
LDS lifetime sharing between the bodies of a vertical fusion, the seam's
barrier minimization, the subgroup shuffle for reversed and xor-permuted
exchanges, the index-mode shuffle for any index that is a function of the
lane alone below a known bound and the workgroup-local intermediate for
private materialized exchanges cover a limited subset of possible exchanges.
An index whose bound depends on the launch width, one that is read from
memory or one that crosses workgroups still keeps its buffer.

- [x] Arbitrary lane-to-lane exchange recognition.
- [x] Shuffle and permutation selection.
- [x] General reduction-result forwarding.
- [x] Vector-valued subgroup exchanges.
- [x] Workgroup-local intermediate allocation.
- [x] LDS lifetime sharing between fused operations.
- [ ] Bank-conflict-aware intermediate placement.
- [x] Barrier minimization across fused regions.
- [x] Resource-aware selection between registers, shuffles and LDS.
- [ ] Hardware profitability qualification across representative kernels.

### Phase 8. Shared-input and horizontal computational fusion

**Status — Partial, critical remaining work**

The shared-projection fixture achieved a **1.76×** speedup. Generalization
to production projection geometry remains outstanding.

- [ ] Shared activation staging across output rows.
- [x] Shared reduction traversal.
- [x] Multi-output projection generation.
- [x] Shared weight decoding and dequantization.
- [x] Reuse of computed quantization scales.
- [x] Fusion involving three or more operations.
- [x] Differing output geometry with common reduction dimensions.
- [ ] Cache-aware selection between staging and independent loads.
- [ ] General competition among separate, combined-grid and computationally fused implementations.

## Part III — GPU code generation

Phases 9–13 already had significant infrastructure before this project.
Their remaining work consists primarily of extending, integrating and
hardware-qualifying those capabilities.

### Phase 9. Register allocation and occupancy

**Status — Partial**

- [ ] More aggressive profitable live-range splitting.
- [ ] Joint VGPR, SGPR and AGPR lifetime optimization.
- [ ] Pressure-aware instruction scheduling improvements.
- [ ] More comprehensive rematerialization.
- [ ] Spill avoidance integrated with transformation selection.
- [ ] Occupancy-aware fusion and tiling decisions.
- [ ] Joint workgroup, wave, unroll and vector-width selection.
- [ ] Throughput-based occupancy calibration.

### Phase 10. Instruction scheduling and latency hiding

**Status — Partial**

- [ ] General multi-stage software pipelining.
- [ ] Adaptive prefetch distance.
- [ ] Independent accumulator-chain generation.
- [ ] Target-latency-driven instruction scheduling.
- [ ] More aggressive wait-state minimization.
- [ ] Load-to-use distance optimization across larger regions.
- [ ] Loop rotation and peeling integration.
- [ ] Adaptive pipeline-depth selection.
- [ ] Double and multi-buffered execution.

### Phase 11. Memory hierarchy optimization

**Status — Partial**

- [ ] General cross-kernel layout propagation.
- [x] Register-resident reuse across larger computational regions.
- [ ] Adaptive LDS staging.
- [ ] Additional profitable swizzling and padding strategies.
- [ ] Cache-aware traversal and cache-hint selection.
- [ ] Cross-region transient allocation reuse.
- [ ] Broader legal memory-operation reordering.
- [ ] Compulsory versus avoidable traffic measurements for every major kernel family.

### Phase 12. Scalar, vector and packed arithmetic

**Status — Partial**

- [x] Broader common-subexpression elimination across inlined regions.
- [x] Further loop-invariant code motion.
- [x] Symbolic address simplification.
- [x] Remaining integer division and remainder reductions.
- [ ] Expanded packed integer and FP16 arithmetic selection.
- [ ] More complete native dot-product recognition.
- [x] Additional bitfield, permutation and fused arithmetic idioms.
- [ ] Redundant conversion elimination across computational regions.
- [x] Precision-sensitive differential qualification.

### Phase 13. Matrix and contraction optimization

**Status — Partial, critical for prefill**

- [ ] Automatic matrix fragment layout selection.
- [ ] Adaptive register and workgroup tiling.
- [ ] Automatic tile-size selection from actual shape classes.
- [ ] General compiler-driven split-K planning.
- [ ] Persistent operand staging.
- [ ] Multi-stage MFMA pipelining.
- [ ] LDS-to-register scheduling improvements.
- [ ] General fused matrix epilogues.
- [ ] Multi-output matrix operations.
- [ ] Specialized matrix tails.
- [ ] Adaptive small-batch and irregular-shape implementations.
- [ ] Hardware-derived selection tables, recorded from the compile-time
  microbenchmarks of Part 0.

## Part IV — Workload-driven compiler capabilities

### Phase 14. Quantized GEMV optimization

**Status — Partial, critical for decode**

The matched Q8 benchmark shows approximately **1% geometric-mean
improvement** from the recent compiler changes. Loom beat the fastest
tested HIP reference on four of eight shapes.

**int8-aiter candidate:** the fork's verified INT8 W8A8 GEMM (Part 0). Its
per-channel scale contract differs from the deployed Q8_0 blocks, and the
measured crossover favours a fused GEMV at small M, so the choice is
per shape class once Phase 0 settles the contract.

- [ ] General activation reuse across output rows.
- [ ] Optimized weight-streaming schedules.
- [ ] Automatic fused weight decoding.
- [ ] Fused dequantization and accumulation.
- [ ] Comprehensive packed scale extraction.
- [ ] Direct packed arithmetic for additional quantization representations.
- [ ] Adaptive subgroup and workgroup reduction selection.
- [ ] Automatic multi-row workgroup generation.
- [ ] Long-K and short-K specialization.
- [ ] General projection fusion.
- [ ] Narrow-output specialization.
- [ ] Sustainable bandwidth qualification for each deployed quantization format.

### Phase 15. MoE and sparse execution optimization

**Status — Early implementation, critical for prefill**

The AITER measurements established that different execution strategies
win at different token counts. Loom still needs to discover and generate
those alternatives automatically. The affine INT4 reference and the
deployed MXFP4 experts require separate crossover measurements.

**int8-aiter candidate:** the fork's packed-expert path — route tiles, an
expert cache, resident-expert prefill and a fused combine — verified on
IQ2 weights (Part 0). The deployed MXFP4 format needs adapters or its own
instances, which the inventory decides.

- [ ] General sparse execution recognition.
- [ ] Live-row compaction.
- [ ] Whole-dispatch empty-work elimination.
- [ ] Expert grouping and scheduling.
- [ ] Routing and top-k fusion.
- [ ] Gather-compute-scatter fusion.
- [ ] Shared activation preparation.
- [ ] Expert weight reuse.
- [ ] Adaptive grouped matrix generation.
- [ ] Dynamic expert work distribution.
- [ ] Padding-aware irregular workload planning.
- [ ] Elimination of redundant inactive-row computation across complete regions.

### Phase 16. Recurrent and attention optimization

**Status — Early implementation**

The recurrent-state microbenchmarks achieved approximately **3.7×**
improvement. The complete production recurrent and attention transformations
remain outstanding.

**int8-aiter default:** the fork's unified 2D/3D attention, with a q4
prefill kernel over MFMA tiles, is adopted by default (Part 0); the
int8-vllm scripts test it against references on production shapes. Its
calibrated accuracy trade-off is accepted as the workload's numerics, and
its schedules are algorithmic evidence for the generation items below.

#### Recurrent computation

- [ ] General recurrent-state residency across operations.
- [ ] Automatic chunked execution.
- [ ] Parallel prefix generation.
- [ ] Associative scan recognition and lowering.
- [ ] General recurrent update fusion.
- [ ] State traffic elimination across chunks.
- [ ] Numerically qualified matrix-based recurrence transformation.

#### Attention

- [ ] Complete tiled attention recognition.
- [ ] Sparse attention indexing optimization.
- [ ] Fused score computation.
- [ ] Online softmax generation.
- [ ] Selection and reduction fusion.
- [ ] KV-cache layout and traversal optimization.
- [ ] Query and key reuse.
- [ ] Adaptive split and merge planning.
- [ ] Context-length specialization.
- [ ] Independent numerical qualification of alternative reduction algorithms.

## Part V — Execution graph and distributed optimization

### Phase 17. Whole-region execution planning

**Status — Early implementation, critical**

The default planner optimizes endpoint-disjoint pairs within a maximum
distance of three launches. The opt-in `--launch_fusion=region` scheduler
scans complete transparent dispatch regions and solves non-overlapping
weighted intervals there, but the full dependency graph, lifetime/memory
planning and persistent execution remain open.

Persistent decode execution is partially implemented. The default path is
still host-issued per token: the text service re-encodes epoch/plan metadata,
uploads it, and invokes the control VM entry (`step` for isolated rows or
`epoch` for packed rows), which runs the pre-recorded command buffer
(`loom_port.model.decode_model` rows=1, 1,098 host-issued `dispatch_direct`
launches after the exact GDP span-loop change), then downloads the token and
progress through `loom_runtime_execution_feedback`. The opt-in
`--decode_batch_size=N` control-VM path remains rejected as recorded above.
The opt-in persistent dispatch ABI (`--persistent_decode_batch_size=N`,
default 0, host `00a6b331cb`, package `.tmp/loom` branch `decode-persistent`
at `8d984b7`) now records one reusable composite command buffer per exact
step count 2..N, with an explicit rebindable-slot map plus full inter-segment
barriers. A resident 64-byte schedule metadata packet is bound at slot 6 and
advanced on device by the four-binding
`@mistral5.decode_batch_update` kernel as `{remaining, step, active, emitted}`;
EOS or schedule exhaustion clears the packet so remaining recorded segments
are no-ops, and each model link pre-records every exact step count so partial
request tails do not pay max-step overhead. Batched decode bypasses the
control VM `@epoch` loop and queues one composite execute plus one feedback
download. The strict settled single-pass `AB` gate on `ep4loop` matched every
digest and passed all five metrics (1.0377/1.0053/1.0431/1.0043/1.0426;
`tools/mi100/results/2027-01-01-persistent-decode-dispatch-ep4loop.{json,csv}`),
while earlier records retain the partial-tail rejection and an intervening
0.19% prefill repeat miss. The decode command programs are still finite
host-enqueued programs and grids/scalars remain specialization-time
constants; no device-resident worker or device-visible launch descriptor table
or cancellation protocol exists yet. A deeper persistent decode executor
therefore still needs a resident worker, device-visible launch/metadata
descriptor tables, a submit/wait/cancel/reuse protocol, and synchronization
for host/device control buffers beyond the current schedule packet.

Reusable decode schedules across compatible requests are partially
implemented. Compiled executables and code objects are cached per stage. The
opt-in `--reuse_stage_workspace` path keeps one persistent workspace
allocation per serialized module instead of interleaving queue
allocation/deallocation around each execute, but its strict served `AB` gates
matched digests yet were rejected on throughput (see the two
`2027-01-01-reusable-*` records), so the default remains per-execution
transient workspace. The opt-in `--decode_batch_size` control-VM schedule was
also rejected on prefill. The qualified opt-in `--persistent_decode_batch_size`
path now retains exact-step reusable multi-step launch batches and a resident
schedule metadata buffer (see above and the
`2027-01-01-persistent-decode-dispatch-ep4loop` record); it bypasses the
control VM loop and queues one composite submission per batch while preserving
digests. Host decode still re-encodes the initial epoch/plan packet once per
batch. No device-resident worker, device-visible launch/metadata descriptor
table, or cancellation protocol is retained; that device-resident part remains
open.

- [ ] Complete region dependency DAG.
- [ ] Intermediate lifetime analysis.
- [ ] Memory placement planning.
- [ ] Region-wide resource estimation.
- [ ] Synchronization and communication representation.
- [ ] Available parallelism analysis.
- [ ] Multi-operation fusion-boundary selection.
- [ ] Recomputation versus materialization decisions.
- [ ] Independent computation overlap planning.
- [ ] Workgroup mapping across regions.
- [ ] Communication-boundary selection.
- [ ] Region-level implementation selection.

### Phase 18. Dispatch and scheduling architecture

**Status — Partial, critical**

Command-buffer replay and independent dispatch grouping exist. The tested
overlap configuration regressed and remains opt-in. An opt-in persistent
command-stage workspace (`--reuse_stage_workspace`) removes per-execution
workspace allocation/deallocation for selected stages but was rejected by the
strict gate on throughput. The opt-in device-chained decode batch schedule
(`--decode_batch_size`) matched bitwise digests and improved decode throughput
by 1.20%-1.80% in two settled gates but was rejected on small prefill
regressions. The opt-in persistent decode dispatch ABI
(`--persistent_decode_batch_size`, default 0) now provides exact-step reusable
multi-step launch batches, a resident device-visible schedule metadata packet,
and device-side schedule advancement; its strict settled gate on `ep4loop`
matched digests and passed all five metrics (1.0377/1.0053/1.0431/1.0043/1.0426;
`tools/mi100/results/2027-01-01-persistent-decode-dispatch-ep4loop.{json,csv}`).
A device-resident worker, device-visible launch descriptor table, cancellation
protocol, and deeper persistent GPU execution remain open.

- [ ] More aggressive command graph consolidation.
- [ ] Reusable execution schedules across compatible requests.
- [ ] Larger submission batches.
- [ ] General redundant dispatch-barrier elimination.
- [ ] Device-side execution planning.
- [ ] Persistent GPU execution.
- [ ] Persistent workgroups.
- [ ] GPU-resident scheduling.
- [ ] Dynamic dispatch-count elimination.
- [ ] Reduced host-device interaction.
- [ ] Cross-rank scheduling coordination.
- [ ] Demonstrably profitable concurrent dispatch execution.

### Phase 19. Multi-GPU optimization

**Status — Partial, critical**

The vLLM reference demonstrated **46.19 µs** for a four-rank,
393,216-element two-stage FP32 all-reduce. The corresponding original
Loom host-coherent implementation took **659.83 µs**. Placement and
algorithm differences both contribute to that gap. The comparison does
not predict the serving gain over Loom's opt-in peer placement.

**int8-aiter default:** the fork's custom all-reduce, verified on four
MI100s and hardened for graph capture, with a fused all-reduce, RMSNorm
and INT8 quantization, is adopted by default (Part 0). All-reduce is the
largest measured decode cost, so its adoption is first among the
collectives, and the compiler's work turns to the placement and scheduling
around it.

#### Compiler

- [ ] Sharding-aware dependency analysis.
- [ ] General collective recognition.
- [ ] Communication volume costing.
- [ ] Collective fusion.
- [ ] Communication scheduling.
- [ ] Computation and communication overlap.
- [ ] Distributed layout propagation.
- [ ] Redundant distributed synchronization elimination.
- [ ] Reduction placement.
- [ ] Automatic tensor-parallel planning.

#### Runtime

- [ ] Direct rank-local peer-input collective implementations.
- [ ] Adaptive one-stage versus two-stage reduction selection.
- [ ] Optimized reduce-scatter and all-gather.
- [ ] Topology-aware peer placement.
- [ ] Pipelined collective execution.
- [ ] Further host-coherent traffic elimination.
- [ ] Rank-skew minimization.
- [ ] GPU-side synchronization where hardware supports it.
- [ ] Automatic safe adoption of profitable peer placement.

### Phase 20. Advanced execution strategies

**Status — Early implementation**

Adaptive draft backoff and accounting exist. Full-model speculative
performance remains unmeasured.

- [ ] Persistent execution regions.
- [ ] Multi-operation GPU programs.
- [ ] Device-resident intermediate state across dispatches.
- [ ] Cross-layer data reuse.
- [ ] Adaptive execution geometry.
- [ ] Verification-batch optimization.
- [ ] Full-model speculative decoding integration and qualification.
- [ ] Multi-token prediction integration.
- [ ] Dynamic execution strategy selection.
- [ ] Accepted-token throughput measurement on the deployed model.

## Part VI — Automatic tuning and qualification

### Phase 21. Target-aware tuning framework

**Status — Partial**

Current tools can compare compiler builds, launch modes and placement
configurations. Automatic generation and selection of arbitrary kernel
schedules remains incomplete.

- [x] General feature extraction for computational idioms, shapes, layouts and quantization.
- [x] Automatic candidate schedule generation.
- [x] Workgroup and wave-count tuning.
- [x] Register and matrix tile tuning.
- [x] Vector-width tuning.
- [x] Pipeline-depth and prefetch-distance tuning.
- [ ] Unroll-factor tuning across production kernels.
- [x] Split-K tuning.
- [x] Memory layout and placement tuning.
- [x] Collective algorithm tuning.
- [x] Hardware-derived cost coefficients.
- [ ] General validated tuning tables consumed directly by the JIT: the seed
  and offline fallback of the compile-time microbenchmarks in Part 0.
- [x] Deterministic fallback for unseen workload classes.

### Phase 22. Diagnostics and regression prevention

**Status — Substantial infrastructure, incomplete qualification**

#### Diagnostics

- [x] Complete implementation alternatives for every candidate.
- [x] Detailed predicted execution cost breakdown.
- [x] Estimated versus observed memory savings.
- [x] Predicted versus actual resource consumption.
- [x] Detailed fallback explanations across all optimization families.
- [x] Prediction accuracy tracking.

#### Qualification

- [ ] Resolve frozen Round 40 prefill regressions.
- [ ] Resolve Round 46 prefix-decode regression.
- [ ] Establish repeatable end-to-end fusion gains.
- [ ] Full W1–W5 workload qualification.
- [ ] Hardware regression coverage for every new implementation family.
- [ ] Production-scale numerical validation beyond generated output digests.
- [ ] Additional unmodified upstream models.
- [ ] Cross-target portability qualification.
- [x] Continuous compilation-time and memory regression enforcement.
- [ ] Reach the 400 decode and 4,000 prefill tok/s performance objectives.

## Remaining work prioritized by actual measurements

The [hardware profiles](../tools/mi100/README.md#dispatch-time-by-launch-geometry)
identify the following largest individual costs. Each entry sums all
occurrences in the graph and averages over rank submissions.

| Decode operation | Measured time per step |
|---|---:|
| All-reduce | 1.425 ms |
| Tiled Q8 GEMV | 0.921 ms |
| Grouped MXFP4 GEMV | 0.832 ms |
| **Combined** | **3.178 ms** |
| **Entire decode target** | **2.500 ms** |

| Prefill operation | Measured time per 512-token chunk |
|---|---:|
| Grouped MXFP4 matrix multiplication | 64.436 ms |
| Large all-reduce | 54.827 ms |
| Chunked recurrence | 39.161 ms |
| **Combined** | **158.424 ms** |
| **Entire prefill target** | **128.000 ms** |

Collective durations include rank waiting. The measured submissions showed
no overlap. The three largest operations in each graph already exceed
the entire latency budget for that graph.

The [arm B profile on 2026-12-30](../tools/mi100/README.md#arm-b-kernel-profile)
at `d6f45051e6` (`--launch_fusion=both`, no collective placement) measures
136.092 ms of large all-reduce in 348.597 ms per 512-token chunk (39.0%),
55.342 ms of grouped MXFP4 matrix multiply and 35.404 ms of chunked
recurrence. Paired A-B-B-A profiles reproduce it: with
`--collective_control_bytes=131072 --collective_slots=2`, large all-reduce
falls from 130.154 to 52.590 ms (median call 667.0 to 162.3 µs) and chunk
busy time from 347.423 to 299.106 ms (−13.9%), while non-collective entries
become 13.5% slower (grouped MXFP4 and `mma.macro64` +16.8%) alongside
lower sampled core clocks near the 105 W cap. One served A-B-B-A block
raises cold prefill from 1,401.45 to 1,623.21 tok/s (+15.8%) and
shared-prefix prefill from 1,287.86 to 1,464.22 (+13.7%), but the strict
gate fails on warm decode (−0.09%) and shared-prefix decode (−0.82%); the
placement selector rejects the layout and retains coherent storage, so
placement is not yet a qualified blanket default. A single-pass `AB`
recheck at `0f2507b9dc87` reproduced the split: cold prefill +15.8% and
shared-prefix prefill +13.4%, against decode ratios 0.9945, 0.9946 and
0.9982, so the strict gate again rejected placement. The runtime now
supports two-phase arenas: `--collective_phase_select` binds coherent
storage to single-token decode stages while prefill and shape stages keep
the placed arena (`prepare.loom` configures both bases). A thermally
settled single-pass `AB` qualification of `ep4r46p` at `48` °C preserved
prefill gains (+15.7% cold, +13.3% shared prefix) but failed the unchanged
strict gate on decode (ratios 0.9977, 0.9980 and 0.9740); rank telemetry
links the shared-prefix decode loss to lower clocks after the placed
prefill. Phase selection therefore remains opt-in and coherent storage is
the default (`tools/mi100/results/2026-12-31-phase-select-ep4r46p.{csv,json}`).
The per-rank collective payload owner is selectable with
`--collective_owner_ordinal=N`; the telemetry planner and the rejected owner-2
strict gate on `ep4loop` are recorded in
`tools/mi100/results/2026-12-31-rank-owner-balance-ep4loop.{csv,json}`.
Decode remained 1,226
serial dispatches per step in 12.603 ms with no entry above 11.7%
(all-reduce 1.388 ms); the Q8 projection and head, Mistral5
attention/recurrence, and experts/routing/FFN groups took 3.58, 3.31 and
3.11 ms. A fresh pair of captures at `2ac99c7249` (coherent against placed,
`--launch_fusion=both`) measured prefill busy 337.900 against 307.771 ms,
large all-reduce 123.121 against 58.657 ms, non-collective 214.779 against
249.114 ms (+16.0%) and decode busy 12.546 against 12.577 ms; the placed
capture's slowest non-collective rank was 274.72 ms against 236.37 to
243.91 ms on the others
(`tools/mi100/results/2026-12-30-best-config-profile-2ac99c.{csv,json}`).

A subsequent bitwise-qualified package (`ep4exact`, source commit `f786bfa`)
adopts the collective rewrite, Q8 small-batch staging, fused GDP
convolution/decay and fused relu2 provider while keeping the strict gate
unchanged. Against `ep4r46`, one single-pass A/B at a 48 °C settle passed all
five metrics with identical output digests: cold decode 67.66 against 65.75
tok/s (+2.9%), cold prefill 1,547.40 against 1,425.24 (+8.6%), warm decode
64.56 against 62.61 (+3.1%), shared-prefix prefill 1,404.73 against 1,309.11
(+7.3%) and shared-prefix decode 64.14 against 62.21 (+3.1%)
(`tools/mi100/results/2026-12-31-exact-ab.{csv,json}`). A fresh profile of
`ep4exact` reduces decode from 1,226 to 1,130 dispatches (12.110 ms busy) and
the 512-token prefill from 2,518 to 2,454 dispatches (316.196 ms busy; large
all-reduce 99.481 ms, median 488.6 µs). The eight-token cluster router,
fused QKV decode projections and MXFP4 outlier-column rescue were excluded
because each changed probe output digests under the unchanged strict gate;
they remain documented candidates pending exact numerics or owner-approved
accuracy acceptance
(`tools/mi100/results/2026-12-31-best-exact-profile.{csv,json}`).

### Bitwise-qualified grouped MXFP4 expert provider

The int8-aiter fork adds a gfx908 W4A16 grouped MXFP4 expert projection at
`fa4ad3960a` (source
`aiter/ops/flydsl/kernels/gfx908_mxfp4_experts.py`, unit tests
`op_tests/flydsl_tests/test_gfx908_mxfp4_experts.py`, five passing). The
256-thread kernel owns one 64-row by 64-column tile: each 64-K stage decodes
E2M1 weights once for four 16-row F16/F32 MFMA slices, and out-of-window
E8M0 blocks replay in exact F32 order. Its checked-in code object and record
are `tools/mi100/testdata/aiter/aiter_mxfp4_experts_gfx908.{co,json}`
(sha256 `e6d6f285...`), built by
`tools/mi100/aiter_mxfp4_experts_code_object.py` and covered by
`//tools/mi100:aiter_mxfp4_experts_code_object_test`.

`tools/mi100/aiter_mxfp4_experts.loom` registers the kernel as a priority-22
provider of `@llm.ffn.grouped_generic.launch_large` for MXFP4 tag 39, kind 0
or 5, and the up and down model shapes. The Loom model-source fork's
`lib/platforms/portable/experts` (commit `57477b1e51`) includes it in the
`cooperative_wave64` product, so a gfx908 package build selects it without a
model or graph naming the kernel. The fixture
`//loom/src/loom/transforms/kernel/test:aiter_mxfp4_experts` checks that both
projection shapes select the 17-argument external dispatch. The rebuilt
package `ep4mxfp4` embeds the provider-selected launch and declares the code
object. A strict-gate single-pass A/B against `ep4exact` (server sha256
`cb0f4ac3...`, both arms settled below 48 °C) matched every output digest
bitwise and passed all five metrics:

| Metric | ep4exact | ep4mxfp4 | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 67.392 | 67.860 | 1.0069 |
| Cold prefill (tok/s) | 1,543.28 | 1,619.82 | 1.0496 |
| Warm decode (tok/s) | 64.363 | 64.632 | 1.0042 |
| Shared-prefix prefill (tok/s) | 1,361.03 | 1,474.93 | 1.0837 |
| Shared-prefix decode (tok/s) | 64.083 | 64.215 | 1.0020 |

The [run table](../tools/mi100/results/2026-12-31-mxfp4-ab.csv) and
[report](../tools/mi100/results/2026-12-31-mxfp4-ab.json) carry the record.
In a fresh profile capture of `ep4mxfp4` (profile server sha
`815f39f9c5f8`), `aiter_mxfp4_experts_gfx908` ran 2,240 times at workgroup
size 256×1×1 (1,662.86 ms summed over the capture), while
`grouped_mxfp4_mma_wave64_rows16` was not dispatched; the decode GEMV path
remains `grouped_mxfp4_gemv_wave64` (4,032 calls, 54.99 ms). The
[profile summary](../tools/mi100/results/2026-12-31-mxfp4-profile.json)
records it.

### Bitwise-qualified dense Q8 and decode GEMV providers

The int8-aiter fork adds three gfx908 FlyDSL kernels at
`ae9bd9af3a` (source under `aiter/ops/flydsl/kernels/`, unit tests under
`op_tests/flydsl_tests/`):

- `gfx908_q8_dense.py` (`aiter_q8_gemm_gfx908` and
  `aiter_q8_reduce_gfx908`, 4 passing tests): the priority-42 prefill
  provider for rows 256..512, tag 8, K 128..16384, N>=384. It always
  stages FP32 activations to FP16 through `stage_f32_f16`, runs a 128x128
  MFMA tile as sixteen 64-lane waves, and uses the baseline-matching
  `@aiter_q8_splits` (64x160/64 macro tiles, `mid_cap=3` for
  60<groups<=80, rows>=256, K>=2048). Checked-in code objects are
  `aiter_q8_gemm_gfx908.co` (sha256 `cf0d5a10...`) and
  `aiter_q8_reduce_gfx908.co` (`9c3a8214...`), with provenance
  `aiter_q8_dense_gfx908.json`. The provider is
  [`tools/mi100/aiter_q8_dense.loom`](../tools/mi100/aiter_q8_dense.loom).
- `gfx908_q8_k384.py` (`aiter_q8_k384_gfx908`, 2 passing tests): the
  priority-75 decode provider for the rows=1 K=384 fallback. A 256-thread
  workgroup owns sixteen columns through four 16-lane rows per wave;
  activations are staged once per workgroup into padded LDS blocks of 36
  words, and multiply, add, scale and the 16-lane reduction match the
  fallback GEMV bitwise. Its code object is
  `aiter_q8_k384_gfx908.co` (`ebda614f...`) with record
  `aiter_q8_k384_gfx908.json`.
- `gfx908_q8_tiled.py` (`aiter_q8_tiled_gfx908`, 2 passing tests): the
  priority-75 decode provider for K in {768, 1024, 4096, 12288},
  N>256. One 256-thread workgroup owns four columns; each thread decodes
  one block quarter across four columns while streaming 1024-element
  tiles from global memory; per-thread tile accumulation, four-wave thread
  reduction and the 64-lane XOR tree match the portable tiled and
  long-staged kernels bitwise. Its code object is
  `aiter_q8_tiled_gfx908.co` (`01a07365...`) with record
  `aiter_q8_tiled_gfx908.json`.

The code-object extractors are
`tools/mi100/aiter_q8_{dense,k384,tiled}_code_object.py` and the matching
`*_code_object_test.py` targets check digests and ABIs. The Loom fixtures
`aiter_q8_{dense,k384,tiled}.loom-test` check provider selection, and
`//loom/src/loom/transforms/kernel/test:test` passes 68 tests. Commit
`d802b36` in the Loom model-source fork adds the three providers to the
`dense_composition_wave64` product, so gfx908 package builds register
them automatically without model or graph names. The rebuilt `ep4q8`
package declares `aiter_q8_gemm_gfx908.co`, `aiter_q8_reduce_gfx908.co`,
`aiter_q8_k384_gfx908.co` and `aiter_q8_tiled_gfx908.co` alongside the
existing MXFP4 expert code object.

A single-pass strict-gate AB against `ep4mxfp4` (server sha256
`cb0f4ac3...`, order AB, settled below 48 °C) matched every output digest
bitwise and passed all five metrics:

| Metric | ep4mxfp4 | ep4q8 | ratio |
|---|---:|---:|---:|
| Cold decode (tok/s) | 68.580 | 70.703 | 1.0310 |
| Cold prefill (tok/s) | 1,618.97 | 1,669.79 | 1.0314 |
| Warm decode (tok/s) | 65.424 | 67.114 | 1.0258 |
| Shared-prefix prefill (tok/s) | 1,474.45 | 1,525.69 | 1.0347 |
| Shared-prefix decode (tok/s) | 64.962 | 66.924 | 1.0302 |

The [run table](../tools/mi100/results/2026-12-31-q8-dense-ab.csv) and
[report](../tools/mi100/results/2026-12-31-q8-dense-ab.json) carry the
record. In the fresh `ep4q8` profile capture (profile server sha
`815f39f9c5f8`, job digests unchanged), Q8 decode GEMV per-step profile
time moved from 0.348 ms `gemv_q8_0` + 0.899 ms `gemv_q8_0_tiled` +
0.392 ms `gemv_q8_0_longstaged` to 0.173 ms `aiter_q8_k384_gfx908` +
1.067 ms `aiter_q8_tiled_gfx908`, while staged/fused GEMV times were
essentially unchanged; prefill `aiter_q8_gemm_gfx908` ran 10,944 times
(1,284.14 ms summarized over the capture) and `aiter_q8_reduce_gfx908`
5,296 times (44.29 ms)
([profile summary](../tools/mi100/results/2026-12-31-q8-dense-profile.json)).

Mapped to the int8-aiter fork (Part 0), the same operations have these
candidates and these obstacles:

| Measured operation | int8-aiter candidate | What decides the adoption |
|---|---|---|
| All-reduce, 1.425 ms | The custom all-reduce with fused norm and quantization, verified on four GPUs | Graph-capture-safe buffers in the decode path; Loom's opt-in peer placement is the baseline to beat |
| Tiled/long-staged Q8 GEMV, 0.921 ms | The exact `aiter_q8_tiled_gfx908` and `aiter_q8_k384_gfx908` decode providers | Qualified: all output digests match and the strict gate passes all five metrics |
| Q8 prefill projections, 55.57 ms | The exact `aiter_q8_gemm_gfx908` + `aiter_q8_reduce_gfx908` staged MFMA provider | Qualified: all output digests match and the strict gate passes all five metrics |
| Grouped MXFP4 GEMV, 0.832 ms | The packed-expert path, verified on IQ2 weights | The weight format: MXFP4 against IQ2, and the adapters between them |
| Prefill grouped MXFP4 matrix multiplication, 64.436 ms | The new `aiter_mxfp4_experts_gfx908` grouped W4A16 kernel | Qualified: all output digests match and the strict gate passes all five metrics |
| Prefill large all-reduce, 54.827 ms | The custom all-reduce | The same as decode |
| Prefill chunked recurrence, 39.161 ms | None verified; the fork carries GDN modules untested on gfx908 | Stays with automatic generation |

## Recommended remaining implementation order

| Priority | Work | Phases |
|---|---|---|
| P0 | int8-aiter integration: the coverage inventory, the scale-contract decision, packaging, providers and oracle evidence | 0 |
| P0 | Competing providers per idiom: a qualified int8-aiter kernel by default, measured where the default is in doubt | 4, 0 |
| P0 | Collectives: the custom all-reduce with fused norm and quantization by default; placement and scheduling around it | 19, 0 |
| P0 | Quantized GEMV: adopt the int8-aiter GEMM where the scale contract allows; generate the rest from its evidence | 14 |
| P0 | MoE and attention: the unified attention by default and the packed-expert kernels as they qualify; generate alternatives from their evidence | 15, 16, 0 |
| P0 | Fusion of the glue around adopted kernels: epilogues, elementwise chains and decode boundaries | 4–8 |
| P0 | Whole-region planning and dispatch elimination | 17, 18 |
| P1 | Matrix and contraction generation beyond the adopted kernels | 13 |
| P1 | Register allocation, scheduling and memory hierarchy | 9–12 |
| P1 | Automatic schedule generation and hardware tuning | 21 |
| P2 | Persistent execution and advanced decoding | 20 |
| Continuous | Measurement, correctness and regression prevention | 1–3, 22, 0 |

## Evidence

- [Benchmark report and reproduction instructions](../tools/mi100/README.md)
- [Full-model measurements](../tools/mi100/results/2026-12-28-c1.csv)
- [Per-request timings](../tools/mi100/results/2026-12-28-c1-timings.csv)
- [Compiler microbenchmarks](../tools/mi100/results/2026-12-28-micro.csv)
- [Kernel geometry and timing measurements](../tools/mi100/results/2026-12-28-shapes.csv)
- [Q8 reference comparisons](../tools/mi100/results/2026-12-28-q8-matched.csv)
- [Four-GPU collective comparisons](../tools/mi100/results/2026-12-28-allreduce.csv)
- [MoE reference comparisons](../tools/mi100/results/2026-12-28-moe.csv)
- [Paged attention reference and diagnostic results](../tools/mi100/README.md#paged-int8-attention-on-gfx908)
- [int8-aiter fork: purpose, verified kernels and known limits](../../int8-aiter/README.md)
- [int8-aiter gfx908 build plan](../../int8-aiter/GFX908_BUILD_PLAN.md)
- [int8-aiter gfx908 op tests](../../int8-aiter/op_tests)
- [int8-aiter coverage inventory of the production graph](mi100-aiter-coverage.md)

The original plan is still substantially unfinished. The compiler now has
useful foundations, several demonstrated optimizations, and much better
measurement infrastructure. The largest remaining engineering task is
making Loom automatically generate and select the advanced computational
implementations demonstrated by the reference projects.
