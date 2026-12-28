# MI100 generic compiler roadmap implementation record

Date: 2026-12-25

Scope: implement the revised next-item compiler list for generic Loom
improvements that benefit MI100 (`gfx908`) without adding NemoChonk-specific
kernels or importing int8-vllm/int8-aiter quantization or INT8/G128 schemes.

## The nine-item list (complete)

1. Occupancy-aware register, wave, and launch planning.
2. Latency-aware loop load/staging scheduler.
3. Static specialization and branch elimination.
4. MFMA latency-aware contraction planning and AGPR retention.
5. Bank-aware shared-memory layout and safe arena lowering.
6. Pattern-based producer-consumer and epilogue fusion.
7. Vector memory and packed-dot lowering quality.
8. Generic launch amortization/command batching.
9. Generic sharded collective/runtime tuning.

## Item 1 — Occupancy-aware register, wave, and launch planning

Status: implemented; gates passing.

Changes:
- `loom/src/loom/target/residency.{h,c}`: added
  `loom_target_residency_plan_next_better_limits()`, deriving the next-better
  direct-resource limits (and golden-section derived-resource shedding) from
  the target residency model and tier ceiling.
- `loom/src/loom/codegen/low/frame.c`: added a spill-free allocation retry
  using the next-better limits. The trial is accepted only when it raises the
  whole-model residency tier, stays spill-free, does not increase packet
  moves, and meets the required tier; otherwise the original frame is kept.
- `loom/src/loom/codegen/low/planning_statistics.{h,c}` and
  `loom/src/loom/target/reporting/format_planning.c`: added
  `residency_tightening_attempts` / `residency_tightening_accepts` counters to
  text and JSON compile reports.
- Tests: `residency_test` planner cases, `frame_test`
  `ResidencyTighteningAttemptsNextTier` (attempts tightening; rejects a trial
  that cannot stay spill-free), and `format_test` report fields.

Targeted verification:
- `//loom/src/loom/target:residency_test` PASS
- `//loom/src/loom/codegen/low:frame_test` PASS (30 tests)
- `//loom/src/loom/target/reporting:format_test` PASS
- `//loom/src/loom/target/arch/amdgpu/planning:all` PASS (19 target tests,
  including occupancy)
- `//loom/src/loom/target/arch/amdgpu:target_info_test` PASS

## Item 2 — Latency-aware loop load/staging scheduler

Status: implemented; gates passing.

Changes:
- `loom/src/loom/transforms/scf/scf_pipeline.{h,c}`: added pass state and
  `auto-depth` option (0 or [2,16]). Policy-free counted loops with a proven
  global/constant/descriptor read-ahead load are staged automatically at the
  requested depth. Explicit `pipeline(...)` and `unroll(...)` policies remain
  authoritative. Auto candidates resolve in postorder after children so a
  rejected inner candidate no longer suppresses an eligible enclosing loop.
- `loom/src/loom/pass/builtin_registry.c`: registered `pipeline-scf-for` option
  schema/creator.
- `loom/src/loom/target/pipeline.c`: default target source loop pipeline enables
  `pipeline-scf-for{auto-depth=2}` through a generic uint32 pass option helper.
- `loom/src/loom/transforms/scf/BUILD.bazel`: added pass options/pipeline deps.
- Tests: new `scf_pipeline_auto.loom-test` cases cover automatic staging of a
  global-read loop, skipping non-read-ahead loops, honoring explicit unroll,
  and enclosing/nested loop selection. Updated three source-low goldens whose
  loops now stage automatically.

Targeted verification:
- `//loom/src/loom/transforms/scf/test:all` PASS (45 tests including
  `scf_pipeline_auto`)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (466 tests)
- `//loom/src/loom/target:pipeline_test` PASS

Isolated microbenchmark (`/tmp/mi100_item2/loop_stage_microbench.loom`,
generic 4096-thread x 256-iteration global load + 16-add body, gfx908,
dispatch_complete, batch 64, sampled 300 ms):
- Correctness passed both arms (expected sum 4096).
- Serial baseline (`auto-depth=0`): p50 62226 / 62319 ns.
- Staged default (`auto-depth=2`): p50 57450 / 57525 ns (~7.7% lower).
- Compile report staged: VGPR 5 (was 4), SGPR 12 (unchanged), occupancy 100%,
  spill_count 0, materialized_spill_storage_count 0, code 248 bytes (was 172);
  `source_low.loop_pipelines` records one `read_ahead/pipelined/depth=2` loop.
  No register blow-up or spills.

## Item 3 — Static specialization and branch elimination

Status: implemented; gates passing.

Changes:
- `loom/src/loom/transforms/symbol/boundary_specialization.c`: extended private
  function boundary specialization keys with exact materializable scalar
  argument facts. Calls with differing exact scalar values now fork the private
  callee; every clone receives the call-site exact fact through ordinary
  boundary propagation, which materializes the constant and lets canonical
  control-flow rewriting eliminate the now-constant branch. Cyclic SCCs retain
  declared contracts (`can_refine_argument_facts` false) to keep the fixed point
  finite.
- Tests: `refine_boundaries.loom-test` updated for the new constant-value
  specialization goldens and added two end-to-end binary-branch cases. Both
  `refine-boundaries` (whole) and
  `refine-boundaries{mode=encodings},canonicalize,symbol-dce` produce
  specialized helpers with `scf.if` folded away into direct arithmetic.
- Source-low goldens `argument_distribution`, `callable_address_carriers`,
  `callable_address_results`, and `return_materialization` now show constant
  call arguments folded into result constants or immediate load offsets.

Targeted verification:
- `//loom/src/loom/transforms/symbol/test:all` PASS (61 cases in
  `refine_boundaries` plus all symbol/template suites)
- Updated 4 source_low goldens pass; full source_low 466-test suite rerun after
  golden update.

Isolated microbenchmark (`/tmp/mi100_item3/m_bucket_microbench.loom`, generic
two-call-site noinline bucket helper with 8-op arms inside a 4096-thread x
256-iteration loop, gfx908, dispatch_complete, batch 32, sampled 200-250 ms):
- Correctness passed both arms (expected 6144 per thread).
- Assembly: new specialized helpers `bucket_update_spec0` / `_spec1` contain
  only the selected arm (no compare or branch); old shared helper contains
  `s_cmp_eq_i32` + `s_cbranch_scc0` with both arms.
- Compile report: branch_count 6 -> 5; instruction_count 72 -> 64; code bytes
  344 -> 312; VGPR 6 -> 6; SGPR 34 -> 34; occupancy 100%; spills 0; no
  materialized spill storage.
- Timing (new vs old binary, alternating runs): new p50 64464 / 64629 ns vs
  old 73472 / 73464 ns (~12.2% lower).

## Item 4 — MFMA latency-aware contraction planning and AGPR retention

Status: implemented; gates passing.

Changes:
- `loom/src/loom/target/arch/amdgpu/lower/source_type_mapping.c`: on the
  fixed-AGPR MFMA target (`MFMA_GFX908` profile), `vector.mma` results map to
  their native AGPR carrier instead of the generic VGPR carrier, except at
  callable boundaries where the direct-call ABI remains SGPR/VGPR. Extended
  `loom_amdgpu_join_result_type` so a mixed VGPR/AGPR vector join selects the
  native AGPR bank.
- `loom/src/loom/target/arch/amdgpu/lower/structural_plan.c`: structured loop
  state and CFG block argument carriers now join incoming edge/yield carriers
  through the target join policy. A loop-carried MFMA accumulator therefore
  stays in AGPR across iterations instead of bouncing via
  `v_accvgpr_write`/`v_accvgpr_read` every iteration.
- `loom/src/loom/target/arch/amdgpu/lower/control_operands.c` and
  `emit_support.c`, `materializers.c`: materialize AGPR values into VGPR when a
  consumer requires VGPR and materialize VGPR/AGPR into AGPR at loop entry or
  contraction boundaries.
- `loom/src/loom/target/arch/amdgpu/lower/fragment_memory/emit.c`: materialize
  an AGPR fragment-store payload to VGPR packet lanes before store packet
  encoding; retaining the native bank through a loop-carried MFMA accumulator
  previously let the store encode AGPR operands as if they were VGPRs.
- `loom/src/loom/target/arch/amdgpu/refs/target_refs.{h,c}`: added
  `loom_amdgpu_reg_class_id_is_agpr` for descriptor-set-independent AGPR
  class checks in the join callback.
- Tests: `mma_cdna1.loom-test` now includes a single loop-carried accumulator
  and a two-accumulator loop; both keep accumulators in AGPR across loop
  backedges with only entry and exit conversions. Direct `f32_mfma` and
  `chained_f32_mfma` retain callable VGPR results and chained MFMA reuse.
  `mma_cdna1_fragment_store.loom-test` covers a loop-carried MFMA result stored
  through `vector.fragment.store<result>`, verifying one AGPR-to-VGPR copy
  before the result packet stores.

Targeted verification:
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (463 runnable
  tests, 3 skipped)
- `//loom/src/loom/codegen/low/lower:all` PASS (17 tests)
- `//loom/src/loom/target/arch/amdgpu:target_info_test` PASS
- `//loom/src/loom/target:pipeline_test` PASS

Isolated contraction microbenchmark (`/tmp/mi100_item4/mfma_loop_microbench.loom`,
generic 120-wave x 256-iteration MFMA accumulation loop, gfx908,
dispatch_complete, batch 16, sampled ~200 ms):
- Correctness passed both arms (expected 1024.0).
- Assembly: old loop performed 4 `v_accvgpr_write_b32` + 4
  `v_accvgpr_read_b32` plus `s_nop` waits every iteration; new loop contains
  only `v_mfma_f32_16x16x4f32`, induction update, and branch, with conversions
  hoisted to prologue/epilogue and no waits inside the loop.
- Compile report: instruction_count 38 -> 35, code bytes 220 -> 208, VGPR 8 ->
  8, SGPR 5 -> 5, occupancy 100%, spills 0, materialized spill storage 0.
- Timing (old binary vs new binary): old p50 28629 / 28454 ns vs new 12704 /
  12629 ns (~55% lower).

## Item 5 — Bank-aware shared-memory layout and safe arena lowering

Status: implemented; gates passing.

Changes:
- `loom/src/loom/target/arch/amdgpu/analysis/lds_bank_service.{h,c}`: added
  `loom_amdgpu_lds_bank_service_model_set_geometry()` exposing the common bank
  count and bank-word byte width of the selected immutable target model set.
- `loom/src/loom/target/arch/amdgpu/lower/source_alloca_layout.{h,c}`:
  - Workgroup `buffer.alloca` placements promote their effective base
    alignment to the selected target LDS bank-word width (for example 4 bytes
    on gfx908), record that effective alignment, and retain it for memory
    planning. Targets without a complete bank model (for example gfx1200) keep
    the authored alignment.
  - Added compiler-owned workgroup arena reservations. Collective reduce and
    scan scratch is registered into the same `loom_source_storage_packing_t`
    before entry setup emits the single workgroup storage root, so it safely
    occupies alignment holes between non-overlapping source allocation ranges
    instead of always appending after the source arena.
  - Added reservation lookup by owner source operation for body lowering.
- `loom/src/loom/target/arch/amdgpu/lower/workgroup_storage.c`: registers every
  non-elided collective scratch reservation into the arena and validates the
  final packed arena requirement against the target workgroup storage limit,
  replacing the former shadow append arithmetic.
- `loom/src/loom/target/arch/amdgpu/lower/collective_reduce.c` and
  `collective_scan.c`: emit `low.storage.address` at the packed reservation
  offset from the shared workgroup arena (with a defensive independent-reserve
  fallback if registration is ever absent) instead of emitting a second
  storage reserve in the body.
- `loom/src/loom/target/arch/amdgpu/lower/memory.c`: feeds the effective packed
  root alignment from layout analysis into `root_minimum_alignment`, so bank
  service base-residue proofs use the physical layout guarantee rather than
  the weaker authored `align(...)` attribute.
- `loom/src/loom/analysis/source_storage_packing.c`: rejected overflowing
  excluded-range arithmetic with `OUT_OF_RANGE` instead of wrapping during
  placement.
- Tests:
  - New `workgroup_storage_bank_layout.loom-test` covers gfx908 bank-word
    alignment (two byte-tight allocations placed at offsets 0 and 8, arena
    align 4 / length 12), gfx1200 unmodeled fallback (offsets 0 and 5, align 1
    / length 9), and gfx908 collective scratch filling a 12-byte alignment
    hole between 4-byte and 16-byte allocations inside one 32-byte arena root.
  - `lds_bank_service_test` now checks the geometry query for gfx908, gfx1100,
    gfx1250, and the absent set, and `source_storage_packing_test` checks
    excluded-range overflow rejection.
  - Updated `memory_bank_service_narrow` (base-residue proof narrowed from
    all compatible residues to the bank-word-aligned common translation),
    `memory_preserving` (workgroup roots now align 4), and eight collective
    golden files for the single entry arena root and reserved offsets.

Targeted verification:
- `//loom/src/loom/analysis:source_storage_packing_test` PASS
- `//loom/src/loom/target/arch/amdgpu/analysis:lds_bank_service_test` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (464 passed,
  3 skipped; includes new bank layout test, workgroup storage limit, and
  branch-exclusive workgroup reuse)
- `//loom/src/loom/analysis:all`,
  `//loom/src/loom/target/arch/amdgpu/{analysis,check,planning}:all`,
  `//loom/src/loom/target/arch/amdgpu:all`, `//loom/src/loom/codegen/low:all`,
  `//loom/src/loom/target/arch/amdgpu/lower:all` PASS (134 tests)
- `//loom/src/loom/target/emit/native/amdgpu:all`,
  `//loom/src/loom/target/arch/amdgpu/test:all` PASS; sanitizer and shared-memory
  corpus suites PASS. `check_target_requirements_test` remains
  environment-limited because the attached gfx908 device skips the fixture's
  non-gfx908 target requirements.

Isolated arena microbenchmark
(`/tmp/mi100_item5/lds_arena_occupancy_microbench.loom`, generic 2400
workgroups x 256 threads, gfx908, dispatch_complete, batch 32, sampled ~80 ms,
alternating old/new binaries where old is the exact pre-item-5 compiler tree
with items 1-4 retained):
- Correctness passed both arms (expected constant 33153).
- Old layout appended the 16-byte workgroup reduce scratch after the 12800-byte
  source arena, yielding 12816 B LDS; new layout packs it into the 32-byte
  alignment hole before the large allocation, keeping 12800 B LDS.
- Assembly/report: group segment fixed size 12816 -> 12800; instruction count
  79 -> 79; code bytes 408 -> 404; VGPR 7, SGPR 5 unchanged; spills 0;
  residency limited by `amdgpu.lds` improves from 4 to 5 resident subgroups
  per SIMD (40% -> 50% occupancy).
- Timing (new vs old binary, alternating runs): new p50 359446 / 359557 /
  359431 ns vs old 424201 / 424338 / 423658 ns; median p50 359446 vs 424201 ns
  (~15.3% lower).

Isolated bank-alignment microbenchmark
(`/tmp/mi100_item5/lds_bank_microbench.loom`, generic 960 workgroups x 64
threads with 512 iteration 16-bit LDS load/add/store loop, gfx908,
dispatch_complete, batch 64, sampled ~80 ms, same old/new compiler split):
- Correctness passed both arms (expected 513).
- Old layout placed the interfering second allocation at offset 2 inside the
  workgroup arena (130 B LDS); new bank-word-aware layout places it at offset
  4 (132 B LDS). Assembly offsets changed from 0/2 to 0/4; instruction count,
  code bytes (30/156 B), VGPR 3, SGPR 5, spills 0, and 100% occupancy are
  unchanged.
- Timing (new vs old, alternating runs): new p50 56136 / 55704 / 56281 ns vs
  old 57014 / 56683 / 57833 ns; median p50 56136 vs 57014 ns (~1.5% lower).
  The narrow gain is consistent with only the bank-word boundary alignment
  changing; the primary proof improvement is the narrowed base-residue
  guarantee in bank-service analysis.

## Item 6 — Pattern-based producer-consumer and epilogue fusion

Status: implemented; gates passing.

Changes:
- `loom/src/loom/transforms/loop/loop_fusion.c`: extended the pattern-based
  loop-fusion pass beyond pure consumers:
  - Added recursive effect collection over ordinary view/vector/fragment loads
    and stores. Volatile/atomic flags, hints, fences, unknown effects, and
    unrecognized memory forms reject fusion.
  - Added legality for producer-consumer and epilogue patterns: pure producer
    into memory-reading/writing consumer, read-only producer into read-only
    consumer, writing producer only with a memory-free consumer, and read
    producer into writing consumer when every consumer write is proven disjoint
    from every producer read by view-reference roots/origins/alias scopes or
    restrict independence.
  - Added lane-value forwarding that replaces consumer
    `vector.extract(producer_result[i])` uses with the producer's inserted
    `vector.insert` lane value and retires the unused producer
    `vector.insert` operation.
  - When a producer vector column's only uses are forwarded lane extracts, a
    result is not used outside the consumer loop, its yielded insert result is
    used only by that yield, and its carried block argument is used only as the
    insert destination, fusion omits that carried vector column entirely instead
    of materializing it across the fused loop. Other carried columns remain.
- `loom/src/loom/transforms/loop/BUILD.bazel`: added direct dependencies for
  view operations, view-region disjointness helpers, and reference facts.
- `loom/src/loom/target/pipeline.c`: wired `loop-fusion` plus conditional
  cleanup into the target source loop stage before loop pipelining/unrolling
  (both the ordinary source pipeline and worker body path).
- Tests:
  - `loop_fusion.loom-test` gained five positive and three negative cases:
    pure producer with memory-writing epilogue store; read-only producer and
    read-only consumer; disjoint read producer and epilogue store with
    `buffer.assume.noalias`; aliasing epilogue rejection; volatile epilogue
    rejection; writing producer with memory consumer rejection; mixed elided
    and retained vector columns.
  - New `loop_epilogue_fusion.loom-test` verifies the default source pipeline
    produces one fused low loop with no lane-carried vector state.

Targeted verification:
- `//loom/src/loom/transforms/loop/test:all` PASS (`loop_fusion` 19 cases)
- `//loom/src/loom/transforms/...` PASS (311 passed, 1 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (including new
  epilogue fusion source-low case; existing goldens unchanged)
- Relevant corpus suites (`control/loop`, `kernel/workgroup`, `sanitizer`,
  `authoring/hip`, `checked_benchmarks`) PASS.

Isolated epilogue-fusion microbenchmark
(`/tmp/mi100_item6/epilogue_fusion_compute_microbench.loom`, generic 1200
workgroups x 256 threads, outer 2 x inner 32 lane producer/extract-sum loops
producing a final per-thread sum, gfx908, dispatch_complete, batch 16, sampled
~60 ms, alternating pre-item-6 and item-6 compiler binaries):
- Correctness passed both arms (expected constant 992.0).
- Pre-item-6 assembly kept the two inner loops and lane-carried vector:
  instruction count 222, code 1400 B, VGPR 37, SGPR 72, spills 0, residency
  limited by `amdgpu.vgpr` at 6 resident subgroups/SIMD (60% occupancy).
- Item-6 assembly fuses the loops and erases the lane-carried vector column:
  instruction count 25, code 108 B, VGPR 3, SGPR 8, spills 0, 10 resident
  subgroups/SIMD (100% occupancy, `max_waves` limited).
- Timing (new vs old, alternating runs): new p50 18438 / 17446 / 20031 ns vs
  old 332696 / 333857 / 332670 ns; median p50 18438 vs 332696 ns (~94.5% lower).

## Item 7 — Vector memory and packed-dot lowering quality

Status: implemented; gates passing.

Changes:
- Replaced `loom/src/loom/transforms/view/load_coalescing.{h,c}` with
  `memory_coalescing.{h,c}` and generalized source coalescing:
  - Scalar `view.load` runs from adjacent coordinates of one view are combined
    into one `vector.load` plus lane extracts for 8/16/32/64-bit integer
    payload and float element types, bounded to a 128-bit footprint (up to 16
    i8, 8 i16/f16/bf16, 4 i32/f32, or 2 i64/f64 lanes). Multiple adjacent
    accesses are gathered from both sides of the visited op so cleanup
    traversal order does not split a run.
  - Added matching `view.store` run coalescing into one `vector.store` over a
    `vector.from_elements` construction, preserving cache scope/temporal policy
    and `root_in_bounds`/`type_disjoint` memory flags. Volatile, atomic, and
    other non-ordinary memory flags remain scalar; non-adjacent indices,
    differing views, differing cache policies, and differing element types
    reject coalescing.
- `loom/src/loom/transforms/view/combine_patterns.c`: registered the new store
  coalescing pattern alongside the load pattern.
- `loom/py/loom/target/arch/amdgpu/descriptors/matrix.py`, `sets.py`,
  `descriptors/contracts.py`: added `src2_inline` descriptor forms for
  `v_dot2_f32_f16` and `v_dot2_f32_bf16` using the source-inline f32 enum
  immediate on VOP3P SRC2, and wired them into all CDNA/RDNA descriptor sets.
- `loom/py/loom/target/arch/amdgpu/contracts/dot.py`: added zero-accumulator
  contract rules for `vector.dot2f` (f16 and bf16) selecting the inline SRC2
  float-zero form; non-zero and dynamic accumulators keep the register form.
  This removes zero-register materialization and the accumulator operand on
  native grouped-dot instructions, including CDNA1 `v_dot2_f32_f16`.
- Tests:
  - `loom/src/loom/transforms/view/test/load_coalescing.loom-test` gained i32,
    i64, f32-run, and i8-run load cases, f16/f32 store runs (including
    preserved `root_in_bounds|type_disjoint` flags), and negative store cases
    for volatile flags, non-adjacent coordinates, differing cache policies, and
    differing views (14 new cases).
  - `loom/src/loom/target/arch/amdgpu/test/source_low/packed_dot_gfx908.loom-test`
    now covers CDNA1 dot4i signed/unsigned, unit-multiplicand SAD, mixed-sign
    dot4i fallbacks, dot8i4 native and mixed fallbacks, f16 dot2 native and
    inline zero accumulator, and bf16 dot2 fallback.
  - `loom/src/loom/target/arch/amdgpu/test/source_low/packed_dot.loom-test`
    gained f16 and bf16 zero-accumulator `dot2f` inline SRC2 cases.
  - `loom/py/loom/target/arch/amdgpu/descriptors_test.py` verifies the dot2
    inline descriptor shape and float immediate domain.
  - Updated source-low goldens that now coalesce scalar load/store runs
    (including `memory_packed_half_loads.loom-test`, now one b32 load and one
    b32 store) and address/carrier goldens where 64-bit stores pack into b128.

Targeted verification:
- `//loom/src/loom/transforms/view/test:all` PASS (9 tests)
- `//loom/src/loom/transforms/vector/test:all` PASS (49 tests)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS
- `//loom/py/loom/target/arch/amdgpu:descriptor_integration_test` PASS
- `//loom/py/loom/target/arch/amdgpu/contracts:contracts_test` PASS
- `//loom/src/loom/target/emit/native/amdgpu/test:assembly`,
  `:packed_integer_dot`, `:dot_wait_windows` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (465 passed,
  3 skipped)

Isolated vector-memory coalescing microbenchmark
(`/tmp/mi100_item7/vector_memory_coalescing_microbench.loom`, generic 1200
workgroups x 256 threads, each thread copies four contiguous i32 elements
through scalar view load/store runs, gfx908, dispatch_complete, batch 32,
sampled ~30 ms, alternating pre-item-7 and item-7 compiler binaries):
- Correctness passed both arms (`1228800`-element iota copy).
- Pre-item-7 emitted four `global_load_dword` and four
  `global_store_dword` instructions (plus per-store waits): 19 instructions,
  116 B code, 5 final VGPRs, 12 SGPRs, 0 spills, 100% occupancy.
- Item-7 coalesces both runs into one 128-bit vector load and one 128-bit
  vector store: 10 instructions, 56 B code, 8 final VGPRs (wider aligned
  carrier), 12 SGPRs, 0 spills, 100% occupancy.
- Timing (new vs old, alternating runs): new p50 15118 / 16150 / 15483 ns vs
  old 21622 / 21871 / 20925 ns; median p50 15483 vs 21622 ns (~28.4% lower).

Isolated packed-dot zero-accumulator microbenchmark
(`/tmp/mi100_item7/packed_dot2_zero_microbench.loom`, generic 1200 workgroups x
256 threads, 256-iteration scalar accumulation over a loop-invariant f16
`vector.dot2f` with zero accumulator, gfx908, dispatch_complete, batch 32,
sampled ~30 ms, alternating pre-item-7 and item-7 compiler binaries):
- Correctness passed both arms (expected constant 513.0).
- Pre-item-7 materialized a zero VGPR for the grouped dot; assembly had 24
  instructions, 128 B code, 5 final VGPRs, 12 SGPRs, 0 spills, 100% occupancy.
- Item-7 uses `v_dot2_f32_f16 ... , 0` inline SRC2: 23 instructions, 124 B
  code, 4 final VGPRs, 12 SGPRs, 0 spills, 100% occupancy.
- Timing (new vs old, alternating runs): new p50 54045 / 53787 / 53764 ns vs
  old 53952 / 54874 / 54781 ns; median p50 53787 vs 54781 ns (~1.8% lower,
  within run-to-run variance). The reliable evidence is the removed
  instruction/register and exact inline encoding, not an isolated speedup claim.

## Item 8 — Generic launch amortization/command batching

Status: implemented; gates passing.

Changes:
- `loom/src/loom/runtime/execution/execution.{h,c}`: added
  `loom_runtime_execution_dispatch_batch`, which records an ordered sequence
  of direct dispatches into one one-shot HAL command buffer for the execution's
  dispatch queue family. The recording contains an acquire-system visibility
  barrier at entry, a dispatch-domain memory barrier between consecutive
  dispatches, and a release-system barrier at exit; one queue execution
  publishes one accepted work value on the existing execution timeline. A
  one-entry batch takes the direct queue-dispatch path, and a rejected batch
  leaves the timeline untouched.
- `loom/src/loom/runtime/execution/dispatch.{h,c}`: added
  `loom_runtime_dispatch_batch_issue` and
  `loom_runtime_dispatch_batch_entry_t`, mapping each prepared direct
  descriptor's authored logical bindings to its reflected HAL binding slots,
  validating arity/null storage, and allocating only transient binding-ref
  scratch. Runtime direct stages can now amortize submission and timeline
  synchronization across a sequence while preserving ordered visibility.
- Tests:
  - `loom/src/loom/runtime/program/executable_test.cc` added
    `DispatchBatchPreservesOrderedVisibility`, compiling a direct
    `increment_groups` stage and verifying four ordered batch dispatches on
    one binding produce the expected +28 result only after all four complete,
    while a mismatched binding arity rejects synchronously without advancing
    the timeline.
  - Runtime call sites compile through the shared execution/dispatch headers;
    existing execution and program suites remain green.

Targeted verification:
- `//loom/src/loom/runtime/execution:all` PASS (3 tests)
- `//loom/src/loom/runtime/program:all` PASS (13 passed, 2 skipped; includes
  `executable_test.cc` changes)
- `//loom/src/loom/tooling/target/amdgpu/serve:jit_test` filtered to
  `*DispatchBatch*` PASS on attached MI100 (2 parameterizations)

Isolated runtime launch-batching microbenchmark
(`loom/tooling/target/amdgpu/serve:dispatch_batch_benchmark`, model-runtime
direct `increment_groups` stage, eight ordered dispatches per batch, 32
alternated measured rounds after 8 warmup rounds on attached MI100):
- Correctness passed (`114/114` on first two elements, `100` on the rest after
  a two-dispatch batch).
- Direct queue dispatch vs one command-buffer batch, three process runs:
  - host submit p50: direct 30210-30710 ns vs batch 15140-15690 ns
    (~49.8% lower); per dispatch 3776-3838 ns vs 1892-1961 ns.
  - completion p50 including execution: direct 102441-102631 ns vs batch
    64120-65770 ns (~37.2% lower); per dispatch 12805-12828 ns vs 8015-8221 ns.
- The batch path trades one reusable command-buffer recording for eight
  direct queue submissions, amortizing submission and timeline synchronization
  while preserving ordered dispatch visibility.

## Item 9 — Generic sharded collective/runtime tuning

Status: implemented; gates passing.

Changes:
- Added `loom/src/loom/transforms/kernel/combine_patterns.{h,c}` with a
  source-combine provider that fuses maximal adjacent runs of compatible
  `kernel.workgroup.reduce` operations into one multi-payload reduction:
  - Operations merge only when they are contiguous in one block, have the same
    combining kind and math flags (including `preserve`), and no later
    reduction in the run consumes an earlier result. A dependent reduction
    ends the fused prefix so sequential dependency chains remain separate.
  - Operand/result order, result types, and result names are preserved. The
    original reductions are replaced and erased through the rewriter.
- Registered the kernel source-combine provider in
  `loom/src/loom/transforms/cleanup/configured.c` and BUILD dependencies so the
  default source cleanup/combine pipeline runs it for every target.
- The verifier, workgroup collective legalization, and AMDGPU lowering already
  support multi-payload `kernel.workgroup.reduce`. With compatible reductions
  coalesced, lowering emits one shared workgroup scratch reservation and one
  shared set of cross-wave guards/barrier phases per payload group instead of
  duplicating them per reduction. This is generic sharded-collective lowering
  quality (multi-wave workgroups and multi-payload reduction groups) rather
  than a model-package kernel change; runtime collective dispatch keeps the
  same shared-arena contract.
- Tests:
  - New `loom/src/loom/transforms/kernel/test/workgroup_collective_fusion.loom-test`
    covers merging adjacent scalar f32 reductions, mixed scalar/vector f32
    reductions, adjacent addi reductions, and adjacent `preserve` reductions;
    it also verifies that different kinds, different math flags, dependent
    chains, and reductions separated by another operation remain separate.
  - New `loom/src/loom/target/arch/amdgpu/test/source_low/workgroup_collective_fusion_gfx908.loom-test`
    verifies gfx908 MI100 lowering of two distinct f32 payload reductions
    through one packed 16-byte workgroup arena reservation and shared barriers.
  - `subgroup_collective_cdna3.loom-test` updated: its adjacent compatible
    reductions now lower as one multi-payload reduction (4 -> 3 static
    barriers in that kernel; previously duplicated scratch/address setup is
    removed).
  - `loom/src/loom/transforms/cleanup/patterns_test.cc` updated for the new
    kernel source-combine provider and checks registry coverage for
    `LOOM_OP_KERNEL_WORKGROUP_REDUCE`.
  - `loom/src/loom/runtime/device/device_group_test.cc` added
    `SharedArenaReusesDeviceGroupRequest`, validating the group-owned
    peer-visible shared arena contract used by sharded collectives on a single
    GPU: nonzero common device address, smaller-request reuse with the same
    pointer/address, larger-request rejection, and invalid-mask rejection.

Targeted verification:
- `//loom/src/loom/transforms/kernel/test:all` PASS (including 8-case
  `workgroup_collective_fusion`)
- `//loom/src/loom/transforms/cleanup:patterns_test` PASS
- `//loom/src/loom/transforms/...` PASS (312 tests pass, 1 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (includes new
  gfx908 fusion test and updated CDNA3 golden)
- `//loom/src/loom/tooling/target/amdgpu/serve:device_group_test` filtered to
  `SharedArenaReusesDeviceGroupRequest` PASS on attached MI100
- Consolidated item-specific gate run across residency/frame/planning,
  scf/symbol/loop/view/vector/kernel transforms, analysis, AMDGPU
  analysis/lowering, codegen lowering, runtime execution/program, pipeline,
  source-low, and Python descriptor/contract tests PASS (772 pass, 5 skipped)

Isolated collective-fusion microbenchmarks
(`/tmp/mi100_item9/workgroup_collective_fusion_microbench.loom` and
`/tmp/mi100_item9/workgroup_collective_fusion_loop_microbench.loom`, generic
1200 workgroups x 256 threads, gfx908, dispatch_complete, batch 32,
alternating pre-item-9 and item-9 compiler binaries):
- One-shot pair, each workgroup loads two f32 inputs, performs two adjacent
  `workgroup.reduce<addf>` operations, and stores both results:
  - Correctness passed both arms (expected 256.0 and 512.0).
  - Pre-item-9: 103 instructions, 536 B code, 4 execution barriers, 16
    control instructions, 44 vector ALU, 15 scalar ALU, 7 final VGPRs
    (rounded allocation 8), 16 SGPRs, 32 B LDS, 0 spills.
  - Item-9: 79 instructions, 432 B code, 2 execution barriers, 10 control
    instructions, 34 vector ALU, 11 scalar ALU, 8 final VGPRs (rounded
    allocation 8), 16 SGPRs, 32 B LDS, 0 spills.
  - The fused kernel removes 24 instructions, 104 B of code, 2 static
    barriers, and 6 control operations with the same rounded register/LDS
    allocation and no spills.
- Eight-iteration pair loop, lowering adjacent pair reductions inside a
  counted loop to amplify barrier cost (expected 9216.0 and 11264.0):
  - Correctness passed both arms; three alternating process runs each.
  - Pre-item-9: 120 instructions, 612 B code, 4 execution barriers, 11 final
    VGPRs (rounded 12), 16 SGPRs, 32 B LDS, 0 spills; p50 samples
    33388 / 32728 / 33197 ns (median 33197 ns).
  - Item-9: 104 instructions, 548 B code, 3 execution barriers, 12 final VGPRs
    (rounded 12), 16 SGPRs, 32 B LDS, 0 spills; p50 samples
    32160 / 32177 / 29562 ns (median 32160 ns).
  - Median p50 33197 -> 32160 ns (~3.1% lower); all three item-9 p50 samples
    were below all three pre-item-9 samples. The reliable resource evidence is
    the removed instructions/code/barrier per fused pair; the timing gain is
    modest and workload-dependent.

## Round 2 — Automatic loop scheduling follow-ups

Date: 2026-12-25

Status: implemented; gates passing.

These are generic SCF pass adjustments; no model package, quantization
format, or target architecture was changed.

### Auto-pipeline small-trip gate

- `loom/src/loom/transforms/scf/scf_pipeline.c`: automatic
  `pipeline-scf-for{auto-depth=D}` now rejects policy-free loops whose facts
  prove every possible trip count is at most `D`. This avoids generating
  prologue/drain and guarded-loop overhead for loops too short to amortize a
  pipeline queue. Ranged bounds are handled conservatively; unknown, floating,
  overflow-prone, or unbounded trip counts still fail open to the existing
  auto selection path. Explicit `pipeline(...)` policies are untouched.
- Tests: two new cases in
  `loom/src/loom/transforms/scf/test/scf_pipeline_auto.loom-test` (short exact
  two-trip loop and ranged two-trip loop) verify both stay structured under
  `pipeline-scf-for{auto-depth=2}`.

### Auto-unroll recurrence selection

- `loom/src/loom/transforms/scf/scf_unroll.c`: added `unroll-scf-for`
  option `auto-factor` (0 or [2,16]). When enabled, a one-time pre-phase
  snapshots the function's loops and schedules only innermost, policy-free,
  single-block loops with carried results, at least one load, dependent
  consumer work, read-only effects (no writes or ordered operations), body
  scheduling units <= 64, proven trip count > factor, and a scaled step that
  fits the index carrier. Scheduled selection reuses the existing recurrence
  tile schedule at the auto factor. Because candidates are collected once from
  the pre-pass function, generated main/tail loops are not revisited and code
  growth is bounded (materialized operations <= 256 per loop).
- `loom/src/loom/transforms/scf/scf_unroll_tile.{h,c}`: added
  `loom_scf_unroll_recurrence_body_eligible`, a side-effect-free body preflight
  using the same schedule classifier as recurrence tiling.
- `loom/src/loom/pass/builtin_registry.c`: registered the `auto-factor` option
  schema and creator parsing; `loom/src/loom/target/pipeline.c` invokes
  `unroll-scf-for{auto-factor=4}` in the target source loop unrolling stage.
- Tests:
  - New `loom/src/loom/transforms/scf/test/scf_unroll_auto.loom-test` covers
    automatic recurrence scheduling, single-pass (non-repeated) unrolling,
    explicit unroll precedence, pipeline policy skip, write-body skip, short
    trip-count skip, innermost-only selection, and resultless loop skip.
  - Updated `divergent_loop_carry` and `memory_global` source-low goldens:
    eligible read-only accumulation loops now select 4x recurrence scheduling
    (with tail loops when the static trip count is not divisible).

Isolated microbenchmark notes (current compiler binary vs the pre-round
`/tmp/lb_depth2` compiler wrapper, gfx908, one benchmark at a time):
- `attend_selected`: 401 -> 232.8 us (-42%), 730 instructions, VGPR 28,
  90% occupancy.
- `gemv_q8_0`: 64.2 -> 57.9 us (short exact-trip loop no longer auto-pipelined;
  minimal body does not benefit from recurrence tiling).
- `grouped active64` fixture: ~82 -> ~78 us (-5-6%).
- `sparse_qk` decode fixture: 81.0 -> 56.4 us (-30%).
- `sparse_qk` prefill fixture: 1251.8 -> 1021.9 us (-18%).
- Routing triple fixture: 2496.5 -> 2302.1 us (-8%).
- `wide_row` and `macro64` fixtures were unchanged by auto-unroll in these
  isolated runs.

Caveats: these are isolated fixture measurements on an idle MI100 whose
`rocm-smi` clocks show 300 MHz sclk / 1200 MHz mclk until load ramps; treat
the percentages as relative codegen evidence rather than served end-to-end
claims until the aggregated served model benchmark is rerun.

### Symbolic relation provenance through affine arithmetic

- `loom/src/loom/analysis/symbolic_expr.{h,c}`: retained the affine relation
  predecessor (`source_relation_value_id`) when an assumed value with a
  constant offset is used by subsequent constant add/sub/multiply/shift
  arithmetic. The materialization relation value remains unchanged; the extra
  provenance only adds relation candidates consulted by proofs, with the
  existing affine matcher still validating every scaled offset.
- `loom/src/loom/analysis/symbolic_expr_proof.c`: condition-relation proof
  anchors now include expression-level relation values and inherited affine
  relation sources. This fixes a compile regression where auto-unrolled
  offset lanes (`i+1`, `i+2`, `i+3`) lost their `index.assume` upper-bound
  relation after the lane value was shifted/scaled into a vector access,
  causing the memory-footprint verifier to reject a valid grouped-MXFP4
  kernel. `loom/src/loom/transforms/pipeline/worker_materialization.c` remaps
  the retained source value alongside existing expression relations.
- Test: `SymbolicExprTest.OffsetAssumedRelationProvesScaledBoundAfterArithmetic`
  in `loom/src/loom/analysis/symbolic_expr_proof_test.cc`.

Targeted verification:
- `//loom/src/loom/transforms/scf/test:all` PASS
- `//loom/src/loom/transforms/vector/test:all` PASS (52 tests)
- `//loom/src/loom/analysis:symbolic_expr_proof_test` PASS (including new
  offset-relation regression case)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (467 pass,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- Served package compile smoke: `ep4multi10` four-rank package reports
  `kernels=712 compile_errors=0 compile_warnings=0` with the auto-unroll
  pipeline enabled.

### Auto-unroll linear write-body selection

- `loom/src/loom/transforms/scf/scf_unroll.{c}` auto selection now chooses a
  schedule per candidate: read-only carried loops still use the recurrence
  tile, while loops whose flat body contains only ordinary reads/writes and at
  least one write use linear strip-mining (`factor=4`). Linear emission clones
  iterations in original order, preserving store ordering and carried state
  without interleaving. Ordered/convergent/non-memory effects remain excluded;
  resultless loops are capped at 16 scheduling units and carried bodies at 64
  (factor * units <= 256).
- `loom/src/loom/transforms/scf/scf_unroll_tile.{h,c}`: added
  `loom_scf_unroll_linear_body_eligible` to inspect the classified body
  effects and operation count using the same schedule body classifier.
- Tests: `scf_unroll_auto.loom-test` now verifies carried and resultless write
  loops unroll linearly, dynamic write loops use guarded lanes, and bodies with
  ordered barriers stay structured. Updated six source-low goldens whose
  simple write loops now unroll (`addtid`, `cooperative_pipeline`,
  `loop_epilogue_fusion`, `memory_private_descending`,
  `uniform_vector_extract`, `vector_packetization`); the large-body
  `memory_loop_addresses` checks remain unchanged.

Isolated fixture checks (gfx908, one benchmark at a time, same compiler binary
before/after the change except where noted; p50 operation time):
- `gdp.output` (`/tmp/gdp_out.loom`): 306.99 -> 258.35 us (-15.8%; repeat
  267.82 us, within run variance; manual linear-u4 fixture 255.12 us).
- `gdp.convolution_tiled` (`/tmp/gdp_conv.loom`): 393.88 -> 375.24 us (-4.7%;
  repeat 375.22 us; manual linear-u4 fixture 370.79 us).
- Previously tracked fixtures rechecked with the same binary: attend 227.4 us,
  grouped active64 77.0 us, macro64 440.6 us, routing triple 2,307.5 us,
  sparse_qk decode 55.0 us, sparse_qk prefill 1,027.5 us, wide_row 19.9 us;
  all within baseline variance (no write-loop regression detected).
- Served package compile smoke after the cap: `ep4multi10` four-rank package
  boots `kernels=712 compile_errors=0 compile_warnings=0`.

Targeted verification:
- `//loom/src/loom/transforms/scf/test:all` PASS (43 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (467 pass,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS

### Memory coalescing across transparent pure operations

- `loom/src/loom/transforms/view/memory_coalescing.c`: adjacent scalar
  `view.load`/`view.store` runs may now span intervening pure, non-memory,
  non-convergent operations instead of requiring literal op adjacency. Load
  coalescing keeps the combined `vector.load` at the first load and places each
  lane extract at its original load site; store coalescing builds the combined
  vector and store at the last store site so all stored values remain
  available. The eligibility check rejects regions, effects/fences, hints, and
  non-pure operations.
- Dynamic innermost-coordinate loads remain on the immediate-adjacency path:
  crossing a pure op there could create a vector footprint whose bound is not
  implied by loop-unrolled per-lane assumptions (caught by the `ep4multi10`
  package compile gate on `sparse_indexer`). Static-innermost load runs retain
  the new path.
- Tests: `load_coalescing.loom-test` adds pure-op separated load/store runs,
  pure-op separated returned loads, and negative cases for intervening loads
  and dynamic innermost-coordinate loads. Updated source-low goldens for
  affected query-carrier stores and the fused loop epilogue store (now one
  128-bit store instead of four scalar stores).

Targeted verification:
- `//loom/src/loom/transforms/view/test:all` PASS (9 tests, including added
  coalescing cases)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (469 pass,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- Served package compile smoke: `ep4multi10` four-rank package boots
  `kernels=712 compile_errors=0 compile_warnings=0`.

### Bank-conflict-aware workgroup RHS view layout

- `loom/src/loom/transforms/view/workgroup_rhs_layout.{h,c}` + pass
  `workgroup-rhs-layout`: on AMDGPU target functions, rewrites rank-2 static
  workgroup scratch views used by `vector.fragment.load<rhs>` when the row
  stride is an exact 128-byte bank period. All direct views of the same
  `buffer.alloca<workgroup>` must share rank-2 static extents, element width,
  and zero byte offset, and may only be consumed by ordinary view/vector
  memory accesses; the pass assigns one shared `encoding.layout.strided
  [1, stride + pad]` layout (8 bytes = two banks of padding, preserving a
  non-overlapping row extent) and grows the allocation to the padded extent.
  Other strides, dynamic or overlapping shapes, reference views, and non-view
  uses remain unchanged. The pass is only invoked during source preparation
  before target legalization/linearization, so the logical view coordinates
  stay unchanged while RHS fragment loads become bank-distributed.
- `loom/src/loom/target/pipeline.c`: wires the pass after
  `decompose-view-transports` in the source preparation pipeline before eager
  target legalization.
- `loom/src/loom/pass/builtin_registry.c`: registers the pass in sorted
  descriptor order.
- Tests: new `workgroup_rhs_layout.loom-test` covers a padded 64x64 f16/xi16
  shared view pair with allocation growth and layout propagation, plus negative
  cases for a non-bank-period stride and an overlapping padded extent.

Isolated fixture evidence (gfx908, one benchmark at a time):
- `q8_m512_k4096_n1024` macro64 fixture p50: 442.6 -> 370.3 us (-16.3%),
  matching the earlier hand-transposed-layout experiment (~368 us).
- Step-0 3.2k served diagnostic capture (`/tmp/r4_profile_3k`, four-rank
  `ep4multi10`, greedy outputs identical to the prior capture hashes
  `1fea7fa033172621` / `854881cb0acac7b5`): `llm.portable.mma.macro64`
  1639.9 -> 1543.5 ms/rank prefill (-5.9%) and 125.1 -> 106.8 ms/rank decode
  capture (-14.7%); `macro32` decode 11.15 -> 10.20 ms (-8.5%); prefill total
  5082.1 -> 5011.7 ms/rank (-1.4%) and decode capture total 311.8 -> 292.3
  ms/rank (-6.2%). These are single-capture diagnostics with clock/warm-load
  variance, not a served A/B claim.
- Package compile smoke: `ep4multi10` boots `kernels=712 compile_errors=0
  compile_warnings=0` on all four ranks.

Targeted verification:
- `//loom/src/loom/transforms/view/test:all` PASS (10 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (477 pass,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS

### Final Round 2 served diagnostics (greedy C1, diagnostic only)

Two sequential greedy C1 diagnostic probes on the four-rank `ep4multi10`
package (`agents/tmp/route_tune/run_c1_probe.sh`, 256 output tokens, four-rank
fan-out, frozen corpus) were captured after the commits above:

- pre-layout commit `ddbe42d56e` (00:47-00:49 UTC) vs final commit `a7a7165786`
  (01:05-01:07 UTC); known-answer four-rank output identical and correct in
  both, all 8 probe request content hashes identical across the two runs.
- W5-shaped ~3.2k cold prompts: median prompt `6364.98 -> 6210.47 ms`
  (`-2.43%`), median decode `49.17 -> 49.56 ms/step` (`+0.79%`, per-prompt
  ranges `48.75-49.67` vs `49.10-49.99 ms/step`).
- 17.5k warm-prefix fill: median prompt `39374.0 -> 38460.6 ms` (`-2.32%`),
  warmed-turn prompt median `443.71 -> 436.36 ms` (`-1.66%`).
- 17.5k warmed decode: median `52.89 -> 53.16 ms/step` (`+0.51%`, ranges
  `52.59-53.03` vs `52.83-53.27 ms/step`).

These are **greedy diagnostics, not recipe W1-W5 throughput claims**; they are
single-arm sequential boots on the 105 W-capped host with idle-start clocks
around 300 MHz on several cards, so prefill deltas of ~2% and decode deltas
under ~1% include clock/warm-load drift rather than a both-orders A/B
acceptance. The isolated fixture and compile evidence above remain the direct
evidence for the layout change.

## Round 3 — Packed bitfield lowering and continued generic cleanup

Date: 2026-12-26

### Packed halfword extend-shift lowering

- `loom/src/loom/transforms/vector/combine_patterns.c`: added a generic
  vector source-combine pattern for `vector.shli` by a constant 16 on a
  widened i16-to-i32 `vector.extui` or `vector.extsi`. The pattern rewrites
  the lane-wise widen-and-shift into packed word operations:
  `vector.bitcast` the halfword lanes to i32 words, shift and mask the low and
  high halves, then `vector.interleave<0>` the two wide lane streams. This
  preserves exact bit semantics while eliminating the per-lane halfword
  extension instruction on MI100. The rewrite requires a static rank-1 lane
  count (even, at least two), 16-bit source and 32-bit result integer element
  widths, and no shift overflow flags; other shift amounts, dynamic shifts,
  and non-halfword source widths remain unchanged.
- Registered the pattern in the vector source-combine provider so the normal
  `combine` cleanups (including post-unroll cleanup) apply it before target
  legalization.
- Tests: new
  `loom/src/loom/transforms/vector/test/shli_extend_pack.loom-test` covers
  `extui` and `extsi` halfword shifts plus negative cases for other shift
  amounts, dynamic shifts, and i8-to-i32 widening.

Targeted verification:
- `//loom/src/loom/transforms/vector/test:all` PASS (51 tests, including the
  new 5-case `shli_extend_pack` fixture)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (468 passed,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- Differential hardware check (`/tmp/bf16_pack_check.loom`, old scalar
  extend-shift-bitcast reference vs rewritten kernel over representative i16
  values including `-32768` and `32767`): `check.compare` bitwise output PASS.
- Served package compile smoke: `ep4multi10` boots `kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated fixture evidence (gfx908, `loom-benchmark` dispatch_complete,
batch 8, 4 measured iterations after warmup; pre-change binary from the Round 2
tree vs new binary):
- `bench_spqkbench.pf32_new` (`/tmp/route_u4/spqk_test.loom`): compile report
  `new5.sparse_qk` instruction count 406 -> 358 (-11.8%), vector ALU 229 ->
  181 (-21.0%), VGPR 64 unchanged, occupancy 40%, spills 0; p50 1028.1 ->
  991.8/992.8 us (mean 1026.1 -> 992.6/993.5 us, ~-3.3%).
- `bench_spqkbench.dec_new`: decode p50 53.75 -> 53.09/53.41 us (within
  variance; static savings still apply).
- `mistral5.attend_selected` (`/tmp/att_linked.loom`): instruction count
  730 -> 687, vector ALU 354 -> 310, VGPR 28 unchanged; p50 226.3/226.6 ->
  225.6/227.5 us (unchanged within run variance on this barrier/memory-shaped
  fixture).

These are isolated fixture measurements on the 105 W-capped MI100 host; the
structural evidence is the exact bitwise rewrite plus the reduced VALU issue
count, which matches the MI100 issue/occupancy sensitivity documented in the
referenced int8-vllm and int8-aiter tuning notes.

## Round 4 — Scalar transposed-layout linearization and coalescing across pure selects

Date: 2026-12-26

### Scalar transposed-layout linearization with pure-select coalescing

- `loom/src/loom/transforms/view/linearize_view_accesses.c`: scalar
  `view.load`/`view.store` accesses on explicit address-layout views now
  linearize into a rank-1 physical-offset view even when the trailing axis is
  not unit-stride (for example the padded `[1, 68]` RHS layout selected by
  `workgroup-rhs-layout`). The pass multiplies each proven-in-bounds coordinate
  by its static layout stride and builds a rank-1 companion view with extent
  equal to the maximum reachable element span; the original ranked view remains
  for vector and fragment accesses, whose direct strided lowering needs the
  ranked shape. Encoded physical-storage views and all vector accesses retain
  the previous trailing-contiguous requirement.
- `loom/src/loom/transforms/view/memory_coalescing.c`: source-memory
  coalescing now treats result-producing `scf.if` regions containing only
  transparent pure value operations as transparent themselves. This lets
  adjacent scalar accesses separated by guarded value selection coalesce into
  one vector access, while nested loops, effectful regions, memory accesses, or
  untracked region effects still stop the run. Once unroll expands a scalar
  tile-staging loop, adjacent linearized physical offsets separated by pure
  selects/extracts coalesce into wide vector stores.
- This follows the MI100 guidance recorded in
  `../int8-vllm/docs/mi100_decode_opt/` and
  `../int8-aiter/csrc/kernels/`: collapse issue-heavy scalar stores into wide
  vector stores and respect the 128-byte LDS bank geometry when choosing the
  workgroup layout.
- Tests: `load_coalescing.loom-test` adds pure `scf.if` (including computed
  region values) coalescing and an effectful-region rejection;
  `linearize_view_accesses.loom-test` verifies scalar transposed load/store
  physical linearization (`column * 68 + row`) while sibling vector accesses
  stay ranked.

Targeted verification:
- `//loom/src/loom/transforms/view/test:all` PASS (10 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (467 passed,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- Differential hardware check (`/tmp/strided_store_check.loom`, scalar
  strided-view stores vs dense physical-offset reference over varied i16
  lanes, `check.compare` bitwise): PASS; compiled output contains 16-byte
  vector stores at both padded column offsets.
- Served package compile smoke: `ep4multi10` boots `kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated fixture evidence (gfx908, `loom-benchmark` dispatch_complete,
`/tmp/route_u4/macro64_bench_baseline.loom`, `benchmark=@timing_q8_m512_k4096_n1024`,
batch 8, 4 measured iterations after warmup; pre-change Round 3 binary vs new
binary):
- `llm.portable.mma.macro64` instruction count 729 -> 697 (-4.4%), vector ALU
  324 -> 314, local-memory instruction count 62 -> 34 (-28), `ds_write_b16`
  32 -> 0, `ds_write_b128` 1 -> 5, VGPR 47 -> 48 with 50% occupancy and zero
  spills unchanged.
- p50 timing 369.3 -> 347.2 us (-6.0%), mean 367.7 -> 344.8 us (-6.2%).
- Spot checks on `bench_spqkbench.pf32_new` (358 instr / 181 VALU / 64 VGPR),
  `attend_selected` (687 / 310 / 28), `grouped_mxfp4_mma_wave64` (2982 / 2313 /
  101), and `probability_topk_wide_triple` (1203 / 515 / 76) were unchanged.

These are isolated fixture measurements on the 105 W-capped MI100 host; the
structural evidence is the replacement of 32 scalar halfword LDS writes with
wide LDS writes and the verified bitwise equivalence.

Greedy C1 served diagnostic after commit `b6679e85ad` (2026-12-26
01:49-01:52 UTC, `/tmp/opt_probe_r4probe`, four-rank `ep4multi10`, 256
output tokens, temperature 0/top_p 1/top_k 1, known-answer response correct
and all three cold/warmed prompt content hashes identical to the prior probe):
- W5-shaped ~3.2k cold prompts median prompt `6210.47 -> 6018.54 ms`
  (`-3.09%`), median decode `49.56 -> 49.09 ms/step` (`-0.94%`).
- 17.5k warm-prefix fill median prompt `38460.63 -> 37280.46 ms` (`-3.07%`),
  warmed-turn prompt median `436.36 -> 417.13 ms` (`-4.40%`), warmed decode
  median `53.16 -> 52.81 ms/step` (`-0.66%`).

This is a single-arm greedy diagnostic spanning the Round 3 and Round 4
changes on the 105 W-capped host with 300 MHz idle-start clocks, not a W1-W5
recipe claim or a both-orders A/B acceptance; the isolated fixture evidence
above remains the direct attribution for Round 4.

## Round 5 — Omit redundant workgroup-reduction completion barriers

Date: 2026-12-26

### Completion-barrier lifetime analysis for multi-wave reductions

- `loom/src/loom/target/arch/amdgpu/lower/collective_plan.h`: added a
  `needs_completion_barrier` flag to the workgroup-reduce plan. Multi-wave
  reductions reserve private LDS scratch per static source operation; the
  post-publication completion barrier exists only to ensure all waves finish
  reading that scratch before a later dynamic execution of the same reduction
  overwrites it. It is not needed for the reduction result itself once
  publication is complete.
- `loom/src/loom/target/arch/amdgpu/lower/collective_reduce.c`: added a
  once-per-function analysis cached in target state (built from the source
  function's CFG graph). For each workgroup reduction, the completion barrier
  is omitted when the reduction is outside CFG cycles (it executes once) or
  when every CFG cycle back to the reduction crosses a workgroup-wide
  synchronization anchor: an explicit workgroup-scope `kernel.barrier` or
  another multi-wave `kernel.workgroup.reduce`/`scan` (whose lowering emits an
  internal workgroup barrier before reading its partials). Subgroup-scope
  barriers do not count; malformed or unavailable CFG facts keep the barrier
  conservatively. `complete_workgroup_reduce` now emits the final barrier only
  when the plan requests it; all required write-to-read publication barriers
  remain unconditional.
- Tests: new
  `loom/src/loom/target/arch/amdgpu/test/source_low/workgroup_reduce_completion_barrier.loom-test`
  covers four cases: single-execution reduction removes the completion
  barrier, a loop with only the same reduction retains it, a loop with a later
  workgroup reduction removes it, and a loop with an explicit workgroup barrier
  removes it. Updated six source-low goldens whose final barriers are now
  omitted (`subgroup_collective`, `subgroup_collective_cdna3`,
  `subgroup_collective_gfx12`, `workgroup_collective_fusion_gfx908`,
  `workgroup_reduce_publication_control_flow`,
  `workgroup_reduce_publication_structured`).

Targeted verification:
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (468 passed,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/transforms/view/test:all` PASS (10 tests)
- Differential hardware check (`/tmp/workgroup_reduce_barrier_check.loom`,
  512-thread 8-wave gfx908 loop over 256 rounds with dependent `addi` and
  `maxsi` workgroup reductions vs scalar oracle `548864`): `check.compare`
  bitwise PASS; compiled assembly contains two barriers total (one internal
  publication barrier per reduction, both completion barriers removed).
- Real routing checker (`/tmp/route_u4/route_triple_bench.loom`,
  `benchmark=@fc_main.both_checker`, `--scenario-correctness=true`): PASS,
  confirming pair/triple kernel outputs still match.
- Served package compile smoke: `ep4multi10` boots `kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated fixture evidence (gfx908, `loom-benchmark` dispatch_complete,
`/tmp/route_u4/route_triple_bench.loom`,
`benchmark=@timing_triple_main`, batch 8, 4 measured iterations after warmup;
pre-change Round 4 binary vs new binary):
- `llm.routing.probability_topk_wide_triple` instruction count 1203 -> 1194,
  static `s_barrier` count 20 -> 11 (nine completion barriers removed), vector
  ALU 515 and VGPR 76 unchanged, occupancy 20%.
- p50 timing 2307.0 -> 2303.5 us (within single-arm run variance; the
  structural win is removing half the static barriers around the dependent
  top-k reduction loop).

## Round 6 — Relax acquire-poll spin loops to a single post-loop acquire fence

Date: 2026-12-26

### Spin-wait acquire-load relaxation

- `loom/src/loom/transforms/view/relax_spin_acquire.{h,c}` + pass
  `relax-spin-acquire`: on AMDGPU target functions, recognizes canonical
  `scf.while` polling loops whose after-region contains exactly one
  device/system-scope `view.atomic.load` with `ordering = acquire` and only
  pure value ops otherwise, with the loaded result carried back as the sole
  loop argument and consumed by the condition region through pure operations.
  The pass changes the in-loop load to `ordering = relaxed` and inserts one
  `buffer.fence` with the same scope and `ordering = acquire` immediately
  after the loop. The final relaxed observation of the publication word
  synchronizes through that fence before any post-loop memory access; no
  memory access inside the loop can observe the acquired writes, so
  per-iteration acquire cache maintenance is redundant. Sequential-consistency
  loads, narrow scopes, multi-argument recurrences, and loops with any
  additional memory operation or effect remain unchanged; malformed or
  non-AMDGPU functions are left untouched.
- This follows the MI100 spin-wait guidance in `../int8-aiter/csrc/kernels/`
  (`topk_per_row_kernels.cu` uses explicit backoff in its poll loop) and
  `../int8-vllm/docs/mi100_decode_opt/`: polling loops that hammer coherent
  memory/cache maintenance while waiting for peer ranks hurt the whole
  device. Removing per-iteration acquire cache invalidation is a safe
  memory-model-preserving first step; an instruction-level pause/backoff
  remains a separate follow-up.
- `loom/src/loom/target/pipeline.c`: runs `relax-spin-acquire` during
  source-safe normalization before view linearization while `scf.while`
  control flow is still structured.
- `loom/src/loom/pass/builtin_registry.c` and
  `loom/src/loom/pass/BUILD.bazel`: register the pass in sorted descriptor
  order and link its library.
- Tests: new
  `loom/src/loom/transforms/view/test/relax_spin_acquire.loom-test` covers
  the canonical system-scope acquire poll (becomes relaxed inside the loop
  with one post-loop acquire fence) and negative cases for `seq_cst`,
  workgroup-scope acquire, and a body with an additional memory load.

Targeted verification:
- `//loom/src/loom/transforms/view/test:all` PASS (11 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (all
  non-skipped cases)
- `//loom/src/loom/target:pipeline_test` PASS
- Served package compile smoke: `ep4multi10` boots `kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence (gfx908, `/tmp/route_u4/allreduce_large_e4.loom`,
root `@llm.collective.allreduce_large`):
- Before: 664 instructions; the system-scope acquire polling loop executes
  `global_load_dword ... glc; s_waitcnt vmcnt(0); buffer_wbinvl1_vol; s_branch`
  on every iteration.
- After: 666 instructions (one added post-loop fence); the polling loop has no
  `buffer_wbinvl1_vol` and exits through a single `buffer.fence` acquire, while
  the initial non-loop acquire load and the release ordering site retain their
  cache maintenance.

Served greedy diagnostic (`r6probe`, source revision `cffe59874b`, 02:15–02:18
UTC, compared against `r4probe` revision `b6679e85ad`):
- W5 cold prompt median 6018.54 -> 6033.36 ms (+0.25%), decode median 49.091
  -> 49.120 ms/step (+0.06%); 17.5k warm-prefix median 37280.46 -> 37302.96 ms
  (+0.06%); warmed prompt median 417.13 -> 416.29 ms, warmed decode median
  52.810 -> 52.792 ms/step. All content hashes identical. Neutral within
  single-arm sequential run variance on the 105 W-capped host; not recipe
  W1–W5 throughput.

## Round 7 — Unordered convergent scheduling for pure lane-crossing VALU

Date: 2026-12-26

### Pure DPP/PERMLANE values no longer fence the implicit EXEC snapshot

- `loom/py/loom/target/arch/amdgpu/descriptors/common.py`: introduced
  `_LANE_CROSSING_EFFECT = Effect(EffectKind.CONVERGENT)` for pure value
  computations whose operands/results cross lanes through DPP or PERMLANE.
  The existing ordered `_CONVERGENT_EFFECT` remains for operations that write
  SGPR state or EXEC (`v_readfirstlane_b32`, `v_readlane_b32`, `v_mbcnt_*`,
  `s_*_exec*`), barriers, and memory-producing convergent operations.
- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py` and `rdna35.py`: moved
  the pure DPP/PERMLANE overlays (`v_add/mul/min/max_f32` DPP variants,
  `v_mov_b32_dpp*`, `v_cndmask_b32_dpp*`, `v_cvt_pk_*_dpp16*`,
  `v_permlanex16_b32*`, `v_permlane64_b32`, `v_permlane{16,32}_swap_b32`, and
  RDNA3.5 DPP uniform-RHS overlays) to `_LANE_CROSSING_EFFECT`. These
  descriptors still carry the CONVERGENT trait, so DCE/CSE/speculation rules
  retain active-lane participation; they simply no longer request a total
  issue-order fence around the implicit EXEC state read that every VALU
  descriptor carries.
- `loom/src/loom/codegen/low/schedule/effect_dependencies.c`:
  `loom_low_schedule_effect_is_ordered` now honors
  `LOOM_LOW_EFFECT_FLAG_ORDERED` for `LOOM_LOW_EFFECT_KIND_CONVERGENT`.
  Non-ordered convergent effects still remain ordered against real EXEC state
  writes through the ordinary state value-read dependencies, but independent
  lane-crossing VALU ops no longer open an ordering frontier through
  `node_has_ordered_effect` in `graph.c`. This lets the scheduler interleave
  independent vector work between dependent DPP stages and fill the fixed
  lane-permute issue latency instead of emitting `s_nop` or serializing whole
  reductions. This matches the MI100 reference kernels in `../int8-aiter`
  (`gemm_packed_g128_gfx908.hip`, `mxfp4_moe/moe_aux/moe_sort_quant.cuh`),
  which interleave independent vector work around lane-shuffle/DPP stages
  rather than treating every lane-crossing instruction as a global fence.
- Tests: updated `alu_test.py` (pure lane-crossing effects have no ORDERED
  flag while `v_readfirstlane`/`v_readlane` keep it), `rdna35_test.py`
  (uniform-RHS DPP effects are unordered convergent), and tested the implicit
  EXEC state-read ordering behavior with a new
  `test.lane_crossing.explicit.state.read.i32` descriptor plus the
  `lane_crossing_state_readers` case in
  `loom/src/loom/codegen/low/schedule/test/state_updates.loom-test`. Updated
  two source-low goldens whose DPP scheduling now overlaps independent work
  (`low_vcc_dpp`, `low_rdna35_dpp_integer_compare`).

Targeted verification:
- `//loom/src/loom/codegen/low/schedule/test:all` PASS (19 tests)
- `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (469 passed,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/transforms/view/test:all` PASS (11 tests)
- Differential hardware checks: `/tmp/bf16_pack_check.loom`,
  `/tmp/strided_store_check.loom`, and
  `/tmp/route_u4/route_triple_bench.loom @fc_main.both_checker
  --scenario-correctness=true` all PASS bitwise.
- Served package compile smoke: `ep4multi10` boots `models=4 kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence (gfx908, `/tmp/recurrent_test.loom`,
`llm.mistral5.gdp.recurrent_register`, batch 8, warmup 1, measured 8
iterations with `dispatch_complete`):
- Instruction count 471 -> 465, `s_nop` 21 -> 15, VGPR 24 -> 23, local
  memory 12 unchanged, occupancy 100%, DPP 24 and `ds_bpermute_b32` 12
  unchanged. The removed nops come from interleaving independent vector work
  between the two independent four-stage DPP reductions in the recurrent update.
- Single-arm fixture p50 250080 -> 244479 ns (mean 249497 -> 244378 ns);
  treated as a small structural diagnostic because baseline had 4 measured
  iterations and the post-change run had 8.

Served greedy diagnostic (`r7probe`, source revision `8a328ab31a`, 02:31–02:35
UTC, compared against `r6probe` revision `cffe59874b`):
- W5 cold prompt median 6033.36 -> 6023.88 ms (-0.16%), decode median 49.120
  -> 49.168 ms/step (+0.10%); 17.5k warm-prefix median 37302.96 -> 37312.33 ms
  (+0.03%); warmed prompt median 416.29 -> 422.77 ms, warmed decode median
  52.792 -> 52.860 ms/step (+0.13%). All content hashes identical. Neutral
  within single-arm sequential run variance on the 105 W-capped host; the
  recurrent-register fixture evidence above is the direct attribution.

## Round 8 — Model lane-crossing VGPR read latency in the low scheduler

Date: 2026-12-26

### DPP/PERMLANE consumers reserve two intervening issue slots

- `loom/py/loom/target/arch/amdgpu/descriptors/timing.py`: added
  `_with_valu_vgpr_timing` / `_with_valu_vgpr_timing_operand`. Every VALU
  instruction result (operand class OP only, so const/materialization rows are
  not affected) with a VGPR alternative receives the
  `amdgpu.valu.vgpr.write` write event. Every input operand with a VGPR
  alternative on a DPP or PERMLANE descriptor (detected by DPP encoding format,
  `.dpp` key, or `lane.permlane*` semantic tag) receives the
  `amdgpu.lanecross.vgpr.read` read event, and the model declares a
  3-issue-cycle event separation between them. The 3-cycle scheduler distance
  corresponds to the two intervening 1-slot instructions required by
  `short_wait`'s `lane_permute_vgpr_read`/`permlane_read` window (the wait
  pass records the window from the writer's end position and needs observed
  distance 2 before the consumer).
- `loom/py/loom/target/arch/amdgpu/descriptors/finalization.py`: applies the
  new operand timing in the fused finalization projection and publishes the
  write/read events plus the estimated 3-cycle separation on every AMDGPU core
  descriptor set. Existing SGPR-read and state read-before-clobber timing are
  unchanged.
- This closes the mismatch between the low scheduler and the post-allocation
  wait-state pass: previously the scheduler saw CDNA VALU latency as 1 cycle
  and scheduled DPP consumers one slot after their producers even when the
  wait-state pass then inserted `s_nop`. The scheduler now prices the extra
  read latency and fills the slots with independent work. This follows the
  ordinary-VALU interleaving shape used in MI100 reference lanes in
  `../int8-aiter` while preserving the descriptor CONVERGENT contract from
  Round 7.
- Tests: updated `finalization_test.py` to include the new projection stage;
  added `timing_test.py::test_lane_crossing_vgpr_reads_model_two_intervening_slots`
  covering normal VALU write events, DPP input read events, DPP result write
  events, and implicit EXEC operands remaining untouched.

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS
  (708 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (469 passed,
  3 skipped)
- `//loom/src/loom/codegen/low/schedule/test:all` PASS (19 tests)
- `//loom/src/loom/transforms/view/test:all` PASS (11 tests)
- `//loom/src/loom/target:pipeline_test` PASS
- Differential hardware checks: `/tmp/workgroup_reduce_barrier_check.loom`,
  `/tmp/strided_store_check.loom`, `/tmp/bf16_pack_check.loom`, and
  `/tmp/route_u4/route_triple_bench.loom @fc_main.both_checker
  --scenario-correctness=true` all PASS bitwise.
- Served package compile smoke: `ep4multi10` boots `models=4 kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence:
- `/tmp/recurrent_test.loom` (`llm.mistral5.gdp.recurrent_register`, gfx908,
  batch 8, warmup 1, 8 measured iterations): instruction count 465 -> 456,
  `s_nop` 15 -> 6, VGPR 23 unchanged, local memory 12 unchanged, occupancy
  100%. All DPP reductions now interleave independent arithmetic through the
  required window instead of relying on `s_nop 1` padding. Fixture p50 244479
  -> 244029 ns (mean 244378 -> 243848 ns), essentially flat within noise while
  removing nine static wait instructions per loop body.
- `/tmp/route_u4/route_triple_bench.loom @timing_triple_main` (gfx908, batch 8,
  warmup 1, 4 measured iterations): instruction count 1194 -> 1189 versus the
  Round 5 record, VALU 515 / VGPR 76 / occupancy 20% / barriers 11 unchanged;
  p50 2303.5 -> 2298.96 us (within single-arm run variance).

Served greedy diagnostic (`r8probe`, source revision `6a3f4fcb0f`, 02:44–02:48
UTC, compared against `r7probe` revision `8a328ab31a`):
- W5 cold prompt median 6023.88 -> 6042.51 ms (+0.31%), decode median 49.168
  -> 49.160 ms/step (-0.02%); 17.5k warm-prefix median 37312.33 -> 37479.39 ms
  (+0.45%); warmed prompt median 422.77 -> 424.35 ms, warmed decode median
  52.860 -> 52.807 ms/step (-0.10%). All content hashes identical. Neutral
  within single-arm sequential run variance on the 105 W-capped host; the
  isolated wait-instruction reduction above is the direct structural evidence.

## Round 9 — Model CDNA VALU-to-SGPR/VCC read separation

Date: 2026-12-26

### Close the CDNA VALU SGPR timing gap

- `loom/py/loom/target/arch/amdgpu/descriptors/api.py`: set
  `valu_sgpr_separation_cycles=3` on the CDNA1, CDNA2, CDNA3, CDNA4, and
  gfx9_4_generic descriptor-set builders. Previously only the RDNA3+ builders
  enabled the existing `_with_valu_sgpr_timing` projection (with separation
  5); CDNA left it at 0 even though CDNA carries fixed VALU_SGPR_READ and
  VMEM_SGPR_READ wait-state windows. The CDNA fixed-data-wait rule records a
  2-plane `VALU_SGPR_READ` window from a VALU SGPR/VCC result, which requires
  two intervening issue slots before a VALU consumer; a 3-cycle scheduler
  event separation models that boundary and lets the low scheduler fill the
  slots with independent work instead of leaving `s_nop 1` to the post-pass.
- `loom/py/loom/target/arch/amdgpu/descriptors/finalization.py` already applies
  `_with_valu_sgpr_timing` through the builder's value; this change reuses the
  same `amdgpu.valu.sgpr.write`/`amdgpu.sgpr.read` events and preserves the
  existing state read-before-clobber and lane-crossing timing models from
  Rounds 7–8. No target-specific pass or NemoChonk kernel is added.
- Tests: added
  `timing_test.py::test_cdna_builders_model_valu_sgpr_read_separation`; updated
  two source-low goldens whose CDNA carry/mask scheduling now interleaves
  independent work (`low_mask_allocation` cdna3 carry chain,
  `low_mask_modes` cdna3/cdna4 mask retention).

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS
  (709 tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (469 passed,
  3 skipped)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/codegen/low/schedule/test:all` PASS (19 tests)
- `//loom/src/loom/transforms/view/test:all` PASS (11 tests)
- Differential hardware checks: `/tmp/workgroup_reduce_barrier_check.loom`,
  `/tmp/strided_store_check.loom`, `/tmp/bf16_pack_check.loom`,
  `/tmp/att_linked.loom`, and
  `/tmp/route_u4/route_triple_bench.loom @fc_main.both_checker
  --scenario-correctness=true` all PASS bitwise.
- Served package compile smoke: `ep4multi10` boots `models=4 kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence (`/tmp/gdp_conv.loom`,
`llm.mistral5.gdp.convolution_tiled`, gfx908, batch 8, warmup 1, 8 measured
iterations with `dispatch_complete`; same binary parameters before/after):
- Before: 456 instructions, `s_nop` 29, VGPR 22, occupancy 100%, p50 382855 ns,
  mean 380610 ns (min 370361, max 386369).
- After: 436 instructions, `s_nop` 8, VGPR 21, occupancy 100%, p50 372151 ns
  (-2.8%), mean 371883 ns (-2.3%, min 364420, max 374626).
- The carry-chain and mask/transcendental blocks now fill the two-slot SGPR
  read windows with independent work; the remaining eight nops are serial
  dependent `v_exp_f32`/`v_rcp_f32` chains with no independent ready work.

Served greedy diagnostic (`r9probe`, source revision `f67e97224e`, 02:59–03:03
UTC, compared against `r8probe` revision `6a3f4fcb0f`):
- W5 cold prompt median 6042.51 -> 6118.07 ms (+1.25%), decode median 49.160 ->
  49.702 ms/step (+1.10%); 17.5k warm-prefix median 37479.39 -> 37920.31 ms
  (+1.18%); warmed prompt median 424.35 -> 428.58 ms (+1.00%), warmed decode
  median 52.807 -> 53.177 ms/step (+0.70%). All content hashes identical.
- All workloads moved together by ~1%, consistent with a single sequential
  warm-probe run on the 105 W-capped host drifting with clock/thermal state.
  The code-generation evidence above is the direct structural effect of the
  descriptor timing change (21 fewer `s_nop`s in convolution_tiled, 1 fewer in
  attend_selected); the served run is recorded as a diagnostic, not as a
  regression or speedup claim.

## Round 10 — Fuse CDNA subword extraction into SDWA float conversions

Date: 2026-12-26

### Direct SDWA conversions for packed integer and f16 lanes

- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py`: added CDNA
  `amdgpu.v_cvt_f32_i32.sdwa`, `amdgpu.v_cvt_f32_u32.sdwa`, and
  `amdgpu.v_cvt_f32_f16.sdwa` overlays using the existing ISA
  `VOP1_VOP_SDWA` encodings (`dst_sel`, `dst_unused`, `src0_sel`,
  `src0_sext`). `src0_sel` selects an aligned byte or halfword and
  `src0_sext` selects sign or zero extension before the hardware conversion.
  The f16-source descriptor declares a full-width VGPR read with an explicit
  SDWA word-source size exception so liveness tracks both halves while the
  byte/word selector chooses the input half. `sets.py` includes these overlays
  on the CDNA1/2/3/4 and gfx9_4_generic descriptor sets only; RDNA3+ ISA
  families do not expose VOP1 SDWA conversion encodings.
- `loom/src/loom/target/arch/amdgpu/lower/value/vector_conversion.c`:
  packed i8/i16 signed `vector.sitofp` and unsigned `vector.uitofp` lanes now
  emit one `v_cvt_f32_i32_sdwa`/`v_cvt_f32_u32_sdwa` per lane instead of
  `v_mov_b32_sdwa` byte/word extraction followed by `v_cvt_f32_i32`/`_u32`.
  The fusion applies only to full-32bit f32 results with 8/16-bit packed
  sources and falls back unchanged when an SDWA descriptor is unavailable;
  full-width i32 sources keep the plain conversion path. Partial vector tails
  use the same lane-offset selectors.
- `loom/src/loom/target/arch/amdgpu/lower/encoding/vector_conversion.c` and
  `encoding/float16.c`: f16-to-f32 widening selects `v_cvt_f32_f16_sdwa` for
  odd packed halfword lanes when the compact `input_high` half-register form
  is unavailable. That replaces a `v_lshrrev_b32 16` plus
  `v_cvt_f32_f16` with one SDWA conversion; even low-half lanes are unchanged.
- This follows the generic MI100 lowering pattern in `../int8-aiter` and
  `../int8-vllm`: use CDNA byte/word subword source selection and packed
  conversion packets directly instead of materializing an intermediate
  extracted integer/f16 value. No model kernel or quantization format changes.
- Tests: added top-level descriptor assertions in `descriptors_test.py` for
  the three SDWA overlays, immediate fields, full-width f16 source metadata,
  and absence on RDNA3+ target sets; fixed the stale integration-test
  `permlane_swap` effect expectation to match Round 7's unordered convergent
  lane-crossing contract. Added source-low fixtures
  `packed_integer_conversion_sdwa.loom-test` (signed i8/i16, unsigned i16,
  full i32 fallback) and `vector_extf_sdwa.loom-test` (partial and full f16x2
  lanes). Updated six affected goldens (`exact_16bit_float_pack`,
  `fp8_encode_gfx942`, `fp8_encode_gfx950`, `packed_lookup_widths_cdna`,
  `uniform_integer_conversion_gfx950`, `vector_packetization`).

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu:descriptors_test` PASS (709 descriptor
  tests and 356 integration tests)
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (470 passed,
  3 skipped; 473 total including the two new fixtures)
- `//loom/src/loom/target:pipeline_test` PASS
- `//loom/src/loom/codegen/low/schedule/test:all` PASS (19 tests)
- `//loom/src/loom/transforms/view/test:all` PASS (11 tests)
- Differential hardware check (`/tmp/sdwa_check.loom`, `@bench_sdwa`,
  `--scenario-correctness=true`): PASS bitwise for signed i8
  `[-128,-1,127,-42]`, signed i16 `[-32768,-1,32767]`, unsigned i16
  `0xffff/0x8000/0x3039`, and f16 `[1.5,-65504,0.0009765625]` over both low
  and high packed lanes.
- Also reran `/tmp/route_u4/route_triple_bench.loom @fc_main.both_checker` and
  `/tmp/bf16_pack_check.loom @bench_sweep` with `--scenario-correctness=true`:
  PASS bitwise.
- Served package compile smoke: `ep4multi10` boots `models=4 kernels=712
  compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence (`/tmp/group_linked3.loom`,
`@llm.portable.experts.grouped_mxfp4_mma_wave64`, gfx908, compile report
details):
- Before: 2982 instructions, 3007 schedule nodes, 2313 vector ALU, 512
  conversions, 139 register moves, 101 VGPR / 42 SGPR, occupancy 20%, peak
  live 101; `v_mov_b32_sdwa` 224, `v_cvt_f32_i32` 224, `v_cvt_f32_f16` 224,
  `v_lshrrev_b32` 204. `source_low` attribution: 7 `vector.sitofp` rows
  emitted 679 ops; 6 `vector.extf` rows emitted 486 ops.
- After: 2662 instructions (-320, -10.7%), 2687 schedule nodes, 1993 vector
  ALU (-320, -13.8%), 512 conversions, 139 register moves, VGPR 101 / SGPR 42
  / occupancy 20% / peak 101 unchanged; `v_mov_b32_sdwa` 0,
  `v_cvt_f32_i32` 0, `v_cvt_f32_i32_sdwa` 224, `v_cvt_f32_f16` 128,
  `v_cvt_f32_f16_sdwa` 96, `v_lshrrev_b32` 108. `source_low` attribution:
  `vector.sitofp` 455 ops, `vector.extf` 390 ops (exact -320 static ops).

Isolated timing (`@timing_grp_active64`, same benchmark command, clean-HEAD
compiler binary vs Round 10 compiler binary interleaved base/new three times):
- base p50 ns `[112280, 117760, 114990]` median 114990; mean ns
  `[114615.5, 121841.9, 115403.4]` median 115403.4.
- new p50 ns `[112000, 111950, 120220]` median 112000 (-2.60%); mean ns
  `[112727.1, 116540.2, 112172.2]` median 112727.1 (-2.32%).
- VGPR/occupancy and LDS are unchanged, so the direct effect is the removed
  320 vector ALU instructions in the hot packed-dequant/replay body; the
  fixture timing has expected single-dispatch variance on the 105 W-capped
  host and is recorded as codegen evidence rather than a served-model claim.

## Round 11 — Transpose small RHS workgroup tiles and coalesce interleaved disjoint views

Date: 2026-12-26

### In-place RHS tile transpose and disjoint-stream store coalescing

- `loom/src/loom/transforms/view/workgroup_rhs_layout.c`: extended the
  bank-aware RHS workgroup layout pass beyond bank-period row strides. When
  an allocation's views are only consumed by one RHS fragment load and
  ordinary view accesses (no LHS fragment load or fragment store), a rank-2
  view with `columns <= rows` and a non-bank-period stride is transposed in
  place to `encoding.layout.strided [1, columns]`. The transposed footprint is
  checked to fit inside the original row-major footprint, so views with zero,
  dynamic, or distinct base offsets and multiple disjoint slices can be
  transposed without growing or rebasing the allocation. Bank-period strides
  retain the existing padded/expanded path. This turns RHS fragment gathers
  (four strided `ds_read_u16` plus mask/shift/pack ops) into one contiguous
  `ds_read_b64`, and makes scalar column stores contiguous along the tile
  rows.
- `loom/src/loom/transforms/view/memory_coalescing.c`: store coalescing now
  skips interleaved ordinary stores to provably disjoint views while collecting
  adjacent stores for one view. Disjointness uses exact symbolic base-offset
  differences when available, plus a bounded structural offset-addition
  difference modulo 2^64 that remains valid for wrapping offset carriers;
  only rank-1 unencoded static views of the same `buffer.view` root are
  considered. The combined store is still emitted at the last member's
  position, preserving order against every non-disjoint operation.
- `loom/src/loom/ops/vector/construction.{h,c}` and
  `loom/src/loom/transforms/vector/combine_patterns.c`: added a pre-legalize
  combine pattern folding `vector.from_elements` of contiguous static lane
  extracts (including fact-proven constant dynamic indices) into
  `vector.slice` of the source. Keeping this out of canonicalization preserves
  the `vector-to-scalar,canonicalize` fallback contract, while post-unroll
  combine removes the extract/repack round trip when coalescing builds a
  wider vector from sliced stores.
- Tests: expanded
  `loom/src/loom/transforms/view/test/workgroup_rhs_layout.loom-test`
  (in-place 16x16 transpose with nonzero view offsets, unchanged 16x32
  growing transpose, and LHS-fragment exclusion), added interleaved
  disjoint/overlapping/dynamic-offset cases to
  `loom/src/loom/transforms/view/test/load_coalescing.loom-test`, added
  `loom/src/loom/transforms/vector/test/from_elements_slice.loom-test`
  (static/constant-dynamic slices, non-contiguous, mixed-source, and truly
  dynamic index cases), and updated the source-combine pattern count in
  `loom/src/loom/transforms/cleanup/patterns_test.cc`.
- Updated goldens: `transpose_gfx950.loom-test` now emits one
  `ds_read_b128` for the transposed BF16 RHS view instead of two
  `ds_read_b64_tr_b16` loads; `native_invocation_facts.loom-test` records the
  existing adjacent-view store coalescing as one `global_store_b64` (its
  previous golden also failed on the pre-change tree); six
  grouped-MXFP4-related goldens were already updated in Round 10.

Targeted verification:
- `//loom/src/loom/transforms/cleanup:patterns_test` PASS
- `//loom/src/loom/target/arch/amdgpu/lower/fragment_memory:transpose_gfx950_loom_test`
  PASS
- `//loom/src/loom/target/arch/amdgpu/test:native_invocation_facts` PASS
- `//loom/src/loom/transforms/view/test:all` PASS
- `//loom/src/loom/transforms/vector/test:all` PASS
- `//loom/src/loom/ops/vector:all` PASS
- `//loom/src/loom/transforms/scf/test:all` PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (470 passed,
  3 skipped)
- `//loom/src/loom/transforms/... //loom/src/loom/ops/... //loom/src/loom/target/arch/amdgpu/...`
  PASS (1139 passed, 4 skipped)
- Differential hardware check (`/tmp/r11_frag_check.loom`): a 64-thread gfx908
  kernel stages a 16x16 tile through two disjoint workgroup views with
  interleaved unrolled scalar stores, reads both with RHS fragment loads, and
  writes all 512 i16 outputs; compared bitwise against an independent scalar
  oracle: PASS. Compiled assembly contains `ds_write_b16 = 0`,
  `ds_write_b128 = 4`, `ds_write_b64 = 0`, `ds_read_u16 = 0`,
  `ds_read_b64 = 2`, `v_swap_b32 = 0` (112 instructions total).
- Served package compile smoke: `ep4multi10` four-rank package boots
  `models=4 kernels=712 compile_errors=0 compile_warnings=0`.

##### Generated server diagnostic (Round 10 + Round 11 cumulative)

Source committed at `8e63bdefa0` before the probe. Source at `9fc0bb7ea7`
(Round 10) had no served probe, so the `r11probe` probe (04:02–04:04 UTC)
is compared with `r9probe` at `f67e97224e` and measures Rounds 10–11
cumulatively; four-rank `ep4multi10`, known-answer request correct and
identical on all ranks (sha `d085963076de7bb2`), all content hashes identical.
This is a greedy C1 diagnostic on the 105 W-capped host, not recipe W1–W5
throughput, and includes clock/thermal drift.
  - W5 cold prompt median `6118.07 -> 5854.27 ms` (`-4.31%`; per-prompt
    `6048.13/6118.07/6190.04 -> 5820.21/5854.27/5912.59 ms`), decode median
    `49.702 -> 47.091 ms/step` (`-5.25%`; `49.216/49.702/50.075 ->
    46.705/47.091/47.508`).
  - 17.5k warm-prefix prompt median `37920.31 -> 36358.55 ms` (`-4.12%`),
    warmed decode median `52.573 -> 50.294 ms/step` (`-4.34%`).
  - Warmed prompt median `428.58 -> 401.59 ms` (`-6.30%`), warmed decode
    median `53.177 -> 50.634 ms/step` (`-4.78%`).

Isolated code-generation evidence (`/tmp/group_linked3.loom`,
`@timing_grp_active64`, gfx908, compile report details):
- Before (Round 10, `/tmp/grp_r10_new2`): 2662 instructions, 1993 vector ALU,
  77 local-memory descriptors, 101 VGPR / 20% occupancy, spills 0; inner MMA
  loop used 16 `ds_read_u16` gathers and 32 scalar `ds_write_b16` stores.
- After (Round 11, `/tmp/grp_r11d_new`): 2580 instructions (`-82`, `-3.1%`),
  1929 vector ALU (`-64`, `-3.2%`), 37 local-memory descriptors (`-40`),
  101 scheduled peak live units -> 98, final allocation 112 VGPR with 14
  alignment overhead units, spills 0, occupancy 20% unchanged; inner MMA loop
  uses 8 `ds_read_b64` and 4 `ds_write_b128` with no `ds_read_u16`/
  `ds_write_b16`.
- Isolated fixture A/B (`@timing_grp_active64`, dispatch_complete, batch 1,
  warmup 1, one measured iteration, clean-HEAD Round 10 binary `/tmp/lb_r10_new`
  vs Round 11 binary `/tmp/lb_r11c_new`, interleaved three times):
  p50 ns old `[117049, 114360, 99429]` median `114360`, new `[109410, 107110,
  107800]` median `107800` (`-5.74%`); mean ns old median `115322.3`, new
  median `109432.0` (`-5.11%`). Single-dispatch fixture variance on the
  105 W-capped host is large (one old outlier at 99.4 us), so the structural
  instruction/local-memory reduction is the direct evidence.


## Round 12 — SDWA f16 output packing and low-nibble table-index mask bypass

Date: 2026-12-26

### Pack paired f32-to-f16 conversions through SDWA destination writes

- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py` and `sets.py`: added
  CDNA `amdgpu.v_cvt_f16_f32.sdwa` and
  `amdgpu.v_cvt_f16_f32.output_high.sdwa` overlays using the existing
  `VOP1_VOP_SDWA` encoding (`SRC0` fixed at 249, clamp/omod/abs/neg fields
  zero). The low form writes a low-16-bit VGPR result with the existing
  f16 result contract; the high form writes the high-16-bit part of a tied
  VGPR result and carries an implicit preserved low-16-bit operand, so the
  pair produces one packed `f16x2` register without a separate pack step.
  The overlays are installed only on the CDNA1/2/3/4 and gfx9_4_generic
  sets; RDNA3+ descriptor sets do not expose VOP1 SDWA conversions.
- `loom/src/loom/target/arch/amdgpu/lower/encoding/float16.{h,c}`: resolved
  the two descriptors into the f16 pack descriptor bundle and emit paired
  f32 sources directly as
  `v_cvt_f16_f32_sdwa ... {dst_sel=4, dst_unused=0, src0_sel=6, src0_sext=0}`
  followed by
  `v_cvt_f16_f32_output_high_sdwa ... {dst_sel=5, dst_unused=2, src0_sel=6,
  src0_sext=0}` (`dst_sel` 4/5 are WORD0/WORD1, `dst_unused` 0/2 are
  PAD/PRESERVE on CDNA1). The pair path is chosen only when both descriptors
  and a high source lane are present; the existing RNE pair, RDNA true16
  output-high, and native `v_cvt_pkrtz_f16_f32` fallbacks remain intact.
  This follows the generic MI100 integer/f16 packing pattern in
  `../int8-aiter` and `../int8-vllm`: write subword results directly into
  their final packed destination instead of materializing an intermediate
  lane and repacking. No model kernel or quantization format changes.
- `loom/src/loom/target/arch/amdgpu/lower/table.c`: packed-byte permute
  table lookup masks each index selector byte to its low nibble
  (`& 0x07070707`) and selects the table half with bit 3
  (`0x01010101 << 3`, merged through `0x03020100`). When the index value is
  preceded by uniform constant `vector.andi` masks whose low nibble is all
  ones (`(mask & 0x0f) == 0x0f`), the lookup now bypasses those masks and
  consumes the upstream value directly; traversing up to four layers also
  removes chained masks. The rule is restricted to the packed-byte permute
  strategy, packed-i8 index kind, and tables with at least three registers,
  where the emitter masks subsume the bypassed low-nibble mask. Masks that
  do not guarantee the low nibble (for example `mask=7`, which must force
  the table-half selection bit to zero) are retained. The dead pre-mask
  then disappears through normal DCE.

### Targeted verification

- `//loom/py/loom/target/arch/amdgpu:descriptor_integration_test` and
  `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS;
  added `test_cdna_sdwa_f16_output_descriptors_pack_low_and_preserve_high`
  covering CDNA1/2/3/4 and gfx9_4_generic descriptor metadata, the tied
  high-word result and preserved low-word operand, and absence on RDNA3+
  sets.
- Added `loom/src/loom/target/arch/amdgpu/test/source_low/table_lookup_low_nibble_mask.loom-test`
  covering the `mask=15` bypass (including the shifted high-nibble lookup)
  and a `mask=7` negative case that retains the pre-mask. Updated five
  source-low goldens (`packed_lookup_widths`, `packed_lookup_widths_cdna`,
  `table`, `table_targets`, `vector_fp4_decode`).
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (471 passed,
  3 skipped). Broad
  `//loom/src/loom/transforms/... //loom/src/loom/ops/... //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...`
  PASS (1149 passed, 4 skipped).
- Hardware bitwise differential (`/tmp/r12_f16_check.loom`, gfx908):
  16 varied f32 values including negative zero, overflow/inf, subnormals,
  and large magnitudes converted to `f16x2`; compiled assembly shows 8 low
  and 8 high SDWA conversions with no `v_pack_b32_f16`, and all 16 outputs
  match the static oracle bitwise.
- Hardware bitwise differential (`/tmp/r12_table_check.loom`, gfx908):
  a 16-byte table and 16-byte payload with high bits set exercise both
  low-nibble and shifted high-nibble masked table lookups; all 32 output
  bytes match the independent static oracle bitwise. Source-low emission
  confirms the lower-input mask is bypassed and the only remaining
  `v_and_b32_lit ..., 252645135` masks come from logical-right-shift lane
  lowering of the upper lookup.
- Served package compile smoke: `ep4multi10` four-rank package boots
  `models=4 kernels=712 compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence (`/tmp/group_linked3.loom`,
`@timing_grp_active64`, gfx908, compile report details):
- Round 11 baseline (`/tmp/grp_r11c_new`): 2580 instructions, 1929 vector
  ALU, 37 local-memory descriptors, 112 VGPR (14 alignment overhead units)
  / 20% occupancy, spills 0; `v_and_b32` 206, `v_cvt_f16_f32` 64,
  `v_pack_b32_f16` 16.
- Table-mask bypass alone (`/tmp/grp_r12_new`): 2531 instructions (-49),
  1872 vector ALU (-57), 112 VGPR, `v_and_b32` 150 (-56), conversions
  unchanged.
- With both changes (`/tmp/grp_r12_final`): 2507 instructions (-73 vs
  Round 11, -24 vs table-only), 1856 vector ALU (-73 / -16), 97 VGPR
  (112 -> 97, overhead units 14 -> 0, scheduled peak live 97), 20%
  occupancy unchanged, spills 0; `v_and_b32` 150, plain `v_cvt_f16_f32` 32
  (down from 64; the remaining 32 are single-lane conversions),
  `v_pack_b32_f16` 0, `v_cvt_f16_f32_sdwa` 16,
  `v_cvt_f16_f32_output_high_sdwa` 16. The 16 paired conversions replace
  32 plain conversions plus 16 packs with 32 SDWA writes, and the tied
  output form removes the pack temporaries.

Isolated fixture A/B (`@timing_grp_active64`, dispatch_complete, batch 1,
warmup 1, one measured iteration, clean-HEAD Round 11 binary
`/tmp/lb_r11c_new` vs Round 12 binary `/tmp/lb_r12_new`, interleaved three
times):
- old p50 ns `[106710, 105760, 112010]` median 106710; new p50 ns
  `[104790, 105830, 104019]` median 104790 (-1.80%).
- old mean ns `[107305.5, 106632.7, 113329.5]` median 107305.5; new mean ns
  `[105376.2, 107781.8, 108885.1]` median 107781.8 (+0.44%).
- Single-dispatch fixture variance on the 105 W-capped host is larger than
  the small instruction reduction, so the structural instruction/VGPR
  reduction is the direct evidence; the timing sample is recorded as noisy
  and not a speedup claim.

##### Generated server diagnostic (Round 12 vs Round 11)

Source committed at `142763d329` before the probe. Four-rank `ep4multi10`
booted at 04:28:10-04:28:18 UTC; probe ran 04:29:43-04:31:55 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and
all eight content hashes are identical to `r11probe` (04:02-04:04 UTC). This
is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe W1-W5
throughput, and includes clock/thermal drift (Sclk samples ranged across
300-1289 MHz during the runs).
- W5 cold prompt median `5854.27 -> 5809.07 ms` (`-0.77%`; per-prompt
  `5820.21/5854.27/5912.59 -> 5776.91/5809.07/5866.89 ms`), decode median
  `47.091 -> 46.831 ms/step` (`-0.55%`; `46.705/47.091/47.508 ->
  46.466/46.831/47.222`).
- 17.5k warm-prefix prompt median `36358.55 -> 36075.06 ms` (`-0.78%`),
  warmed decode median `50.294 -> 49.932 ms/step` (`-0.72%`).
- Warmed prompt median `401.59 -> 400.14 ms` (`-0.36%`), warmed decode
  median `50.634 -> 50.351 ms/step` (`-0.56%`).


## Round 13 — Fold scalar bitcast and conversion lane chains into vector slices

Date: 2026-12-26

### Packed-lane reconstruction folding in `vector.from_elements` combines

- `loom/src/loom/ops/vector/construction.c`: generalized the pre-legalize
  fold for `vector.from_elements` of contiguous lane extracts. The matcher
  now recognizes uniform scalar unary lane chains over the extracted lanes,
  including `scalar.bitcast` as well as the existing conversion, rounding,
  and index-cast kinds, and resolves constant-dynamic extract indices from
  facts. A contiguous run folds to `vector.slice` of the source followed by
  the corresponding vector operations (or a single vector bitcast/collapse
  when the whole vector is reconstructed). The full-width combine path and
  the partial-slice path share the same chain validation and construction
  helpers; mixed chains, non-contiguous lanes, mixed sources, and unproven
  dynamic indices remain unchanged. This keeps packed register lanes intact
  instead of splitting them into scalar lanes and repacking them, matching
  the generic MI100 packed-value practice in `../int8-aiter` and
  `../int8-vllm`. No model kernel or quantization format is changed.
- Tests: expanded
  `loom/src/loom/transforms/vector/test/from_elements_slice.loom-test`
  from five to ten cases with low/high `f16 -> i16` bitcast slices (static
  and constant-dynamic indices), a full-width bitcast collapse, a partial
  `trunci` chain, and a mismatched-chain negative case.
- Targeted verification:
  - `//loom/src/loom/transforms/vector/... //loom/src/loom/ops/vector/... //loom/src/loom/target/arch/amdgpu/test/source_low:all`
    PASS (570 passed, 3 skipped).
  - `//loom/src/loom/transforms/... //loom/src/loom/ops/... //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/... //loom/src/loom/target:pipeline_test`
    PASS (1150 passed, 4 skipped).
  - Hardware bitwise differential (`/tmp/r13_bitcast_fold_check.loom`,
    gfx908): 16 distinct `i16`/`f16` bit patterns including NaN, infinities,
    negative values, subnormals, and exponent boundaries. The actual function
    reconstructs two eight-lane vectors through scalar extracts, scalar
    bitcasts, and `vector.from_elements`; compare against a direct `i16`
    vector load/store ref passes bitwise. The compiled adapter folds to two
    `global_load_dwordx4` plus two `global_store_dwordx4` copies with no
    per-lane unpack/repack instructions.
  - Served package compile smoke: `ep4multi10` four-rank package boots
    `models=4 kernels=712 compile_errors=0 compile_warnings=0`.

Isolated code-generation evidence
(`/tmp/route_u4/macro64_bench_baseline.loom`,
`@timing_q8_m512_k4096_n1024`, gfx908, compile report details):
- Round 12 baseline (`/tmp/macro64_r12`): 693 instructions, 310 vector ALU,
  48 VGPR (7 alignment overhead units), scheduled peak live 41, 50%
  occupancy, spills 0; `v_lshrrev_b32` 28, `v_lshlrev_b32` 47,
  `v_bfe_u32` 16, `v_or_b32` 16, `v_cndmask_b32` 36, `v_mov_b32` 54,
  `v_pk_add_f16` 16, `v_pk_mul_f16` 16, `ds_write_b128` 5, plus four low
  and four high SDWA f16 conversions.
- Round 13 (`/tmp/macro64_r13`): 633 instructions (-60, -8.66%), 230 vector
  ALU (-80, -25.81%), 40 VGPR (1 overhead unit), scheduled peak live 39,
  60% occupancy, spills 0; `v_lshrrev_b32` 12 (-16), `v_lshlrev_b32` 31
  (-16), `v_bfe_u32` 0 (-16), `v_or_b32` 0 (-16), `v_cndmask_b32` 20
  (-16; the two coalesced vector stores now select only their live
  register halves), `v_mov_b32` 73 (+19 register-group reorder copies for
  the contiguous `ds_write_b128` stores), with packed decode and store
  packets otherwise unchanged. The removed scalar high-half extraction and
  OR-based repack sequences were the extract/bitcast/coalescing round trip;
  the register reduction moves the kernel from the 50% to the 60%
  occupancy tier.

Isolated timing (macro64 fixture, clean-HEAD Round 12 binary
`/tmp/lb_r12_new` vs Round 13 binary `/tmp/lb_r13_new`, interleaved three
times):
- Single-dispatch (`dispatch_complete`, batch 1, warmup 1, one measured
  iteration): old p50 ns `[420049, 417199, 392859]` median 417199; new p50
  ns `[388199, 438089, 399599]` median 399599 (-4.22%). Old mean ns
  `[424332.0, 421758.0, 387327.6]` median 421758.0; new mean ns
  `[392748.3, 431230.8, 401370.7]` median 401370.7 (-4.83%). Variance is
  large on the shared 105 W-capped host.
- Batched (`dispatch_complete`, batch 8, warmup 2, four measured
  iterations): old p50 ns `[346057, 346792, 348612]` median 346792; new p50
  ns `[342582, 342256, 343086]` median 342582 (-1.21%). Old mean ns
  `[345671.6, 346000.6, 347534.9]` median 346000.6; new mean ns
  `[342065.5, 341945.8, 342833.4]` median 342065.5 (-1.14%). The direct
  evidence is the smaller instruction body and higher occupancy; the
  fixture timing is a modest improvement rather than a served-model claim.

##### Generated server diagnostic (Round 13 vs Round 12)

Source committed at `245bbf18fa` before the probe. Four-rank `ep4multi10`
booted at 04:41:58-04:42:08 UTC; probe ran 04:43:25-04:45:37 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and all
eight content hashes are identical to `r12probe` (04:29:43-04:31:55 UTC).
This is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk samples reached
1319 MHz in `r12probe` and 1502 MHz in `r13probe`, with 300-1502 MHz seen).
- W5 cold prompt median `5809.07 -> 5707.55 ms` (`-1.75%`; per-prompt
  `5776.91/5809.07/5866.89 -> 5676.73/5707.55/5775.46 ms`), decode median
  `46.831 -> 46.984 ms/step` (`+0.33%`; `46.466/46.831/47.222 ->
  46.588/46.984/47.413`).
- 17.5k warm-prefix prompt median `36075.06 -> 35533.23 ms` (`-1.50%`),
  warmed decode median `49.932 -> 49.966 ms/step` (`+0.07%`).
- Warmed prompt median `400.14 -> 399.42 ms` (`-0.18%`; the new run has
  wider spread `394.67-409.99 ms`), warmed decode median
  `50.351 -> 50.523 ms/step` (`+0.34%`).

## Round 14 — CDNA ternary bitwise descriptors and packed-table merge fusion

Date: 2026-12-26

### Fuse shifted table-tree merge selectors with `V_AND_OR_B32`

- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py`: added CDNA VOP3
  descriptors `amdgpu.v_lshl_or_b32`, `amdgpu.v_add_lshl_u32`,
  `amdgpu.v_and_or_b32`, and `amdgpu.v_or3_b32`. Each exposes
  SGPR/VGPR-capable `SRC0`/`SRC1`/`SRC2`, a VGPR result, a rematerializable
  pure-integer constraint, and `DEAD_REMOVABLE`; the three-source VOP3 literal
  forms are intentionally not added because CDNA does not have VOP3 literal
  packets. `sets.py` includes these descriptors only in the shared CDNA core
  overlay builder, covering CDNA1/2/3/4 and `gfx9_4_generic`, while RDNA3/4/5
  sets stay unchanged. `contracts.py` registers the four overlays for future
  source-to-low contract use.
- `loom/src/loom/target/arch/amdgpu/lower/table.c`: for a packed-byte permute
  tree with more than one merge, hoist the two merge constants once per low
  block (`0x04040404` in a VGPR, `0x03020100` in an SGPR) and emit
  `v_lshrrev_b32(index, selection_bit - 2)` followed by
  `v_and_or_b32(shifted, mask, base)`. The previous sequence emitted
  `v_and_b32_lit(index, 0x01010101 << selection_bit)`, a shift, and
  `v_or_b32_lit(..., 0x03020100)`. Single-merge trees and targets without
  `v_and_or_b32` retain the old sequence, so isolated single-lookup kernels
  do not pay two constant materializations for one saved VALU.
- This matches the packed byte-selector tables in
  `../int8-vllm/csrc/attention/octave_format.cuh` (whose `codes & 0x07070707`
  feeds `v_perm_b32` LUT trees) and the CDNA ternary-combine pattern in
  `../int8-aiter/csrc/kernels/rope/rope_common.h` (`v_and_or_b32` merging a
  masked vector into an existing result). No model package, kernel, or
  quantization format is changed.
- Tests: added
  `descriptors_test.py::test_cdna_ternary_bitwise_descriptors_cover_vop3_sources`,
  checking all four descriptors on CDNA1/2/3/4 and `gfx9_4_generic`, their
  operand classes, rematerializable constraint, and absence on RDNA sets.
  Updated `table_lookup_low_nibble_mask.loom-test` and
  `packed_lookup_widths_cdna.loom-test` goldens; single-merge
  `table_targets.loom-test` remains unchanged.

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu:descriptor_integration_test` PASS.
- `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (471 passed,
  3 skipped).
- `//loom/src/loom/transforms/... //loom/src/loom/ops/... //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/... //loom/src/loom/target:pipeline_test`
  PASS (1150 passed, 4 skipped).
- Hardware bitwise differential `/tmp/r12_table_check.loom` with
  `--scenario-correctness=true` PASS; grouped fixture
  `/tmp/group_linked3.loom` with `--scenario-correctness=true` PASS
  (`sample_count=1`, `failed_sample_count=0`).
- Served package compile smoke: four-rank `ep4multi10` booted
  05:04:49-05:04:56 UTC with `models=4 kernels=712 compile_errors=0
  compile_warnings=0`.

Isolated code-generation evidence:
- Grouped MXFP4 fixture (`/tmp/group_linked3.loom`,
  `/tmp/grp_r12_final` -> `/tmp/grp_r14_new`): 2508 -> 2464 instruction lines
  (-44, -1.75%), VALU excluding `v_mov` 1848 -> 1792 (-56, -3.03%);
  `v_and_or_b32` 0 -> 56, `v_or_b32` 58 -> 2, `v_and_b32` 150 -> 94,
  `v_lshrrev_b32` 92 unchanged, `v_perm_b32` 168 unchanged; `v_mov_b32`
  171 -> 179 (+8 materializations/copies), `s_mov_b32` 16 -> 20 (+4);
  allocation assignments 2599 -> 2551. VGPR 97 -> 98, SGPR 42 -> 42, spills
  0, scheduled peak live 97 -> 98, occupancy 20% unchanged. The direct
  structural effect is one fewer VALU per table-tree merge after amortizing
  two constants per block (56 old mask/or pairs replaced by 56 `v_and_or_b32`
  plus 8 VGPR and 4 SGPR constants).
- Macro64 fixture (`/tmp/macro64_r13` -> `/tmp/macro64_r14`): generated
  assembly and compile report are byte-identical (634 listed instructions,
  312 `v_*` instructions, 40 VGPR with 1 overhead unit, scheduled peak live
  39, 60% occupancy, spills 0).

Isolated timing (clean Round 13 binary `/tmp/lb_r13_new` vs Round 14 binary
`/tmp/lb_r14_new`, interleaved three times on the shared 105 W-capped host):
- Grouped fixture (`dispatch_complete`, batch 1, warmup 1, one measured
  iteration): old p50 ns `[110058, 111248, 110128]` median 110128; new p50
  ns `[108598, 112048, 106518]` median 108598 (-1.39%). Old mean ns
  `[110834.9, 114438.8, 114261.7]` median 114261.7; new mean ns
  `[109350.3, 115994.9, 109331.5]` median 109350.3 (-4.30%). The per-run
  spread is large; the instruction-count and selector-op reductions are the
  primary structural evidence.
- Macro64 fixture, unchanged codegen (`dispatch_complete`, batch 8, warmup 2,
  four measured iterations): old p50 ns `[354231, 354086, 352993]` median
  354086; new p50 ns `[353846, 352868, 353796]` median 353796 (-0.08%). Old
  mean ns `[353176.8, 352986.4, 352258.6]` median 352986.4; new mean ns
  `[352886.3, 351971.2, 352835.8]` median 352835.8 (-0.04%), consistent with
  identical generated code and run noise.

##### Generated server diagnostic (Round 14 vs Round 13)

Source committed at `802b65375f` before the probe. Four-rank `ep4multi10`
booted at 05:04:49-05:04:56 UTC; probe ran 05:06:38-05:08:49 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and all
eight content hashes are identical to `r13probe` (04:43:25-04:45:37 UTC).
This is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk samples reached
1235 MHz in `r14probe` and 1502 MHz in `r13probe`, with 300-1235 MHz seen in
`r14probe`).
- W5 cold prompt median `5707.55 -> 5689.50 ms` (`-0.32%`; per-prompt
  medians `5676.73/5707.55/5775.46 -> 5651.10/5689.50/5739.54 ms`), decode
  median `46.984 -> 46.953 ms/step` (`-0.07%`; trial medians
  `46.588/46.984/47.413 -> 46.591/46.953/47.302`).
- 17.5k warm-prefix prompt median `35533.23 -> 35371.61 ms` (`-0.45%`),
  warmed decode median `49.966 -> 50.021 ms/step` (`+0.11%`).
- Warmed prompt median `399.42 -> 397.60 ms` (`-0.46%`; new run spread
  `392.73-400.86 ms` vs old `394.67-409.99 ms`), warmed decode median
  `50.523 -> 50.441 ms/step` (`-0.16%`).

## Round 15 — Shift through truncation-extension chains

Date: 2026-12-26

### Fold shifts over truncation-extension chains into source shifts

- `loom/src/loom/transforms/scalar/combine_patterns.c`: extended
  `loom_scalar_shift_narrowing_pattern` to fold
  `shli(extui(trunci(x : iN) : iW), s)` and the corresponding `extsi` form
  when the truncated source already has the shift result width `N` and
  `s + W >= N`. The truncation clears bits below `W` and the shift discards
  everything above `N`; when `s + W >= N`, every bit the shift retains is in
  the low `W` bits that both `extui` and `extsi` preserve from `x`, so the
  result is exactly `(x << s) mod 2^N`. The folded shift drops outer overflow
  flags while retaining the same modulo value, matching the existing
  narrow-shift contract. The original unsigned-narrowing fold is unchanged
  for inputs that fit `W - s` bits; `extsi` only uses the new truncation fold.
- This targets the scalar BF16 encode/decode sequences in
  `llm.mistral5.gdp.convolution_tiled` (`trunci i32->i16`, `extui i16->i32`,
  `shli 16`) and analogous narrowing/extension round trips. No target kernel
  or model package is special-cased; the rule is target-independent scalar
  algebra and preserves all wider source/result mismatches.
- Tests: added positive cases for the BF16 high-half encode (`extui`, shift
  16) and signed extension with overflow flags (`extsi`, shift 17), plus
  negative cases for overlap (`s + W = N - 1`) and a source width wider than
  the result. `//loom/src/loom/transforms/scalar/test:shift_narrowing` PASS
  (10 tests); `//loom/src/loom/transforms/scalar/test:all` PASS;
  `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1150 passed, 4 skipped).
- Hardware bitwise differential `/tmp/shift_fold_check.loom`
  (`--scenario-correctness=true`) PASS on 64 varied i32 inputs covering shift
  combinations 0/1/max/negative/random, including the non-folded overlap
  case and `nsw|nuw` flags.
- Served package compile smoke: four-rank `ep4multi10` booted
  05:18:21-05:18:31 UTC with `models=4 kernels=712 compile_errors=0
  compile_warnings=0`.

Isolated code-generation evidence:
- Scalar-demand fixture `/tmp/gdp_conv.loom` (`/tmp/conv_r14_cur` ->
  `/tmp/conv_r15_cur`): listed instruction lines 437 -> 430 (-7, -1.60%);
  `v_and_b32` 24 -> 20 (-4), `v_and_b32` with `0xffff` 8 -> 4 (-4),
  `s_nop` 8 -> 5 (-3), all other instruction counts unchanged. The remaining
  four `0xffff` masks keep the loop-carried `i16` state truncations alive;
  the removed masks were the output-store encode chains whose only consumer
  was the foldable shift. The four removed VALU masks also removed three
  scheduler NOPs.
- Grouped MXFP4 fixture (`/tmp/group_linked3.loom`, `/tmp/grp_r14_new` ->
  `/tmp/grp_r15_new`) and macro64 fixture
  (`/tmp/route_u4/macro64_bench_baseline.loom`, `/tmp/macro64_r14` ->
  `/tmp/macro64_r15`): generated assembly bytes and SHA-256 are identical,
  confirming the fold does not perturb other code shapes.

Isolated timing (clean Round 14 binary `/tmp/lb_r14_new` vs Round 15 binary
`/tmp/lb_r15_new`, five interleaved pairs on the shared 105 W-capped host):
- Scalar-demand fixture (`dispatch_complete`, batch 8, warmup 1, eight
  measured iterations): old p50 ns `[370928, 371143, 369969, 367288,
  370048]` median 370048; new p50 ns `[367892, 364859, 367055, 364046,
  367283]` median 367055 (-0.81%). Old mean ns median 369734.088; new mean
  ns median 366655.086 (-0.83%). Every interleaved pair favored the new
  binary, consistent with the removed masks and NOPs.

##### Generated server diagnostic (Round 15 vs Round 14)

Source committed at `12e503b285` before the probe. Four-rank `ep4multi10`
booted at 05:18:21-05:18:31 UTC; probe ran 05:20:12-05:22:23 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and all
eight content hashes are identical to `r14probe` (05:06:38-05:08:49 UTC).
This is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk samples reached
1404 MHz in `r15probe` vs 1235 MHz in `r14probe`, with 300-1404 MHz seen).
- W5 cold prompt median `5689.50 -> 5734.18 ms` (`+0.79%`; per-prompt
  `5651.10/5689.50/5739.54 -> 5690.79/5734.18/5808.57 ms`), decode median
  `46.953 -> 47.135 ms/step` (`+0.39%`; `46.591/46.953/47.302 ->
  46.728/47.135/47.528`).
- 17.5k warm-prefix prompt median `35371.61 -> 35714.47 ms` (`+0.97%`),
  warmed decode median `50.021 -> 50.283 ms/step` (`+0.52%`).
- Warmed prompt median `397.60 -> 399.83 ms` (`+0.56%`; old spread
  `392.73-400.86 ms`, new `396.13-401.17 ms`), warmed decode median
  `50.441 -> 50.611 ms/step` (`+0.34%`).
The served single-arm result is slightly slower and within the observed
host/clock drift band; the isolated fixture and exact bitwise checks show the
targeted code-gen reduction, so this is retained as a verified generic fold.

## Round 16 — Fuse scalar add chains into `v_add3_u32`

Date: 2026-12-26

### Contract-level three-input addition fusion

- `loom/py/loom/target/arch/amdgpu/contracts/integer.py`: added
  `_scalar_add3_rules()`, matching an outer `scalar.addi` whose `lhs` or `rhs`
  is the exclusive same-block definition of another `scalar.addi` (either
  operand position), and emitting one `amdgpu.v_add3_u32` with the producer's
  two operands and the outer addend. The source-node guards require both
  additions to carry no `nsw`/`nuw` overflow contracts, and the root result
  must be a VGPR; shared producer results, flagged additions, and scalar
  chains remain on their existing `s_add_u32`/`v_add_u32` paths.
- `loom/py/loom/target/arch/amdgpu/descriptors/contracts.py`: registered the
  existing CDNA/RDNA `amdgpu.v_add3_u32` overlay in the contract descriptor
  projection (base form without literal operand forms, consistent with CDNA's
  lack of VOP3 literal packets).
- Emitted descriptor operations use
  `DescriptorOperandMaterialization.TARGET`, invoking
  `loom_amdgpu_legalize_vop3_scalar_sources`. On CDNA's single-scalar-source
  VOP3 bus this materializes excess SGPR operands to VGPRs before the add3;
  a two-SGPR-plus-VGPR kernel compiles to `v_mov_b32` plus a one-SGPR
  `v_add3_u32`.
- Tests: added `scalar_add3_chain.loom-test` covering VGPR chains in both
  outer operand orders, an SGPR `32767` addend (emits one `s_mov_b32` and
  `v_add3_u32`), inner `nuw` and outer `nsw` rejection, and an observable
  shared partial sum rejection. Updated six existing source-low goldens where
  independent add pairs now fuse (`cache_policy`,
  `complete_offset_recurrence`, `conversion_float8`, `divergent_loop_carry`,
  `memory_scalar_packets`, `workgroup_storage_bank_layout`).
- Verification: `//loom/py/loom/target/arch/amdgpu/contracts:contracts_test`
  PASS; `//loom/py/loom/target/arch/amdgpu:descriptor_integration_test` PASS;
  `//loom/src/loom/target/arch/amdgpu/test/source_low:all` PASS (472 passed,
  3 skipped); broad
  `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1151 passed, 4 skipped).
- Hardware bitwise differentials on gfx908:
  `/tmp/add3_check.loom --scenario-correctness=true` PASS for 64 varied i32
  triples across four chain shapes (variable chain, constant addend, repeated
  operand, reordered outer operand) with reference partials kept alive;
  `/tmp/shift_fold_check.loom --scenario-correctness=true` still PASS.
- Served package compile smoke: four-rank `ep4multi10` booted
  05:32:07-05:32:17 UTC with `models=4 kernels=712 compile_errors=0
  compile_warnings=0`.

Isolated code-generation evidence:
- Scalar-demand fixture `/tmp/gdp_conv.loom` (`/tmp/conv_r15_cur` ->
  `/tmp/conv_r16_cur`): listed instruction lines 430 -> 423 (-7, -1.63%);
  `v_add_u32` 17 -> 1 (-16), `v_add3_u32` 0 -> 8 (+8), `s_mov_b32` 24 -> 25
  (+1); all other instruction counts unchanged. All 16 BF16 encode-chain
  additions now lower as eight `v_add3_u32` using one SGPR `0x7fff` constant
  hoisted before the loop.
- Grouped MXFP4 fixture (`/tmp/group_linked3.loom`, `/tmp/grp_r15_new` ->
  `/tmp/grp_r16_new`) and macro64 fixture
  (`/tmp/route_u4/macro64_bench_baseline.loom`, `/tmp/macro64_r15` ->
  `/tmp/macro64_r16`): generated assembly bytes and SHA-256 are identical.

Isolated timing (clean Round 15 binary `/tmp/lb_r15_new` vs Round 16 binary
`/tmp/lb_r16_new`, five interleaved pairs on the shared 105 W-capped host):
- Scalar-demand fixture (`dispatch_complete`, batch 8, warmup 1, eight
  measured iterations): old p50 ns `[366666, 367214, 366915, 367202,
  366576]` median 366915; new p50 ns `[364141, 363666, 363412, 363857,
  363931]` median 363857 (-0.83%). Old mean ns median 366471.286; new mean
  ns median 363461.457 (-0.82%). Every interleaved pair favored the new
  binary.

##### Generated server diagnostic (Round 16 vs Round 15)

Source committed at `5097d1442a` before the probe. Four-rank `ep4multi10`
booted at 05:32:07-05:32:17 UTC; probe ran 05:33:48-05:35:59 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and all
eight content hashes are identical to `r15probe` (05:20:12-05:22:23 UTC).
This is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk samples reached
1472 MHz in `r16probe` vs 1404 MHz in `r15probe`, with 300-1472 MHz seen).
- W5 cold prompt median `5734.18 -> 5709.18 ms` (`-0.44%`; per-prompt
  `5690.79/5734.18/5808.57 -> 5662.65/5709.18/5765.42 ms`), decode median
  `47.135 -> 46.964 ms/step` (`-0.36%`; `46.728/47.135/47.528 ->
  46.611/46.964/47.360`).
- 17.5k warm-prefix prompt median `35714.47 -> 35508.42 ms` (`-0.58%`),
  warmed decode median `50.283 -> 50.011 ms/step` (`-0.54%`).
- Warmed prompt median `399.83 -> 395.39 ms` (`-1.11%`; per-trial
  `396.13/399.83/401.17 -> 394.69/395.39/404.80 ms`), warmed decode median
  `50.611 -> 50.450 ms/step` (`-0.32%`).

## Round 17 — Guard at-most-one-trip loops instead of iterating

Date: 2026-12-26

### Conditionalize resultless `scf.for` loops with bounded single execution

- `loom/src/loom/ops/scf/canonicalize_loop.c`: after zero- and exact
  single-trip loop handling, added a canonicalization for policy-free,
  resultless `scf.for` loops whose integer lower/upper/step facts prove at most
  one iteration (`lower_lo + step_lo >= upper_hi`, checked addition with
  positive step and non-float bounds). The transform emits
  `index.cmp slt/ult, lower, upper` (signed for index, unsigned for offset)
  and moves the body into the `scf.if` then-region with the induction value
  replaced by the lower bound, removing the loop backedge, induction update,
  and per-iteration compare/exec-mask maintenance. Multi-block, policy-bearing,
  resultful, or multi-trip loops are unchanged.
- `loom/src/loom/ops/scf/test/canonicalize.loom-test`: added a positive
  workitem-strided at-most-one resultless case and a negative two-trip
  range case. Updated `memory_footprint.loom-test` for the conditionalized
  guarded-loop fixture.
- Verification: `//loom/src/loom/ops/scf/test:all` PASS (66 tests),
  `//loom/src/loom/transforms/scf/test:all` PASS,
  `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1151 passed, 4 skipped).
  Hardware bitwise differential `/tmp/atmostone_check.loom`
  (`--scenario-correctness=true`) PASS across 64 varied lower bounds with
  manual-conditional reference for the transformed inner loop.
- Served package compile smoke: four-rank `ep4multi10` booted
  05:48:38-05:48:46 UTC with `models=4 kernels=712 compile_errors=0
  compile_warnings=0`.

Isolated code-generation evidence:
- Macro64 fixture (`/tmp/route_u4/macro64_bench_baseline.loom`,
  `/tmp/macro64_r16` -> `/tmp/macro64_r17`): listed instructions 634 -> 607
  (-27, -4.26%); `v_mov_b32` 73 -> 59 (-14), `s_branch` 27 -> 22 (-5),
  `s_mov_b64_exec_read` 5 -> 1 (-4), `v_add_u32` 24 -> 20 (-4),
  `v_cmp_lt_i32` 4 -> 2 (-2), `s_cbranch_scc0` 17 -> 18 (+1),
  `s_cbranch_scc1` 6 -> 5 (-1), `s_mov_b32` 52 -> 53 (+1),
  `s_waitcnt` 28 -> 27 (-1), `v_swap_b32` 1 -> 3 (+2). Three workitem-strided
  resultless loops become guarded bodies and drop the loop-carried IVs and
  backedge branches.
- Grouped MXFP4 fixture (`/tmp/group_linked3.loom`, `/tmp/grp_r16_new` ->
  `/tmp/grp_r17`) and scalar-demand fixture (`/tmp/gdp_conv.loom`,
  `/tmp/conv_r16_final` -> `/tmp/conv_r17`): generated assembly bytes are
  identical.

Isolated timing (clean Round 16 binary `/tmp/lb_r16_new` vs Round 17 binary
`/tmp/lb_r17_new`, five interleaved pairs on the shared 105 W-capped host):
- Macro64 fixture (`dispatch_complete`, batch 8, warmup 2, four measured
  iterations): old p50 ns `[341409, 341832, 342506, 343119, 342047]` median
  342047; new p50 ns `[335521, 341082, 340061, 338138, 336818]` median 338138
  (-1.14%). Old mean ns median 342120.541; new mean ns median 336837.974
  (-1.54%). Every new sample was below every old sample.

##### Generated server diagnostic (Round 17 vs Round 16)

Source committed at `eff7c2c56a` before the probe. Four-rank `ep4multi10`
booted at 05:48:38-05:48:46 UTC; probe ran 05:50:18-05:52:29 UTC. Known-answer
request correct and identical on all ranks (sha `d085963076de7bb2`), and all
eight content hashes are identical to `r16probe` (05:33:48-05:35:59 UTC).
This is a greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk samples reached
1363 MHz in `r17probe` vs 1472 MHz in `r16probe`).
- W5 cold prompt median `5709.18 -> 5676.62 ms` (`-0.57%`; per-prompt
  `5662.65/5709.18/5765.42 -> 5631.43/5676.62/5725.59 ms`), decode median
  `46.964 -> 46.907 ms/step` (`-0.12%`; `46.611/46.964/47.360 ->
  46.562/46.907/47.263`).
- 17.5k warm-prefix prompt median `35508.42 -> 35318.76 ms` (`-0.53%`),
  warmed decode median `50.011 -> 49.876 ms/step` (`-0.27%`).
- Warmed prompt median `395.39 -> 391.92 ms` (`-0.88%`; per-trial
  `394.69/395.39/404.80 -> 391.45/391.92/403.50 ms`), warmed decode median
  `50.450 -> 50.392 ms/step` (`-0.11%`).

## Round 18 — Select carried results when guarding single-trip loops

Date: 2026-12-26

### Extend at-most-one-trip `scf.for` guarding to carried results

- `loom/src/loom/ops/scf/canonicalize_loop.c`: generalized the Round 17
  at-most-one-trip canonicalization from resultless loops to loops with
  ordinary non-reference result types when results match iter_args and yielded
  values in count. Emits `scf.if ... -> (result types)` with the body moved into
  the then region and a yielded initial-value else region; block arguments are
  substituted with the lower bound and initial iter_args; result names are
  preserved via the rewriter checkpoint. Policy-bearing, tied-result, and
  multi-trip loops remain unchanged.
- `loom/src/loom/ops/scf/test/canonicalize.loom-test`: added positive carried
  result at-most-one test (`scf.if` selecting yielded body vs initial value)
  and negative two-trip carried loop test. Updated four dependent goldens in
  `source_low/divergent_loop_carry`, `source_low/memory_global`,
  `transforms/scf/scf_pipeline_facts`, and `transforms/vector/bank_sroa_branches`
  where peeled/tail loops proven at-most-one become guarded bodies/selects.
- Verification: `//loom/src/loom/ops/scf/test:canonicalize` PASS (97 cases),
  broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1151 passed, 4 skipped).
  Hardware bitwise differential `/tmp/atmostone_carry_check.loom`
  (`--scenario-correctness=true`) PASS across 64 varied lower bounds (zero- and
  one-trip cases) with manual conditional reference for carried results;
  `/tmp/atmostone_check.loom` still PASS.

Codegen/performance evidence:
- Main isolated fixtures remain byte-identical to Round 17: macro64
  (`/tmp/macro64_r17` -> `/tmp/macro64_r18`, 607 listed instruction lines),
  grouped MXFP4 (`/tmp/grp_r17` -> `/tmp/grp_r18`, 2464), scalar-demand GDP
  (`/tmp/conv_r17` -> `/tmp/conv_r18`, 423).
- Source-low goldens demonstrate the intended effect on peeled/tail loops with
  carried state, e.g. diverted loop-carry else arm and global-reduction tail.

##### Generated server diagnostic (Round 18 vs Round 17)

Source committed at `a25e15b2a4` before the probe. Four-rank `ep4multi10`
booted at 05:56:45-05:56:52 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 05:58:27-06:00:41 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all eight
content hashes are identical to `r17probe` (05:50:18-05:52:29 UTC). This is a
single-arm greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput; it is clock/power sensitive and ran with noticeably lower
recorded peak clocks (Sclk max 1363 MHz on card2 in `r17probe` vs 1235 MHz on
cards 1/2 in `r18probe`, 9.4% lower).
- W5 cold prompt median `5676.62 -> 5764.17 ms` (`+1.54%`; per-prompt
  `5631.43/5676.62/5725.59 -> 5700.34/5764.17/5840.03`), decode median
  `46.907 -> 47.335 ms/step` (`+0.91%`; `46.562/46.907/47.263 ->
  46.935/47.335/47.705`).
- 17.5k warm-prefix prompt median `35318.76 -> 35920.78 ms` (`+1.70%`),
  warmed decode median `49.876 -> 50.305 ms/step` (`+0.86%`).
- Warmed prompt median `391.92 -> 404.98 ms` (`+3.33%`; per-trial
  `391.45/391.92/403.50 -> 402.87/407.45/404.98 ms`), warmed decode median
  `50.392 -> 50.798 ms/step` (`+0.81%`).

## Round 19 — Combine adjacent same-condition conditionals

Date: 2026-12-26

### Merge sibling `scf.if` operations sharing one condition

- `loom/src/loom/ops/scf/canonicalize.c`: added a canonicalization that merges
  adjacent sibling `scf.if` operations whose conditions are value-equal and
  that both have else regions. Intervening operations are allowed only when
  they are effect-free, safe to speculate, and do not consume results of the
  first conditional (including inside the second conditional's regions); they
  move before the merged guard in original order. The merged `scf.if`
  concatenates both then and else bodies and result tuples, preserves result
  names, replaces all uses, and erases both original conditionals. Tied results,
  attributes, instance flags, value-dependent result types, type or attribute
  uses of results, effects between conditionals, differing conditions,
  dependent second arms, and multi-block arms remain unchanged.
- `loom/src/loom/ops/scf/test/canonicalize.loom-test`: added five cases:
  adjacent same-condition guarded loads with an intervening relocatable index
  constant, a three-conditional chain collapsing to one guard, differing
  conditions, a second arm depending on the first result, and an observable
  store between conditionals. Updated the `template_motion.loom-test` case 4
  golden where two pure-call conditionals now merge into one guard.
- Verification: `//loom/src/loom/ops/scf/test:canonicalize` PASS (102 cases);
  broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1151 passed, 4 skipped).
  Hardware differential `/tmp/if_merge_check.loom --scenario-correctness=true`
  PASS with 192 varied i32 input values, three same-condition guarded loads
  with intervening pure offsets, first-half-true/second-half-false predicate,
  and a manual unconditional-load plus `scf.select` reference kernel.

Codegen evidence:
- Grouped MXFP4 fixture (`/tmp/group_linked3.loom`, `/tmp/grp_r18` ->
  `/tmp/grp_r19`): listed instructions 2464 -> 2380 (-84, -3.41%), listing
  bytes 96580 -> 94079 (-2501, -2.59%); `s_branch` 49 -> 21 (-28),
  `s_mov_b64` 33 -> 12 (-21), `v_mov_b32` 179 -> 164 (-15), `s_and_saveexec_b64`
  14 -> 7 (-7), `s_andn2_b64` 9 -> 2 (-7), `s_cbranch_scc0` 26 -> 19 (-7),
  `s_cbranch_scc1` 10 -> 3 (-7), `v_lshl_add_u32` 32 -> 25 (-7),
  `v_lshlrev_b32` 36 -> 29 (-7), `s_waitcnt` 68 -> 72 (+4), `v_swap_b32`
  23 -> 41 (+18). The eight guarded panel loads now share one conditional
  skeleton and one address computation chain; register-permutation swaps
  increase slightly while branch/mask scaffolding and wait control drop.
- Macro64 fixture (`/tmp/macro64_r18` -> `/tmp/macro64_r19`, 607 listed
  instructions, 22334 listing bytes) and GDP convolution fixture
  (`/tmp/conv_r18` -> `/tmp/conv_r19`, 423 instructions, 15912 bytes) are
  byte-identical.

Isolated timing (clean Round 18 binary `/tmp/lb_r18_new` vs committed final
Round 19 binary `/tmp/lb_r19_final`, five interleaved AB/BA pairs,
`dispatch_complete`, batch 1, warmup 1, iterations 1):
- Old p50 ns `[108449, 112919, 117058, 106179, 107729]` median 108449; new
  p50 ns `[103029, 107129, 107199, 103989, 107729]` median 107129 (-1.22%).
  Old mean ns median 115850.6; new mean ns median 110368.8 (-4.73%). An
  earlier five-pair trial with the pre-finalization binary measured p50 median
  104579 -> 100999 (-3.42%) and mean median 107580.6 -> 102630.9 (-4.60%);
  direction is consistent but host noise is visible, so treat timing magnitude
  as approximate and the instruction/bytes reduction as deterministic.

##### Generated server diagnostic (Round 19 vs Round 18)

Source committed at `9e2972cc73` before the probe. Four-rank `ep4multi10`
booted at 06:11:47-06:11:57 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 06:14:06-06:16:15 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all eight
content hashes are identical to `r18probe` and `r17probe`. This is a
single-arm greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (Sclk max recorded 1283 MHz
in `r19probe` vs 1235 MHz in `r18probe` and 1363 MHz in `r17probe`).
- W5 cold prompt median `5764.17 -> 5658.55 ms` (`-1.83%`; per-prompt
  `5700.34/5764.17/5840.03 -> 5605.76/5658.55/5711.17`), decode median
  `47.335 -> 45.768 ms/step` (`-3.31%`; `46.935/47.335/47.705 ->
  45.455/45.768/46.112`).
- 17.5k warm-prefix prompt median `35920.78 -> 35336.19 ms` (`-1.63%`),
  warmed decode median `50.305 -> 48.643 ms/step` (`-3.30%`).
- Warmed prompt median `404.98 -> 383.84 ms` (`-5.22%`; per-trial
  `402.87/407.45/404.98 -> 379.54/385.50/383.84 ms`), warmed decode median
  `50.798 -> 49.051 ms/step` (`-3.44%`; `50.514/50.798/50.895 ->
  48.785/49.051/49.199`).
- Relative to `r17probe`, `r19probe` cold decode improves `46.907 -> 45.768`
  (`-2.43%`), warm-prefix decode `49.876 -> 48.643` (`-2.47%`), warmed decode
  `50.392 -> 49.051` (`-2.66%`), and warmed prompt `391.92 -> 383.84`
  (`-2.06%`) despite a lower recorded peak Sclk (1283 vs 1363 MHz).

## Round 20 — Fuse shift/mask/OR chains into CDNA ternary bitwise ops

Date: 2026-12-26

### Contract-level `v_lshl_or_b32` / `v_and_or_b32` / `v_or3_b32` fusion

- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py`,
  `descriptors/contracts.py`, `descriptors/sets.py`: added CDNA VOP3
  immediate-source descriptor forms `amdgpu.v_lshl_or_b32.shift_imm`
  (`SRC1` inline shift, 0..31), `amdgpu.v_add_lshl_u32.shift_imm` (`SRC2`
  inline shift), and `amdgpu.v_and_or_b32.mask_imm` (`SRC1` inline mask,
  0..64), with no VOP3 literal forms on CDNA. Registered the forms in the
  contract projection and CDNA core overlays.
- `loom/py/loom/target/arch/amdgpu/contracts/arithmetic.py`: added vector
  fusion rules that consume a single-use same-block source-node producer:
  `vector.shli(x, exact 0..31)` feeding `vector.ori(..., other)` becomes
  `v_lshl_or_b32.shift_imm`; `vector.andi(x, exact mask 0..64)` feeding
  `vector.ori(..., other)` becomes `v_and_or_b32.mask_imm`; and a same-block
  single-use `vector.ori` feeding another `vector.ori` becomes one
  `v_or3_b32`. Both commutative operand positions and mask sides are
  covered; exact constant `other` operands are left to existing
  inline/literal rules.
- `loom/py/loom/target/arch/amdgpu/contracts/integer.py`: added matching
  scalar i32 rules for VGPR `scalar.ori` after single-use `scalar.shli` /
  `scalar.andi` with exact shifts/masks, using
  `DescriptorOperandMaterialization.TARGET` for CDNA VOP3 scalar-source
  legalization.
- `loom/py/loom/target/arch/amdgpu/contracts/arithmetic_test.py`: excluded
  source-node fusion rows from the existing singleton rule-order assertions.
- `loom/src/loom/target/arch/amdgpu/test/source_low/ternary_bitwise_fusion.loom-test`:
  added 11 source-low cases covering vector and scalar shift+OR, mask+OR,
  OR tree fusion, swapped operand positions/mask sides, shared-producer
  fallback, dynamic-shift fallback, and large-mask fallback.

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu:descriptors_test`,
  `descriptor_integration_test`, and
  `//loom/py/loom/target/arch/amdgpu/contracts:contracts_test` PASS.
- `//loom/src/loom/target/arch/amdgpu/test/source_low:ternary_bitwise_fusion`
  PASS (11 cases); broad
  `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/py/loom/target/arch/amdgpu/...
  //loom/src/loom/target:pipeline_test` PASS (1152 passed, 4 skipped).
- Hardware differential checks on gfx908:
  `/tmp/ternary_vec_check.loom --scenario-correctness=true` PASS across 192
  varied i32 inputs (shift+or in both orders, mask+or in both orders, and
  or3 chain) against an independent widened-i64 reference;
  `/tmp/ternary_scalar_check.loom --scenario-correctness=true` PASS across
  128 varied i32 inputs for scalar fusion and widened-i64 reference.

Model-root instruction-count evidence (standalone compilation of roots from
`/tmp/model_ep4multi10.loom` with `/tmp/loom-compile-r19` vs committed
`/tmp/loom-compile-r20`, target gfx908, all with status OK):
- `llm.portable.rows_q5_0`: 844 -> 808 instructions (-36, -4.27%)
- `llm.portable.packed_singleton_gemv`: 1624 -> 1588 (-36, -2.22%)
- `llm.portable.head_logits_rows`: 5405 -> 5384 (-21, -0.39%)
- `llm.embedding.ordinary_f32_kernel`: 1829 -> 1811 (-18, -0.98%)
- `llm.portable.rows_q6_k`: 784 -> 771 (-13, -1.66%)
- `llm.portable.rows_q5_k`: 779 -> 766 (-13, -1.66%)
- `llm.portable.rows_q4_k`: 735 -> 732 (-3, -0.41%)
- `llm.portable.scaled_projection_q4k`: 374 -> 371 (-3, -0.80%)
- `mistral5.publish_bf16`: 361 -> 360 (-1, -0.28%)
- Unchanged roots: `rows_q8_0` 548, `rows_f16` 500, `rows_bf16` 500,
  `gemv_q4_0` 1758, `gemv_q8_0` 1410, `mistral5.rms_rows` 312,
  `mistral5.add_rows` 104, `ffn.relu2_bf16_rows` 108. Isolated macro64
  (`607`), grouped MXFP4 (`2380`), and GDP convolution (`423`) listings remain
  byte-identical to Round 19. Disassembly of `rows_q5_k` shows new
  `v_and_or_b32` and `v_lshl_or_b32` immediate-source packets replacing
  separate `v_and_b32` + `v_or_b32` and `v_lshlrev_b32` + `v_or_b32` pairs.

##### Generated server diagnostic (Round 20 vs Round 19)

Source committed at `7f2c442f9f` before the probe. Four-rank `ep4multi10`
booted at 06:38:57-06:39:05 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 06:40:28-06:42:34 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all eight
content hashes are identical to `r19probe`/`r18probe`/`r17probe`. This is a
single-arm greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, and includes clock/thermal drift (recorded peak Sclk
1404 MHz in `r20probe` vs 1283 MHz in `r19probe` and 1363 MHz in `r17probe`).
- W5 cold prompt median `5658.55 -> 5476.02 ms` (`-3.23%`; per-prompt
  `5605.76/5658.55/5711.17 -> 5436.50/5476.02/5521.97`), decode median
  `45.768 -> 44.964 ms/step` (`-1.76%`; `45.455/45.768/46.112 ->
  44.672/44.964/45.288`).
- 17.5k warm-prefix prompt median `35336.19 -> 34215.58 ms` (`-3.17%`),
  warmed decode median `48.643 -> 48.002 ms/step` (`-1.32%`).
- Warmed prompt median `383.84 -> 370.31 ms` (`-3.52%`; per-trial
  `379.54/385.50/383.84 -> 370.31/368.69/378.02 ms`), warmed decode median
  `49.051 -> 48.348 ms/step` (`-1.43%`; `48.785/49.051/49.199 ->
  48.087/48.348/48.461`).
- Relative to `r17probe`, `r20probe` cold prompt improves `5676.62 ->
  5476.02` (`-3.53%`), cold decode `46.907 -> 44.964` (`-4.14%`),
  warm-prefix prompt `35318.76 -> 34215.58` (`-3.13%`), warm-prefix decode
  `49.876 -> 48.002` (`-3.76%`), warmed prompt `391.92 -> 370.31`
  (`-5.51%`), and warmed decode `50.392 -> 48.348` (`-4.06%`).

## Round 21 — Collapse forwarded low CFG register tuples across traversals

Date: 2026-12-26

### Fixed-point low CFG tuple decomposition with a continuation guard

- `loom/src/loom/codegen/low/transforms/cfg_tuple_decomposition.c`: the
  existing single planning traversal could decompose a sliced inner tuple
  block argument and leave the outer forwarded tuple that fed it intact, so
  downstream register allocation still materialized contiguous tuple copies
  at branch/loop edges. The pass now iterates `low-decompose-cfg-tuples`
  planning until a traversal claims no slots.
- `loom/src/loom/codegen/low/transforms/cfg_tuple_projection.{c,h}`: added a
  continuation projection rule used on traversals after the first. The first
  traversal keeps the original behavior for every register tuple with more
  than one unit; repeated traversals only collapse forwarded tuples with at
  least five register units. On the model's grouped MXFP4 down-projection
  specialization, allowing repeated traversal of 4-unit tuples together with
  16-unit tuples raised VGPR count `100 -> 140` (residency `2 -> 1` subgroups
  per SIMD) and slowed that kernel by `~40%` in `/tmp/group_down_like.loom`;
  the continuation guard keeps its VGPR count at `100` while preserving the
  large-tuple forwarding wins in rows/gemv/head kernels. Statistics accumulate
  across traversals.
- `loom/src/loom/codegen/low/transforms/test/cfg_tuple_decomposition.loom-test`:
  added an 8-register forwarded tuple chain case that verifies one pass
  invocation reaches the fixed point. Existing x2/x4 grouping behavior is
  preserved and `cfg_tuple_groups` stays unchanged.

Targeted verification:
- `//loom/src/loom/codegen/low/transforms/test:cfg_tuple_decomposition` and
  `cfg_tuple_groups` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test` PASS (1356 passed, 4 skipped).
- Hardware differential `/tmp/tuple_pack_check.loom` (`--scenario-correctness=true`
  on gfx908): vector<16xf32> loop-carried chain through nested `scf.for` /
  `scf.if` and forwarded blocks vs scalar reference, bitwise PASS over 128
  varied f32 inputs including `-0.0`, `+0.0`, `1.5e-38`, and large negatives.

Model-root instruction-count evidence (standalone compilation from
`/tmp/model_ep4multi10.loom` with `/tmp/loom-compile-r20` vs committed
`/tmp/loom-compile-r21final`, target gfx908, all successful roots):
- `rows_f16`: 500 -> 485 (-15, -3.00%), `v_mov_b32` 100 -> 84
- `rows_bf16`: 500 -> 485 (-15, -3.00%), `v_mov_b32` 100 -> 84
- `rows_q4_k`: 732 -> 721 (-11, -1.50%), `v_mov_b32` 100 -> 93
- `rows_q5_k`: 766 -> 735 (-31, -4.05%), `v_mov_b32` 127 -> 97
- `rows_q5_0`: 808 -> 794 (-14, -1.73%), `v_mov_b32` 87 -> 76
- `rows_q6_k`: 771 -> 757 (-14, -1.82%), `v_mov_b32` 102 -> 101
- `rows_q8_0`: 548 -> 528 (-20, -3.65%), `v_mov_b32` 87 -> 72
- `head_logits_rows`: 5384 -> 5270 (-114, -2.12%), `v_mov_b32` 864 -> 766
- `gemv_q4_0`: 1758 -> 1678 (-80, -4.55%), `v_mov_b32` 230 -> 144
- `gemv_q8_0`: 1410 -> 1318 (-92, -6.52%), `v_mov_b32` 238 -> 118
- Unchanged: `packed_singleton_gemv` 1588, `embedding.ordinary_f32_kernel`
  1811, `scaled_projection_q4k` 371, `allreduce_large` 899,
  `mistral5.attend_selected` 1013; `mistral5.sparse_qk` 682 -> 683 (+1).
- Total across this 16-root set: 19541 -> 19136 (-405, -2.07%).
- Isolated grouped down specialization (`/tmp/group_down_like.loom`,
  G=13184 M=512 K=4096 N=768 X=128 T=10): Round 20 VGPR 100 / peak 100,
  p50 3.112 ms, mean 3.078 ms; unrestricted fixed point VGPR 140 / peak 140,
  p50 4.342 ms, mean 4.303 ms; final continuation-guarded pass VGPR 100 /
  peak 100, p50 3.126 ms, mean 3.091 ms.
- Full-model 3k profile capture (`/tmp/prof_r20_3k` vs
  `/tmp/prof_r21final_3k`, one cold 3.24k-token request each): prompt
  `6019.7 -> 5761.1 ms` (`-4.30%`), predicted `144.2 -> 137.9 ms` (`-4.37%`);
  per-function dispatch time deltas include `grouped_mxfp4_mma_wave64`
  `3.459 -> 3.419 s` (-1.2%; no regression after the guard),
  `mistral5.sparse_qk` `2.569 -> 2.373 s` (-7.6%), `gemv_q8_0`
  `0.328 -> 0.267 s` (-18.6%), `gdp.recurrent_register`
  `3.765 -> 3.611 s` (-4.1%), `mma.macro64` `5.641 -> 5.516 s` (-2.2%),
  `attend_selected` `1.082 -> 1.060 s` (-2.0%). These are single-request
  profile captures with clock/thermal variance, not controlled benchmarks.

##### Generated server diagnostic (Round 21 vs Round 20)

Source committed at `fa16b087a0` before the probe. Four-rank `ep4multi10`
booted at 07:49:23-07:49:31 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 07:51:05-07:53:10 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all content
hashes are identical to `r20probe`. This is a single-arm greedy C1
diagnostic on the shared 105 W-capped host, not recipe W1-W5 throughput, and
includes clock/thermal drift (recorded peak Sclk 1319 MHz in `r21final` vs
1404 MHz in `r20probe`; active-sample mean clock ~1018 vs ~1024 MHz).
- W5 cold prompt median `5476.02 -> 5447.93 ms` (`-0.51%`; per-prompt
  `5436.50/5476.02/5521.97 -> 5407.10/5447.93/5500.26`), decode median
  `44.964 -> 44.267 ms/step` (`-1.55%`; `44.672/44.964/45.288 ->
  43.972/44.267/44.626`).
- 17.5k warm-prefix prompt median `34215.58 -> 34009.97 ms` (`-0.60%`),
  warmed decode median `48.002 -> 47.196 ms/step` (`-1.68%`).
- Warmed prompt median `370.31 -> 368.34 ms` (`-0.53%`; per-trial
  `370.31/368.69/378.02 -> 368.09/368.34/374.91`), warmed decode median
  `48.348 -> 47.620 ms/step` (`-1.51%`; `48.087/48.348/48.461 ->
  47.373/47.620/47.731`).
- Earlier adjacent r20/r21 single-arm controls on the same host showed
  several-percent run-to-run drift (`r20c` cold prompt 5857.67 ms vs
  `r20probe` 5476.02 ms), confirming that only the consistent structural
  code changes, bitwise correctness, occupancy restoration, and same-period
  comparisons should be treated as signal.

## Round 22 — Fuse integer DPP row combines in AMDGPU collectives

Date: 2026-12-26

### Native integer DPP reduces and scans

- `loom/py/loom/target/arch/amdgpu/descriptors/alu.py`: extracted the shared
  VOP2 DPP packet builder and added native legacy DPP and RDNA3+ DPP16
  descriptors for integer `v_add_u32` (`V_ADD_NC_U32` on DPP16 targets),
  `v_min_i32`, `v_max_i32`, `v_min_u32`, `v_max_u32`, `v_and_b32`, `v_or_b32`,
  and `v_xor_b32`. `v_mul_lo_u32` has no DPP encoding and keeps the existing
  fallback. `alu_test.py` checks each overlay's instruction, encoding, operand
  fields, DPP immediate, and unordered lane-crossing effect across every core
  descriptor set.
- `loom/py/loom/target/arch/amdgpu/descriptors/sets.py`: added the integer
  legacy DPP overlays to the CDNA core descriptor set and the DPP16 overlays
  to the gfx11 and rdna4 core sets (which also feed gfx115x/rdna4m/other
  derived targets).
- `loom/src/loom/target/arch/amdgpu/lower/collective_combine.c`: integer
  combine rows now carry legacy/DPP16 descriptor references for addi, minsi,
  maxsi, minui, maxui, andi, ori, and xori; muli keeps `NONE` and falls back to
  move-plus-multiply. The existing row-reduction/scan planner already prefers
  a fused combine when the descriptor set provides one, so integer row trees
  now emit one `v_*_dpp` packet per stage instead of `v_mov_b32_dpp` plus a
  separate ALU instruction.
- Updated affected source-low goldens: `scan_dpp`,
  `subgroup_collective`, `subgroup_collective_cdna3`,
  `subgroup_collective_gfx12`, `subgroup_reduce_integer_wave64`,
  `workgroup_reduce_tree_cdna3`, `workgroup_reduce_tree_gfx11`,
  `workgroup_reduce_tree_gfx12`, `workgroup_scan_wave64`, and
  `workgroup_storage_bank_layout`. The `workgroup_reduce_tree` CHECK fixtures
  now expect fused integer DPP ops for the leader results.

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu/descriptors:descriptors_test` PASS and
  `//loom/py/loom/target/arch/amdgpu/...` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test` plus the AMDGPU Python tests PASS
  (1365 passed, 4 skipped).
- Hardware differential `/tmp/dpp_int_check.loom` (`workgroup_size=64`,
  `vector<4xi32>`, four randomized trials, `--scenario-correctness=true` on
  gfx908): bitwise PASS against scalar oracles for `addi`, `muli`, `minsi`,
  `maxsi`, `minui`, `maxui`, `andi`, `ori`, `xori`, forward
  inclusive/exclusive scans, and reverse inclusive scan. Disassembly of the
  actual kernel contains 16 each of `v_min_i32_dpp`, `v_max_i32_dpp`,
  `v_min_u32_dpp`, `v_max_u32_dpp`, `v_and_b32_dpp`, `v_or_b32_dpp`, 64
  `v_add_u32_dpp`, and 32 `v_xor_b32_dpp`; only the unsupported `muli`
  fallback retains 16 `v_mov_b32_dpp` instructions.
- Standalone model-root instruction counts (gfx908, old vs new):
  `qwen38_greedy_argmax_partial_rows_f32` 427 -> 419 (-8, `v_mov_b32_dpp`
  8 -> 0, 8 `v_max_f32_dpp` + 8 `v_min_i32_dpp`);
  `qwen38_greedy_argmax_reduce_rows_f32` 97 -> 93 (-4, `v_mov_b32_dpp`
  4 -> 0); `llm.experts.group64_pack_filtered` 167 -> 163 (-4, 4
  `v_or_b32_dpp`); `llm.experts.group64_counts_filtered` 284 -> 280 (-4, 4
  `v_add_u32_dpp`); `llm.routing.wide_singleton_logits`,
  `mistral5.sparse_qk`, and `mistral5.attend_selected` unchanged. VGPR/SGPR
  counts were unchanged on all compared roots.
- Served ELF structural comparison from profiler captures (`/tmp/served_elfs`
  vs `/tmp/served_elfs_r22`): the exercised
  `probability_topk_wide_triple` variant dropped 1219 -> 1198 instructions
  with all 21 `v_mov_b32_dpp` + `v_min_i32_e32` pairs replaced by 21
  `v_min_i32_dpp`; exercised `mistral5.index_select` variants dropped 8
  instructions each (1277 -> 1269, 1444 -> 1436) with 8
  `v_add_u32_dpp`/variant and `v_mov_b32_dpp` 8 -> 0; exercised
  `group64_counts_filtered` and `group64_pack_filtered` variants likewise
  replaced their 4 move+integer pairs with fused DPP packets.

##### Generated server diagnostic (Round 22 vs Round 21)

Source committed at `ceb69a7107` before the probe. Four-rank `ep4multi10`
booted at 08:28:10-08:28:18 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 08:29:56-08:32:01 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold/warmed
content hashes are identical to `r21final`/`r20probe`. This is a single-arm
greedy C1 diagnostic on the shared 105 W-capped host, not recipe W1-W5
throughput, and includes clock/thermal drift (recorded peak Sclk 1363 MHz in
`r22final` vs 1319 MHz in `r21final`; active-sample mean clock ~1019 vs ~1018
MHz). Whole-model probe movement is within drift:
- W5 cold prompt median `5447.93 -> 5447.15 ms` (`-0.01%`; per-prompt
  `5407.10/5447.93/5500.26 -> 5405.75/5447.15/5498.35`), decode median
  `44.2667 -> 44.2860 ms/step` (`+0.04%`; `43.9716/44.2667/44.6263 ->
  43.9551/44.2860/44.6134`).
- 17.5k warm-prefix prompt median `34009.97 -> 33996.52 ms` (`-0.04%`),
  warmed decode median `47.1963 -> 47.2083 ms/step` (`+0.03%`).
- Warmed prompt median `368.34 -> 368.88 ms` (`+0.15%`; per-trial
  `368.09/368.34/374.91 -> 367.27/368.88/374.01`), warmed decode median
  `47.6201 -> 47.6375 ms/step` (`+0.04%`; `47.3731/47.6201/47.7309 ->
  47.3640/47.6375/47.7483`).
- The structural codegen reduction is confirmed in the served kernels and
  source-low tests; the whole-model greedy probe does not resolve the smaller
  subsystem saving above host/clock noise. A separate `/tmp/prof_r22final_3k`
  capture was used only to extract the compiled served ELFs, not for timing
  comparison.

## Round 23 — Preserve scalar operands in AMDGPU index scales

Date: 2026-12-26

### Mixed-bank `index.scale` rules keep uniform strides in SGPRs

- `loom/py/loom/target/arch/amdgpu/contracts/integer.py`: the VGPR-result
  `index.scale` rule materialized both `index` and `stride` with the vector
  address materializer, so a subgroup-uniform stride such as `row_bytes` was
  copied into a VGPR with `v_mov_b32_copy` before `v_mul_lo_u32`. The generic
  VGPR rule now materializes the LHS `index` with
  `ADDRESS_REGISTER_MATERIALIZER` (SRC0 accepts either bank and already holds
  a VGPR unchanged), and a new commutative mixed-bank rule puts a scalar
  `stride` directly in SRC0 while materializing the `index` in SRC1. Scalar
  constant strides now stay in scalar moves instead of materializing VGPR
  immediate moves where the scalar rule applies.
- `loom/src/loom/target/arch/amdgpu/test/source_low/index.loom-test`: added
  `index_scale_uniform_stride_lane_global_b32`, whose emitted low IR keeps the
  uniform stride in `s_lshl_b32` and emits `v_mul_lo_u32 %stride, %lane` with
  no copy. Updated source-low goldens for `atomic_addressing`, `index`,
  `memory_mixed_wide_offsets`, `ml_attention`, `packed_payload_offsets`, and
  `packed_q8_dequant_dot` (resulting from the selected ruling/binding order
  and scalar-move changes).

Targeted verification:
- `//loom/py/loom/target/arch/amdgpu/...` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test` plus the AMDGPU Python tests PASS
  (1365 passed, 4 skipped).
- Standalone model-root instruction counts (gfx908, Round 22 vs Round 23,
  20 roots): total `-13` instructions. `llm.portable.head_logits_rows`
  `5270 -> 5262` (`-8`, `v_mov_b32` `766 -> 754`, `s_mov_b32` `19 -> 23`),
  `llm.embedding.ordinary_f32_kernel` `1811 -> 1808` (`-3`, `v_mov_b32`
  `94 -> 91`), `mistral5.sparse_qk` `683 -> 682` (`-1`), and
  `mistral5.attend_selected` `1013 -> 1012` (`-1`). The other 16 roots
  (`rows_*`, `gemv_*`, `packed_singleton_gemv`,
  `scaled_projection_q4k`, `allreduce_large`, integer argmax/group64/wide
  routing roots) were unchanged, and VGPR/SGPR counts were unchanged on the
  changed roots.
- Served ELF structural comparison (`/tmp/served_elfs_r22` vs
  `/tmp/served_elfs_r23`): three served symbols changed and all others were
  byte-identical. `llm.portable.experts.grouped_mxfp4_mma_wave64` variants
  `2338 -> 2336` and `2333 -> 2331` (`-2` instructions each),
  `llm.portable.gemv_q8_0` `1344 -> 1343` (`-1`), and
  `llm.portable.mma.macro32` `576 -> 574` (`-2`). These are the served
  kernels that carried the remaining scalar-stride copies.

##### Generated server diagnostic (Round 23 vs Round 22)

Source committed at `38c7b1a7e4` before the probe. Four-rank `ep4multi10`
booted at 08:41:52-08:42:00 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 08:43:20-08:45:25 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold/warmed
content hashes are identical to `r22final`/`r21final`/`r20probe`. This is a
single-arm greedy C1 diagnostic on the shared 105 W-capped host, not recipe
W1-W5 throughput, with clock/thermal drift (recorded peak Sclk 1235 MHz in
`r23final` vs 1363 MHz in `r22final`; active-sample mean clock ~1017 vs ~1019
MHz).
- W5 cold prompt median `5447.15 -> 5461.22 ms` (`+0.26%`; per-prompt
  `5405.75/5447.15/5498.35 -> 5423.42/5461.22/5516.56`), decode median
  `44.2860 -> 44.3031 ms/step` (`+0.04%`; `43.9551/44.2860/44.6134 ->
  43.9997/44.3031/44.6689`).
- 17.5k warm-prefix prompt median `33996.52 -> 34140.38 ms` (`+0.42%`),
  warmed decode median `47.2083 -> 47.1605 ms/step` (`-0.10%`).
- Warmed prompt median `368.88 -> 368.49 ms` (`-0.11%`; per-trial
  `367.27/368.88/374.01 -> 368.49/368.03/374.53`), warmed decode median
  `47.6375 -> 47.7037 ms/step` (`+0.14%`; `47.3640/47.6375/47.7483 ->
  47.4403/47.7037/47.8636`).
- The small served-kernel instruction reductions are confirmed structurally;
  the whole-model greedy probe remains flat within host/clock variance, and
  bitwise-identical content across all prompts confirms the mixed-bank multiply
  reordering is correct end to end. `/tmp/prof_r23final_3k` was used only for
  served ELF extraction, not timing comparison.

## Round 24 — Bound automatic unroll by vector register footprint

Date: 2026-12-26

### Static vector-pressure admission for automatic loop unrolling

- `loom/src/loom/transforms/scf/scf_unroll_tile.{h,c}`: added a static
  per-iteration vector register footprint estimate to the recurrence and linear
  body eligibility analyses. Static vector result types contribute
  `ceil(element_lanes * element_bits / 32)` 32-bit register units; loop-carried
  block arguments start live, body-local results enter at their definition and
  leave at their last reference (including terminator yields), and outer vector
  captures are counted once as loop invariants. Scalars contribute zero units.
- `loom/src/loom/transforms/scf/scf_unroll.c`: automatic scheduling rejects a
  candidate when `peak_units * auto_factor + invariant_units > 256` 32-bit
  vector units. Explicit unroll policies are untouched, scalar/narrow-vector
  loops remain eligible, and wide-vector recurrence loops such as the
  auto-pipelined Q8/Q4 GEMV reductions and MXFP4 grouped packet reductions keep
  their compact body instead of expanding into four interleaved vector copies.
- `loom/src/loom/transforms/scf/test/scf_unroll_auto.loom-test`: added a
  wide-vector carried loop case that remains structured under `auto-factor=4`
  and a narrow `vector<4xf32>` carrying loop that still strip-mines with the
  recurrence schedule.

Targeted verification:
- `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1365 passed, 4 skipped).
- Standalone gemv hardware fixture `/tmp/gemv_bench.loom` (`--root=@gemv_q8_0_bench`,
  gfx908): VGPR `213 -> 127`, SGPR `41 -> 22`, instructions `1318 -> 664`
  (`-49.6%`); `loom-benchmark` dispatch-complete p50 `95.40 -> 86.50 us`
  (`-9.3%`), mean `96.80 -> 87.14 us` (`-10.0%`).
- Served ELF captures (`/tmp/served_elfs_r23` vs `/tmp/served_elfs_r24`,
  extracted from profiler captures; 116 unique code objects across 392
  rank files): all 113 unaffected code objects remained byte-identical.
  `llm.portable.gemv_q8_0` `1343 -> 647` instructions (`-51.8%`), VGPR
  `214 -> 127`, SGPR `26 -> 18`, code-object size `13288 -> 9192` bytes.
  `llm.portable.experts.grouped_mxfp4_mma_wave64` variants changed from
  `2336/2331` to `1364/1359` instructions (`-41.6%`) with VGPR `100 -> 86`
  and code-object size `21528 -> 13336` bytes.

##### Generated server diagnostic (Round 24 vs Round 23)

Source committed at `8a854d74e6` before the probe. Four-rank `ep4multi10`
booted at 09:27:44-09:27:52 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 09:29:18-09:31:17 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes are identical to `r23final`/`r22final`/`r21final`.
This is a single-arm greedy C1 diagnostic on the shared 105 W-capped host, not
recipe W1-W5 throughput, and includes clock/thermal drift.
- W5 cold decode median `44.3031 -> 40.9387 ms/step` (`-7.6%`; per-trial
  `43.9997/44.3031/44.6689 -> 40.3808/41.8095/40.9387`), cold prompt median
  `5461.22 -> 5444.05 ms` (`-0.3%`).
- 17.5k warm-prefix decode median `47.1605 -> 43.5346 ms/step` (`-7.7%`),
  prompt median `34140.38 -> 33933.06 ms` (`-0.6%`).
- Warmed decode median `47.7037 -> 43.8346 ms/step` (`-8.1%`; per-trial
  `47.4403/47.7037/47.8636 -> 43.5917/43.8346/43.9207`), warmed prompt median
  `368.49 -> 375.01 ms` (`+1.8%`, within run drift).
- A 16-token diagnostic profile capture with the same source
  (`/tmp/prof_r24final_3k`) showed `llm.portable.gemv_q8_0` normal per-rank
  dispatch totals falling from `42.49-46.10 ms` to `32.86-34.79 ms` over the
  same 877 samples; `grouped_mxfp4_mma_wave64` normal totals stayed near the
  prior `27-30 ms` plus `12-13 ms` decode variant (two isolated 55 ms
  outliers in rank sessions 1 and 3 are capture noise, not code-path signal).

## Round 25 — Fold power-of-two scaled index shifts

Date: 2026-12-26

### Scaled-coordinate right-shift canonicalization

- `loom/src/loom/ops/index/canonicalize.c`: added a `index.shrui`
  canonicalization for power-of-two scaled coordinates. When the shifted value
  is proven non-negative in the unsigned target carrier and its producer is
  `index.madd(x, 2^s, d)` or a scaled multiply/shift with `0 <= d < 2^s` and
  `s <= k`, `(x * 2^s + d) >> k` folds to `x >> (k - s)` (or `x` when equal).
  This removes the redundant high/block address chain produced by Q8_0 GEMV and
  head-logits dequant loops: `block = ((block_index * 32 + 16) >> 5)` becomes
  `block_index`, allowing the second weight payload address to CSE with the
  first.
- `loom/src/loom/ops/index/test/fold.loom-test`: added five cases covering full
  and partial scaled shifts, explicit multiply scaling, bounded non-constant
  addends below the scale, large addends that change the quotient, and unknown
  ranges that must stay conservative.

Targeted verification:
- `//loom/src/loom/ops/index/test:fold` PASS and
  `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1365 passed, 4 skipped).
- Standalone model-root instruction counts (gfx908, Round 24 baseline vs
  Round 25): `llm.portable.head_logits_rows` `2988 -> 2965` (-23),
  `llm.portable.gemv_q8_0` `664 -> 652` (-12); `rows_q8_0`, `rows_q5_k`,
  `packed_singleton_gemv`, `scaled_projection_q4k`, and `gemv_q4_0` were
  unchanged.
- Interleaved single-GPU `/tmp/gemv_bench.loom` A/B runs (3 alternating
  pairs, dispatch-complete mean): Round 24 `89.04 us` average vs Round 25
  `86.35 us` average (`-3.0%`).

##### Generated server diagnostic (Round 25 vs Round 24)

Source committed at `55d28871d0` before the probe. Four-rank `ep4multi10`
booted at 09:53:08-09:53:16 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 09:56:03-09:58:05 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes are identical to `r24final`/`r23final`.
Clock samples in this capture peaked at 1189 MHz (mean ~940 MHz) versus
1404 MHz (mean ~970 MHz) in `r24final`, so the single-arm whole-model probe is
clock-confounded and does not resolve the smaller canonicalization saving:
cold prompt median `5444.05 -> 5676.97 ms`, warm-prefix prompt
`33933.06 -> 35258.27 ms`, warmed prompt `375.01 -> 375.90 ms`; decode medians
`40.9387 -> 41.8713`, `43.5346 -> 44.7044`, and
`43.8346 -> 44.8504 ms/step`. The structural instruction reduction and
controlled fixture A/B are the Round 25 evidence; bitwise identity across all
prompts confirms the shift fold preserves results.

## Round 26 — Pad bank-conflicting workgroup vector groups

Date: 2026-12-26

### Aligned group padding for 128-bit workgroup vector reads

- `loom/src/loom/transforms/view/workgroup_vector_layout.{h,c}`: added the
  `workgroup-vector-layout` function pass for AMDGPU workgroup scratch
  allocations shared by rank-2 linear views and a rank-3 grouped vector view.
  When the grouped view has a dense 32-element innermost group, its group
  dimension is the width shifted right by five, and accesses are scalar
  `view.load`/`view.store` on the linear views plus 32-lane `vector.load` or
  `vector.store` starting at the group origin of the grouped view, the pass
  rewrites every view to a dense `[outer][groups][36]` shape. Linear scalar
  indices are rewritten as `[outer_index, k >> 5, k & 31]`; the extra four
  32-bit elements (16 bytes) per group preserve 16-byte alignment and rotate
  the starting bank by four banks per group so 128-bit LDS reads avoid the
  bank-period collision. The workgroup allocation byte length is widened to
  the padded footprint. Other view ranks, non-zero view offsets, non-32-lane
  vectors, non-origin vector accesses, and mismatched width/group expressions
  are rejected.
- `loom/src/loom/transforms/view/test/workgroup_vector_layout.loom-test`:
  added positive padding coverage plus negative cases for a wrong width shift,
  a narrow vector read, and a non-zero linear view byte offset.
- `loom/src/loom/target/pipeline.c`: runs `workgroup-vector-layout` after
  `workgroup-rhs-layout` during source preparation before legalization and
  view linearization. Registered in the builtin pass registry.

Targeted verification:
- `//loom/src/loom/transforms/view/test:test` and
  `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1366 passed, 4 skipped).
- Standalone `/tmp/topk_bench.loom` (gfx908; `topk_bench_kernel` with width
  3072, experts 512, topk 10):
  - tiles 11: Round 25 baseline p50 `1006.9/1018.3/1022.5 us` (three runs)
    -> Round 26 `522.2/517.9 us` (two runs), ~`-49%`.
  - 512-token tiles 171 fixture: p50 `2166.0` -> `1042.9 us` (`-51.8%`),
    mean `2162.6` -> `1036.8 us`; correctness PASS.
  - Direct fixture ablation replacing the grouped-view LDS `vector.load` with
    a splatted scalar dropped p50 `1011` -> `508 us`, confirming LDS bank
    service was the dominant cost; replacing the global `w` load left runtime
    unchanged (`1043 us`).
  - ELF metadata: `.group_segment_fixed_size` rose `55776 -> 61920` bytes
    (still under the 65536-byte target limit), VGPR `80 -> 76`, code size
    `2368 -> 2541` instructions; the padded view trades extra address
    arithmetic for conflict-free 128-bit LDS service.

##### Generated server diagnostic (Round 26 vs Round 24/25)

Source committed at `21ca636441` before the probe. Four-rank `ep4multi10`
booted at 10:20:54-10:21:02 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 10:22:23-10:24:20 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes are identical to `r25final`/`r24final`.
- W5 cold prompt median: `5444.05` (r24) / `5676.97` (r25) ->
  `5248.76 ms` (r26; trials `5216.05/5248.76/5291.72`), `-3.6%` vs r24 and
  `-7.5%` vs r25.
- 17.5k warm-prefix prompt median: `33933.06` (r24) / `35258.27` (r25) ->
  `32811.75 ms`, `-3.3%` vs r24 and `-6.9%` vs r25.
- Warmed prompt median: `375.01` (r24) / `375.90` (r25) ->
  `352.62 ms` (trials `351.77/352.62/357.46`), `-6.0%` vs r24.
- Decode medians stayed flat within clock/drift, as expected for an
  allocation-local layout pass: W5 cold `40.9387 -> 40.6081 ms/step`,
  warm-prefix `43.5346 -> 43.4414`, warmed `43.8346 -> 43.8596`.
- Clock samples averaged ~956 MHz (peak 1189) vs r24 ~970 MHz (peak 1404), so
  the prompt improvement occurred despite slightly lower average clock.

## Round 27 — Gate automatic loop pipelining by vector pressure

Date: 2026-12-26

### Static vector-footprint admission for automatic read-ahead

- `loom/src/loom/transforms/scf/scf_pipeline.c`: automatic `pipeline-scf-for`
  candidate resolution now estimates the static 32-bit vector register
  footprint of each same-block body using the existing recurrence/linear body
  eligibility and pressure estimator. Candidates whose peak body vector state
  reaches 64 register units are left intact instead of being read-ahead
  pipelined. The limit is one quarter of the 256-VGPR budget, leaving headroom
  for queued producer values without forcing lower occupancy; explicit pipeline
  policies are unaffected.
- `loom/src/loom/transforms/scf/BUILD.bazel`: added the direct dependency on
  `:scf_unroll_tile` for the shared pressure estimator.
- `loom/src/loom/transforms/scf/test/scf_pipeline_auto.loom-test`: added a
  low-pressure `vector<4>` carried recurrence that still pipelines and a
  high-pressure `vector<16>` triple-carried recurrence that stays compact.

Targeted verification:
- `//loom/src/loom/transforms/scf/test:scf_pipeline_auto` PASS and
  `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1366 passed, 4 skipped).
- Served ELF structural comparison (profiler captures `/tmp/prof_r26base`
  vs `/tmp/prof_pipegate2`, 116 unique code objects each): only two symbols
  changed. `llm.portable.gemv_q8_0` shrank from `628` to `246` instructions
  (`-60.8%`), VGPR `127 -> 83`, SGPR `18 -> 16`; both
  `grouped_mxfp4_mma_wave64` hashes changed with metadata unchanged (code
  object size 13336, VGPR86, SGPR42, LDS14848). The other 114 unique objects
  were byte-identical.
- Per-dispatch profile averages: `gemv_q8_0` `38.2 -> 35.6 us` (`-6.9%`;
  four-rank averages `37.53/37.64/38.30/39.29 -> 33.39/34.20/36.94/37.75 us`);
  grouped decode/profile was neutral to slightly faster. Controlled
  `/tmp/group_model_like.loom` `@timing_grp_active64` fixture p50: baseline
  `104.90/104.57 us` -> gated `101.90/103.45 us` (unchecked timing fixture).

##### Generated server diagnostic (Round 27 vs Round 26)

Source committed at `91bdfa2c53` before the probe. Four-rank `ep4multi10`
booted at 10:51:19-10:51:26 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 10:53:40-10:55:39 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes are identical to `r26final`.
- W5 cold decode median `40.6081 -> 40.1376 ms/step` (`-1.2%`; trials
  `39.8428/40.1376/40.3711`), warm-prefix decode `43.4414 -> 42.8724`
  (`-1.3%`), warmed decode `43.8596 -> 43.0899 ms/step` (`-1.8%`; trials
  `42.8824/43.0899/43.1670`).
- Prompt medians moved with run clock: cold `5248.76 -> 5501.80 ms`,
  warm-prefix `32811.75 -> 34467.57 ms`, warmed `352.62 -> 366.41 ms`.
  Average sampled clock was ~929 MHz (median 962, peak 1363) vs r26 ~956 MHz
  (median 1029, peak 1189), so the single-arm prompt drift is not attributable
  to this gate; the decode improvement is consistent with the gemv structural
  shrinkage and profile dispatch averages.

## Round 28 — Apply residency tightening with live budget descriptors

Date: 2026-12-26

### Budget lifetime fix in low frame tightening

- `loom/src/loom/codegen/low/frame.c`: `loom_low_emission_frame_try_residency_tightening` previously allocated its `loom_low_allocation_budget_t` array from `scratch_arena` and then reset that arena before building the trial frame. The trial scheduler and allocation then consumed freed/reused memory as budget descriptors, so tightening was rejected or failed before reaching allocation. The helper now receives the frame arena and allocates the budget descriptors there, keeping them valid for the entire trial lifetime. The existing next-better residency plan now actually constrains the trial schedule and allocation without changing acceptance rules.
- `loom/src/loom/codegen/low/frame_test.cc`: added `ResidencyTighteningAppliesBudgetedSchedule`, which builds a low function with five live i32 units against a next-better tier budget of four and asserts the accepted frame stays within four units with zero spills and one tightening acceptance.

Targeted verification:
- `//loom/src/loom/codegen/low:frame_test` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1366 passed, 4 skipped).
- Standalone `/tmp/gemv_bench.loom` (gfx908; production `gemv_q8_0`, K=3072, N=3072,
  10 MB q8_0 weights) compile report after the fix: VGPR `83 -> 60`,
  resident subgroups per SIMD `3 -> 4`, occupancy `30% -> 40%`, zero spills,
  zero extra packet moves; tightening attempt `1`, accept `1`. Device-profiled
  standalone runs: `/tmp/gemv_bench.loom` mean `36.56 -> 35.60 us` (`-2.6%`),
  `/tmp/gemv_big.loom` (K=3072, N=12288) mean `114.24 -> 107.84 us` (`-5.6%`).

##### Generated server diagnostic (Round 28 vs Round 27)

Source committed at `3fc1339e2e` before the probe. Four-rank `ep4multi10`
booted at 11:33:07-11:33:15 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 11:34:47-11:36:42 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes are identical to `r27final`.
- Short-warmup median predicted time `252.39 -> 247.60 ms` (`-1.9%`), TTFT
  `156.3 -> 154.1 ms`.
- W5 cold decode median `40.14 -> 39.29 ms/step` (`-2.1%`; trials
  `39.09/39.29/39.56`), cold prompt median `5501.80 -> 5250.14 ms` (`-4.6%`).
- 17.5k warm-prefix median predicted time `128.62 -> 125.86 ms` (`-2.1%`),
  prompt median `34467.57 -> 32724.57 ms` (`-5.1%`), decode median
  `42.87 -> 41.95 ms/step` (`-2.1%`).
- Warmed decode median `43.09 -> 42.40 ms/step` (`-1.6%`; trials
  `42.15/42.40/42.49`), warmed prompt median `366.41 -> 351.92 ms` (`-4.0%`).
- Clock observations were comparable/slightly higher on the fixed run
  (peak 1363 -> 1404 MHz), so the cross-metric improvement is not a clock
  artifact.

## Round 29 — Stage replicated subgroup row loads in workgroup memory

Date: 2026-12-26

### Workgroup LDS row staging for repeated subgroup vector loads

- `loom/src/loom/transforms/view/workgroup_load_staging.{h,c}`: added the
  `workgroup-load-staging` function pass for static multi-subgroup workgroups
  (`y = z = 1`, `x > subgroup_size`) that repeatedly load the same rank-3
  `[outer][blocks][32]xf32` row through `vector<16xf32>` accesses at static
  columns `0` and `16`. When the outer row selector is workgroup-uniform and
  the source buffer is read-only, the pass cooperatively copies the row's
  blocks once into padded workgroup `[128][36]xf32` storage (18432 bytes,
  36-element stride to rotate bank service) with `vector<4xf32>` transfers,
  inserts a workgroup barrier, and rewrites each matching load into a guard
  between the staged LDS vector load and the original global load. Supports
  dynamic and static outer and block dimensions, materializes simple address
  expressions, resolves variadic `buffer.assume.alignment`/`noalias`
  result-index operands used by runtime-specialized kernels, and verifies
  source read-onlyness through write-effect traits and alias-root traversal.
  Rejects single-subgroup workgroups, written source buffers, subgroup-varying
  rows, and partial half-block access patterns.
- `loom/src/loom/transforms/view/test/workgroup_load_staging.loom-test`: added
  seven golden cases: shared-row, guarded-row, and static block-extent staging
  positives, plus single-subgroup, written-source, subgroup-row, and
  partial-block negatives.
- Registered the pass in `loom/src/loom/pass/builtin_registry.c`, linked it in
  `loom/src/loom/pass/BUILD.bazel` and
  `loom/src/loom/transforms/view/BUILD.bazel`, and ran it after
  `workgroup-vector-layout` in `loom/src/loom/target/pipeline.c`.

Targeted verification:
- `//loom/src/loom/transforms/view/test:test` PASS and
  `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1367 passed, 4 skipped).
- Served ELF structural comparison (`/tmp/prof_r29profile`, extracted
  `/tmp/elf_r29`): only `llm.portable.gemv_q8_0` and both
  `llm.portable.head_logits_rows` variants changed. `gemv_q8_0` VGPR `60 -> 79`,
  SGPR `16`, LDS `0 -> 18432`, instructions `244 -> 286`; the
  `head_logits_rows` variants moved VGPR `60/61 -> 83`, LDS `0 -> 18432`,
  instructions `230/238 -> 262/271`.
- Standalone `/tmp/gemv_bench.loom` (gfx908, K=3072, N=3072) device-profiled
  mean `27.2-27.68 us` versus Round 28 unstaged `35.6 us` (`-23%`), with
  compile report VGPR `79`, SGPR `22`, LDS `18432`, occupancy `30%`,
  resident `3` subgroups, instructions `303`; tightening attempt and accept
  both recorded as `1`. The narrower LDS/GPR footprint needed to restore
  occupancy remains a follow-up, and the wide-width `gemv_q8_0` launch
  (`width = 12288`, 384 blocks) still allocates the staged buffer despite
  falling back to the global-load branch.

##### Generated server diagnostic (Round 29 vs Round 28)

Source committed at `623bf2a01e` before the probe. Four-rank `ep4multi10`
booted at 12:42:47-12:42:56 UTC (`models=4 kernels=712 compile_errors=0
compile_warnings=0`); probe ran 12:45:01-12:46:52 UTC. Known-answer request
correct and identical on all ranks (sha `d085963076de7bb2`), and all cold and
warmed content hashes match `rtight` (`e656b63b6b8a`/`da8879d822c0`/
`60845e21e4be`, `854881cb0aca`, `dcb3a2bb5b42`/`32e24577fbd1`/
`807a44667ce3`).
- W5 cold decode median `39.288 -> 34.860 ms/step` (`-11.3%`; trials
  `34.645/34.860/35.049`), warm-prefix decode `41.952 -> 37.931` (`-9.6%`),
  warmed decode `42.398 -> 37.567 ms/step` (`-11.4%`; trials
  `37.412/37.567/37.605`), and short-warmup predicted time `247.77 -> 216.62
  ms` (`-12.6%`).
- Prompt medians moved higher in this capture: cold `5250.14 -> 5637.41 ms`,
  warm-prefix `32724.57 -> 35162.34 ms`, warmed `351.92 -> 369.51 ms`.
  Average sampled clock was lower (~909 MHz vs ~961 MHz; peak 1404 MHz in
  both), so the prompt regression is not fully explained and remains under
  investigation; decode gains are large and consistent across trials.

## Round 30 — Exact launch-argument facts and per-class constant specialization

Date: 2026-12-26

### Staging guard, exact scalar constant materialization, and class splitting

- `loom/src/loom/transforms/view/workgroup_load_staging.c`: the cooperative
  copy loop is now guarded by the active staged-load predicate (`fits &&
  row_valid`) rather than only `row_valid`. Wide rows that exceed the LDS
  staging capacity skip the copy entirely instead of filling and discarding
  the first stage rows.
- `loom/src/loom/transforms/kernel/kernel_class_materializer.c`: exact
  materializable scalar launch-argument facts are materialized as body
  constants in the kernel entry block before type-dependent uses are
  considered; dependent type uses keep their argument identity. Caller range
  and divisor refinements remain exported as signature predicates.
- `loom/src/loom/transforms/kernel/kernel_class_collection.{h,c}` and
  `loom/src/loom/transforms/kernel/kernel_request_producer.c`: added bounded
  class refinement on exact scalar launch arguments (`specialize_exact_arguments`,
  enabled for published kernels with no staged specialization prefix).
  Candidate dimensions require exact materializable scalar facts at every
  site, ignore values that participate in dependent type uses, cap each
  argument at 16 distinct values, and greedily add low-cardinality selectors up
  to 64 classes or the shared class limit. Sites are grouped by exact value
  tuples so every class materializes its own constants without changing the
  kernel ABI.
- `loom/src/loom/transforms/scf/scf_unroll.c`: automatic unrolling skips a
  loop when its body contains an `index.assume` upper bound on the induction
  value that is tighter than the largest unrolled tail offset. Otherwise
  small exact loop bounds could clone contradictory tail assumptions and
  prevent later memory-footprint proofs.
- Tests: added `SplitsExactScalarArgumentsIntoConstantSpecializations` in
  `loom/src/loom/transforms/kernel/kernel_class_materializer_test.cc`, added
  `auto_skips_small_exact_induction_assume` to
  `loom/src/loom/transforms/scf/test/scf_unroll_auto.loom-test`, strengthened
  the exact-fact materialization assertion in
  `PublishesOnlyFactsSharedByEveryClassMember`, and updated the
  `class_publication.loom-test` and `class_shapes.loom-test` publication
  fixtures for the added exact-value classes.

Targeted verification:
- `//loom/src/loom/transforms/kernel:kernel_class_materializer_test`,
  `//loom/src/loom/transforms/kernel:kernel_request_producer_test`,
  `//loom/src/loom/transforms/kernel/test:class_publication`,
  `//loom/src/loom/transforms/kernel/test:class_shapes`, and
  `//loom/src/loom/transforms/scf/test:scf_unroll_auto` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  PASS (1367 passed, 4 skipped).
- Served profile capture (`/tmp/prof_r30g.ireeprof`,
  `/tmp/prof_r30g.dispatch.jsonl`) shows the mode-specialized
  `llm.mistral5.wide_row` variants shrinking from VGPR `32` to `20-28` and
  running `17.7 -> 11.5 us` in prefill and `18.9 -> 13.3 us` in decode
  (`-35%` / `-30%`). Other changed sets: `llm.portable.gemv_q8_0` now has six
  variants (including VGPR `44`/`60`, LDS `0`, plus three staged VGPR `83` /
  LDS `18432` variants), `llm.portable.experts.grouped_mxfp4_mma_wave64` has
  four variants (VGPR `85`), `llm.mistral5.gdp.convolution_tiled` has six
  variants (VGPR `18`/`21`, SGPR `28`), and `llm.experts.prepare_half_large`
  has four variants. Macro32, head-logits, topk, gdp recurrent/output, gather
  and collective kernels kept their previous resource shapes.

##### Generated server diagnostic (Round 30 vs Round 29 and Round 28)

Source committed at `8e562561be` before the probe (with preceding Round 30
commits `d64e462ca3` and `118574e551`). Four-rank `ep4multi10` booted at
14:08:33-14:08:52 UTC (`models=4 kernels=1416 compile_errors=0
compile_warnings=0`, 54 s including cold compile; probe ran 14:10:17-14:12:04
UTC). Known-answer request correct and identical on all ranks (sha
`d085963076de7bb2`), and all cold and warmed content hashes match
`rtight`/`r29final`.
- W5 cold decode median `34.860 -> 33.517 ms/step` (`-3.9%`; trials
  `33.348/33.517/33.751`), warm-prefix decode `37.931 -> 36.341` (`-4.2%`),
  warmed decode `37.567 -> 36.349 ms/step` (`-3.2%`; trials
  `36.171/36.349/36.447`), and short-warmup predicted time `216.75 -> 207.63
  ms` (`-4.2%`). Relative to Round 28 `rtight`, decode is `-14.7%` cold
  (`39.288 -> 33.517 ms/step`).
- Prompt medians recovered from the Round 29 capture: cold `5637.41 ->
  5297.54 ms` (`-6.0%`), warm-prefix `35162.34 -> 33125.23 ms` (`-5.8%`),
  warmed `369.51 -> 365.55 ms` (`-1.1%`). Relative to `rtight`, prompt is
  within `+0.9%` cold / `+1.2%` warm-prefix / `+3.9%` warmed while decode is
  `14.7%` faster. Sampled clocks averaged ~973 MHz (median 962, peak 1319)
  versus ~953 MHz (peak 1404) in `r29final` and ~1003 MHz (peak 1404) in
  `rtight`.
- Tradeoff: boot-time compiled kernel count doubled (`712 -> 1416` across the
  four ranks) and boot wall time increased to ~19 s; per-symbol exact-value
  classes remain bounded by the existing shared class limit.

## Round 31 — Fold zero-initialized workgroup fragment accumulators

Date: 2026-12-26

### Workgroup fragment-init folding and lifetime-enabling barrier

- Added the `workgroup-fragment-init` function pass in
  `loom/src/loom/transforms/view/workgroup_fragment_init.{h,c}` and registered
  it after `workgroup-load-staging` in
  `loom/src/loom/target/pipeline.c` (`source_preparation_before_legalize`).
- The pass finds `vector.fragment.load<init>` operations whose dense rank-2
  workgroup view has an immediately preceding constant-zero fill. It proves
  coverage per workgroup invocation over the static view with a bounded
  concrete evaluator for index, work-item, subgroup, and loop expressions:
  - straight-line `vector.store` fills are checked over all workgroup threads
    and vector lanes;
  - `scf.for` scalar fills are checked over all lanes and induction values;
  - coverage is separated by the view byte offset so subgroup-partitioned
    views each prove full coverage.
- A covered init load is replaced by `vector.splatf 0.0` plus
  `vector.fragment<init>` with the same dense shape operands. Additional zero
  init fragments in the same function use a distinct runtime uniform zero
  (`sitofp(workgroup.id + k) - itself`) so two live accumulators never alias
  one low-level CDNA1 AGPR carrier, which the target cannot copy directly
  (`v_accvgpr_mov_b32` is absent on gfx908).
- A safe constant-zero clear is erased after folding its init reads when every
  later read is proven overwritten:
  - a full-tile `vector.fragment.store<result>` after a barrier;
  - or a following loop iteration that overwrites the full view uniformly
    across each subgroup before a workgroup barrier and before any target read.
  Divergent conditions in the overwrite loop are rejected by checking
  subgroup-uniform condition values.
- For the loop-overwrite case the pass inserts a workgroup barrier directly
  before the loop when that lifetime separation is needed, allowing the
  workgroup allocation layout pass to pack the result tile with a dead staged
  tile rather than keeping three separate buffers alive.
- Tests: added `workgroup_fragment_init.loom-test` covering complete scalar
  clear folding (init read replaced, clear/barrier removed) and rejection of a
  half-view clear. Broad
  `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test //loom/py/loom/target/arch/amdgpu/...`
  suite passes (1368 passed, 4 skipped).

Served verification:
- Rebuilt `loom-serve` from committed source at `bccbc1f3df`; four-rank
  `ep4multi10` booted at 15:06:49-15:07:07 UTC with `models=4 kernels=1416
  compile_errors=0 compile_warnings=0`.
- Known-answer requests matched on all four ranks and all produced the
  reference `d085963076de7bb2` / `42`.
- Profile capture (`/tmp/prof_r31b.ireeprof`) versus Round 30g confirms the
  transformation reaches production model kernels:
  - `llm.mistral5.experts.grouped_mxfp4_mma_wave64`: VGPR `85 -> 83`, LDS
    `14848 -> 12800`, instructions `1146/1153 -> 1142/1147`; prefill aggregate
    `28.97 -> 25.55 ms` (`-11.8%`, 56 launches), decode `5.51 -> 5.42 ms`
    (`-1.6%`).
  - `llm.portable.mma.macro32`: VGPR `36 -> 33`, LDS `16896 -> 12800`
    (occupancy `30% -> 50%`), instructions `601 -> 590`; prefill aggregate
    `72.79 -> 72.47 ms` (`-0.4%`; grid-limited shape with only 48 workgroups
    does not gain from extra per-CU residency).
  - Other kernels matched Round 30 resource sizes; total profile prefill
    `165.55 -> 163.95 ms` with `allreduce_large` increasing by 1.76 ms from
    rank skew.
- Greedy diagnostic probe (`/tmp/opt_probe_r31b/results.json`) ran 15:09:12-
  15:11:03 UTC; known-answer correctness passed and all cold/warmed content
  hashes matched `r30g` (`e656b63b6b8a`/`da8879d822c0`/`60845e21e4be`,
  `854881cb0aca`, `dcb3a2bb5b42`/`32e24577fbd1`/`807a44667ce3`). Sampled clock
  averaged ~942 MHz versus ~973 MHz in Round 30g, and probe medians were
  5598.80/5644.38/5687.95 ms cold prompt, 35251.23 ms warm-prefix prompt,
  377.85/378.43/385.36 ms warmed prompt, and 35.019/38.122/37.685 ms cold /
  warm-prefix / warmed decode per step; the dominated kernel-time reduction is
  visible in the profile while host probe timing was clock-confounded.

## Round 32 — Size staged workgroup rows from static block counts

Date: 2026-12-26

### Exact staging footprint for statically known row widths

- `loom/src/loom/transforms/view/workgroup_load_staging.c`: added a bounded
  recursive evaluator for non-negative index expressions (`index.constant`,
  casts, assumptions, add/sub/mul/scale/madd, div/rem, bitwise ops, and
  shifts). Static call-site specialization materializes widths as constants,
  so a row's block count can be proven at pass time even when the view still
  carries a dynamic middle dimension.
- When the block count is statically known and fits the 128-block staging cap,
  the pass now allocates exactly `blocks * 36 * 4` bytes and emits a
  `[blocks x 36]` staged view instead of always reserving 18 KiB. It drops the
  runtime `fits` compare/select and, when no row guard is required, emits an
  unconditional copy guard predicate. When the static block count exceeds the
  cap, staging is skipped entirely: no workgroup allocation, copy loop,
  barrier, or per-load fallback branch is emitted for that row.
- `loom/src/loom/transforms/view/test/workgroup_load_staging.loom-test`:
  updated the static-blocks golden (`18432 -> 13824`, `[128x36] -> [96x36]`),
  added a folded-constant-width case (`3072 >> 5 = 96` blocks) and a static
  wide-row negative (`5120` width keeps global loads with no workgroup
  storage).

Targeted verification:
- `//loom/src/loom/transforms/view/...` PASS.
- Broad `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test
  //loom/py/loom/target/arch/amdgpu/...` PASS (1368 passed, 4 skipped).
- Standalone `/tmp/gemv_bench_static.loom` (`@gemv_q8_0_bench`, gfx908, width
  constant 3072): compile report VGPR `79 -> 60`, LDS `18432 -> 13824`,
  residency tier `3 -> 4` (occupancy `30% -> 40%`, tightening accepted with
  zero spills), instructions `282`; device-profiled final-batch mean
  `27.64 us -> 24.05 us` (`-13.0%`, 64-dispatch profile; p50 `27.52 -> 23.84
  us`) versus the equivalent dynamic-width fixture.

Served verification:
- Rebuilt `loom-serve` from committed source at `84d1a3a54a`; four-rank
  `ep4multi10` booted at 15:22:16-15:22:34 UTC (`models=4 kernels=1416
  compile_errors=0 compile_warnings=0`).
- Known-answer requests matched on all four ranks (`d085963076de7bb2` / `42`),
  and all greedy probe timings were captured after source commit.
- Profile capture (`/tmp/prof_r32a`, `prof_r32a.dispatch.jsonl`) confirmed the
  production specializations now allocate exact staging buffers:
  - `llm.portable.gemv_q8_0` main 3072-wide variant (`eid 1593`, 260 calls):
    VGPR `83 -> 60`, LDS `18432 -> 13824`, occupancy `30% -> 40%`,
    instructions `266 -> 265`; profile decode aggregate `8.75 -> 8.69 ms`
    (`-0.7%`, memory/cache bound in the serving mix).
  - Wide-row `gemv_q8_0` variants with `blocks > 128` dropped staging
    completely: VGPR `83 -> 44/60`, LDS `18432 -> 0`, no barrier.
  - `llm.portable.head_logits_rows`: both variants VGPR `83 -> 60`, LDS
    `18432 -> 13824`, occupancy `30% -> 40%`; short-prompt dispatch
    `5.70 -> 4.53 ms` (`-20.5%`), decode `1.51 -> 1.35 ms` (`-10.6%`).
  - Total short-prompt profile `163.95 -> 159.43 ms` (`-2.8%`; allreduce rank
    skew also dropped in this capture); decode total `30.56 -> 29.38 ms`.
- Greedy diagnostic probe (`/tmp/opt_probe_r32a/results.json`) ran
  15:23:45-15:25:30 UTC; known-answer correctness passed and all cold/warmed
  content hashes matched Round 30g. Clock samples averaged ~980 MHz (median
  1029 MHz) versus ~942 MHz in Round 31b and ~973 MHz in Round 30g.
  - W5 cold decode medians `33.348/33.517/33.751 -> 32.970/33.173/33.444
    ms/step` (`-1.0%` median); warm-prefix decode `36.341 -> 36.092 ms/step`;
    warmed decode `36.171/36.349/36.447 -> 35.828/35.994/36.113 ms/step`
    (`-0.98%`).
  - Prompt medians also improved: cold `5297.54 -> 5247.10 ms`,
    warm-prefix `33125.23 -> 32986.53 ms`, warmed `365.55 -> 358.07 ms`
    (medians of three trials); headings remain greedy diagnostics, not
    W1-W5 recipe claims.

## Round 33 — Recognize guarded zero fills in workgroup fragment init

Date: 2026-12-26

### Thread-guarded zero init folding

- `loom/src/loom/transforms/view/workgroup_fragment_init.c`: the pass now
  recognizes the canonicalized `scf.if %active { vector.store %zeros, ... }`
  form emitted when a zero-fill loop's active thread count is smaller than the
  workgroup thread count (for example 256 vector chunks written by a 512-thread
  workgroup in the macro64 specialization). When the guarded stores cover the
  whole tile, the workgroup buffer allocates zero-initialized storage and the
  init fragment load folds directly to a splatted zero fragment, removing the
  loop, conditional, store, and barrier contents from the init path.
- `loom/src/loom/transforms/view/test/workgroup_fragment_init.loom-test`: added
  `folds_guarded_zero_fill`, verifying that the guarded `scf.if` store is
  replaced by a constant zero `vector.fragment<init>` result.

Targeted verification:
- `workgroup_fragment_init.loom-test` PASS.
- Isolated macro64 fixture (`/tmp/route_u4/macro64_bench_new.loom`): VGPR
  `32 -> 30`, LDS `20992 -> 16896`, instructions `496 -> 482`.

Served verification:
- Rebuilt `loom-serve` from committed source at `29c91cec70`; four-rank
  `ep4multi10` booted at 15:40 UTC with `models=4 kernels=1416
  compile_errors=0 compile_warnings=0`.
- Known-answer requests matched on all four ranks, and all greedy probe
  timings were captured after source commit.
- Profile captures (`/tmp/prof_r33b`, `/tmp/prof_r33long`) confirm the
  production specialization changed as expected:
  - `llm.portable.mma.macro64` main variant (`eid 1531`): VGPR `33 -> 31`,
    SGPR `36 -> 32`, LDS `20992 -> 16896`, instructions `610 -> 606`;
    occupancy remains 60% (LDS tier, limited by the 512-byte RHS bank padding
    needed to avoid conflicts); other macro64 variants show the same
    VGPR/SGPR/LDS reduction.
  - Short-prompt profile total `159.43 -> 159.6 ms` and decode total
    `29.38 -> 29.59 ms` are within capture noise; the short and warmed decode
    paths do not exercise the macro64 specialization significantly.
- Greedy diagnostic probe (`/tmp/opt_probe_r33a/results.json`) ran
  15:41:38-15:43:24 UTC; known-answer correctness passed and all cold/warmed
  content hashes matched Round 30g. Probe medians were
  `32.997/33.149/33.407 -> 33.149 ms/step` cold decode,
  `36.092 -> 36.038 ms/step` warm-prefix decode, and
  `35.875/36.037/36.119 -> 36.037 ms/step` warmed decode; prompt medians were
  `5255.65 ms` cold (from `5247.10`), `33012.46 ms` warm-prefix (from
  `32986.53`), and `358.16 ms` warmed (from `358.07`). Headings remain greedy
  diagnostics, not W1-W5 recipe claims.

## Round 34 — Sink narrow vector consumers of scf.if results into branches

Date: 2026-12-26

### `scf-if-sink` pass

- `loom/src/loom/transforms/scf/scf_if_sink.c` (new): when an `scf.if`
  result is consumed by a closure of pure, shape-preserving vector ops whose
  results are strictly narrower in register bits, and at least one cloned op
  matches work already present in an arm, the pass clones the consumer chain
  into both arms, rebuilds the `scf.if` with kept results plus the narrow
  boundary results, and erases the wide results. Scalar/reducing consumers
  (e.g. `vector.reduce`) stay outside, so the result category boundary is
  preserved (sinking reductions produced scalar if-results and a 2x
  instruction explosion in an experiment, and is deliberately excluded).
- Pipeline: runs after `workgroup-fragment-init`, followed by canonicalize +
  CSE, so the cloned conversion CSEs with the arm-local `vector.fptrunc` and
  the zero arm folds to a constant predicate vector.
- `scf_if_sink.loom-test`: positive cast/compare chain and a no-arm-match
  negative. Broad suite: 1369 passed, 4 skipped.
- Isolated grouped-dequant fixture (`/tmp/group_model_like.loom`,
  `@timing_gmodel`): VGPR 83 (unchanged), SGPR 42 -> 100, LDS 12800, 30%
  occupancy, instructions 1142 -> 1138, `v_swap_b32` 76 -> 0; dispatch mean
  `2.72 -> 2.46 ms` (`-9.5%`).

Served verification:
- `ep4multi10` booted from `d9ced259c2` at 18:57:51-18:58:10 UTC with
  `models=4 kernels=1416 compile_errors=0 compile_warnings=0`; known-answer
  requests matched on all four ranks (`d085963076de7bb2` / `42`).
- Greedy diagnostic probe (`/tmp/opt_probe_r34a/results.json`,
  18:59:27-19:01:11 UTC): all content hashes identical to Round 33a. Clock
  mean ~927 MHz vs ~934 MHz.
  - Cold prompt median `5255.65 -> 5179.69 ms`, warm-prefix prompt
    `33012.46 -> 32555.16 ms`, warmed prompt `358.16 -> 355.27 ms`.
  - Cold decode median `33.149 -> 32.447 ms/step` (`30.17 -> 30.82 tok/s`),
    warm-prefix `36.038 -> 35.424 ms/step`, warmed median
    `36.037 -> 35.270 ms/step` (`27.75 -> 28.35 tok/s`).
- Profile captures with the same script and prompt: short prompt
  (`/tmp/prof_r33c` vs `/tmp/prof_r34b`): `grouped_mxfp4_mma_wave64` prefill
  `148.37 -> 133.55 ms` (`-10.0%`, mean `662 -> 596 us`), decode
  `23.47 -> 21.55 ms` (`-8.2%`); non-collective totals `694.21 -> 679.63 ms`
  prefill and `104.08 -> 102.84 ms` decode. Long prompt (`/tmp/prof_r33long`
  vs `/tmp/prof_r34long`): grouped `1155.2 -> 1107.5 ms` (`-4.1%`); total
  non-collective device time within noise (`+0.9%`).

### Round 34 follow-up — rejected: non-temporal weight-stream loads

- vLLM's gfx908 skinny GEMMs (`csrc/rocm/skinny_gemms.cu`, `loadnt`) mark
  streamed weight loads non-temporal. A prototype `streaming-load-hints` pass
  marked K-loop `vector.load`s whose address depends on `workgroup.id<x>` with
  `{cache_scope = device, cache_temporal = non_temporal}` (gfx908 lowers this
  to SLC through the existing `cdna2_glc_slc` policy). Identical binaries
  except the SLC bit; measured on isolated fixtures with the same command:
  - `macro64` `q8_m512_k768_n4096`: `194.3 -> 202.5 us` (`+4.2%`)
  - `macro64` `q8_m512_k4096_n1024`: `450.1 -> 482.6 us` (`+7.2%`)
  - grouped MXFP4 `@timing_gmodel`: `2432 -> 2825 us` (`+16.2%`)
  Weight tiles are re-read by concurrently resident row-tile workgroups and
  neighbouring column tiles, so evict-first loses real L2 hits. The pass was
  removed; the cache-policy plumbing remains available for explicit hints.

## Round 35 — Hoist address-known loads above independent pure work

Date: 2026-12-26

### `hoist-region-loads` pass

- `loom/src/loom/transforms/scf/hoist_region_loads.c` (new): within a block,
  a `view.load`/`vector.load` (or an `scf.if` whose arms are only pure leaves
  plus loads) moves up to the earliest position after every value its subtree
  reads, crossing only pure work whose nested regions do not write memory.
  Wavefronts issue in program order, so this puts the load in flight before
  the dependent chain it used to follow. Loads never cross stores, atomics,
  fences, non-pure ops, or allocations with identity.
- Pipeline: after `scf-if-sink`, before cleanup. Structure-keyed; no kernel
  names.
- `hoist_region_loads.loom-test`: hoist above a pure chain; store barrier
  negative. Ten `target/arch/amdgpu/test/source_low` goldens updated (value
  renumbering from the reordered address math only). Broad suite `1370 pass,
  4 skipped`.
- Isolated GDN fixture `/tmp/gdn_a.loom` (library `recurrent_register` text,
  1024 tokens, idle clocks): `3890.6 -> 3656.5 us` (`-6.0%`); macro64
  `194.3 -> 196.9 us`, grouped `2432 -> 2426 us`, gemv `23.9 -> 24.4 us`
  (noise).

Served verification:
- `ep4multi10` from `367f0e1efc` + this change booted 19:35:51-19:36:09 UTC
  with `models=4 kernels=1416 compile_errors=0 compile_warnings=0`;
  known-answer `d085963076de7bb2`/`42` on all ranks; greedy content hashes
  identical to Round 34.
- Profile (same prompt/script): `gdp.recurrent_register` `159.4 -> 156.5 us`
  mean short prompt (`-1.8%`), `4.49 -> 4.41 ms` long prompt (`-1.8%`);
  non-collective totals `782.5 -> 783.8 ms` short, `6293.9 -> 6205.1 ms`
  long (`-1.4%`). Probe (`/tmp/opt_probe_r35a`): neutral within noise
  (cold decode `32.45 -> 32.60 ms/step`, cold prompt `5180 -> 5224 ms`).
- Interpretation: at serving clocks the GDN loop is dominated by the two
  serialized wave reductions (6 dependent `v_add_f32_dpp` + `ds_bpermute`
  with `lgkmcnt` waits each) and by the `value`/`beta` loads that the update
  loop still issues between them; the iter-arg prefetch design was measured
  first on the fixture and was slower (`3890.6 -> 4007.7 us`), so it was not
  adopted. Next lever for this kernel is reduction interleaving.

## Round 36 — Measurements that scope the remaining macro64 work (no landing)

Date: 2026-12-26

- **K-loop ordering (fixture `/tmp/macro64_swap.loom`, hand-edited copy of
  `/tmp/route_u4/macro64_bench_new.loom`)**: the macro64 K loop issues the
  next-panel staging (`scf.if %more { mma.stage }`: global loads, dependent
  LDS stores and their `s_waitcnt`) *before* the four MFMAs, so in-order issue
  stalls the MFMAs on the staging loads. Moving the staging block after the
  MFMAs (before the workgroup barrier):
  - `q8_m512_k768_n4096` (24 panels): `194.3 -> 206.6 us` (`+6.3%`)
  - `q8_m512_k4096_n1024` (128 panels): `450.1 -> 422.7 us` (`-6.1%`)
  The right order depends on panel count; a shape-keyed order (compute first
  when the static panel count is large) is the follow-up, not an unconditional
  swap.
- **Why the swizzle is not a constant change**: for the MFMA 16x16x16 f16 RHS
  fragment a wave reads 16 rows x 8 B at one K offset; with a 128 B row stride
  all 16 lanes hit the same bank pair (16-way conflict, the measured +70% when
  the pad was removed), and the 8 B pad makes row r start at bank 2r. A
  space-free equivalent must rotate/XOR the K offset by the row index, which
  is not expressible in `encoding.layout.strided`; it needs a new address
  layout encoding consumed by `linearize_view_accesses` and the AMDGPU
  `fragment_memory` address code (layout/address/plan), i.e. a cross-cutting
  representation change rather than a tuning knob.
- **GDN reduction interleave ceiling** (fixture `/tmp/gdn_1red.loom`, norm
  reduction removed as a bound): `3656.5 -> 3276.4 us` (`-10.4%` at idle
  clocks, ~4-5% served) for sharing `ds_bpermute` round trips and `lgkmcnt`
  waits between the dot and norm reductions.

Served baseline for the next rounds (Round 35, `4d8118d5d5`): cold decode
`32.60 ms/step` (~30.7 tok/s), cold prefill `5224 ms` (~620 tok/s),
warm-prefix prefill `32.9 s` (~533 tok/s); long-prompt non-collective device
time `6205 ms` per capture (macro64 31%, GDN 20%, grouped 18%, convolution
8%, attention 7%, topk 5%).

### Round 35 noise note — hoist-region-loads restored

Date: 2026-12-26

A second probe of Round 35 (`r35b`) looked slower than Round 34 and the pass
was reverted; the revert's own probe (`r36a`, code identical to Round 34) was
slower again (cold decode `33.74 ms/step`, cold prompt `5461 ms`, sampled
clock mean `909 MHz` vs `927 MHz`), i.e. identical-code runs drift by ~4%
over the session while sampled clocks move only ~2%. Single greedy probes
cannot adjudicate ~2% changes on this host. The bit-exact per-kernel profile
evidence (GDN kernel `-1.8%`, other kernels unchanged, long-prompt
non-collective device time `-1.4%`) stands, so `hoist-region-loads` is
restored. Served figures for the current best state (Round 34 probe): cold
decode 30.82 tok/s, cold prefill 625 tok/s, warm-prefix prefill 538 tok/s.

## Round 37 — Exact conflict-free RHS tile swizzle for MFMA 16x16x16 f16 (design)

Date: 2026-12-26

Access pattern of `vector.fragment.load<rhs>` on a [K][N] f16 tile (gfx908,
wave64): lane l reads column `c + l%16` at K row `br + 4*(l/16) + j`, two bytes
per lane, four instructions (j = 0..3). Per instruction the four quarter-waves
read rows `br + 4q + j` (q = 0..3), each quarter a contiguous 32-byte window.

- Dense 128-byte rows: all four windows start on bank 0 -> 4-way conflicts
  (measured +70% when the pad was removed).
- 8-byte pad (stride 136 B): window starts advance 8 banks per row -> the
  four quarters occupy disjoint 8-bank ranges -> conflict-free, but the tile
  is 8704 B and macro64 reaches only 3 workgroups/CU.
- 4-byte pad (stride 132 B): windows advance 4 banks -> 2-way conflicts.

**Space-free equivalent**: permute 32-byte blocks within each 128-byte row by
the row-group index. With `rg = row >> 2` (0..15) and `cb = col >> 4` (0..3),
store logical block `cb` of row `r` at physical block `cb ^ (rg & 3)`. In
instruction `j`, quarter `q` reads rows `br + 4q + j`, whose group index is
`br/4 + q` (br is a multiple of 16), so the four quarters land on the four
distinct 32-byte blocks of the 128-byte period -> conflict-free; every window
is 32-byte aligned and 32 bytes long, so nothing wraps a row, and staging
`vector<16xf16>` (32-byte) stores stay contiguous. Tile size is exactly 8192 B,
so macro64 LDS becomes 16384 (4 workgroups/CU, 80% occupancy).

Representation: not expressible as `encoding.layout.strided` (block index is
an XOR of the row-group and column-block bits). It needs an address layout
carrying the base strides plus `{xor_shift = 4 elements, xor_mask = 3,
xor_source_shift = 2 rows}`, consumed by `linearize_view_accesses` (staging
stores) and the AMDGPU `fragment_memory` address builder (fragment loads);
`workgroup-rhs-layout` selects it when the bank-period path would pad.

## Round 38 — Space-free RHS swizzle rejected on hardware; LHS tile conflict measured (no landing)

Date: 2026-12-27

### Real lane map of the padded macro64 lowering (corrects Rounds 36/37)

- `workgroup-rhs-layout`'s bank-period path does not only pad: it emits
  `encoding.layout.strided [1, 68]`, which also transposes the tile, so the
  136-byte physical row is one logical N column and consecutive K values are
  contiguous. The MFMA 16x16x16 f16 RHS fragment is one `ds_read_b64` per
  fragment (four per K step at `[br,c]`, `[br+16,c]`, `[br,c+16]`,
  `[br+16,c+16]`), with lane address `(lane & 15) * 136 + ((lane >> 4) & 3) *
  8 + base`: hardware lane `h` reads four consecutive K values (8 bytes) of
  physical row `c + (h & 15)` at K offset `br + 4 * ((h >> 4) & 3)`. Lanes
  0-31 therefore cover 16 physical rows x 16 bytes, not 8 rows x 32 bytes, and
  the LHS fragment is two `ds_read_b64` (offsets 0 and 32) with the same lane
  map on 64-byte rows. Staging is one `ds_write_b64` per lane at physical row
  `2 * (h & 31) + (h >> 5)`.

### LDS layout microbenchmark (GPU 1, HEAD tool, `/tmp/r38_work/swz/lds_micro.loom`)

The read pattern above (4 x `ds_read_b64` per iteration, 4096 iterations, 512
threads, 120 workgroups, same 8704-byte allocation for every variant) and the
staging store pattern (1 x `ds_write_b64`, 8192 iterations), with the swizzles
emulated by index arithmetic on a dense transposed view. Median p50 of three
interleaved runs (per-variant spread <= 2.4%); engine clock ~1.4-1.5 GHz at the
105 W cap.

| physical placement of (K, N)              | read us | VALU/iter | write us | VALU/iter |
|--------------------------------------------|--------:|----------:|---------:|----------:|
| dense 128-byte rows                         | 6163.6 |      13.5 |   3118.8 |         6 |
| 4-byte pad (132-byte rows)                  | 6208.6 |      16.0 |   1780.5 |         9 |
| **8-byte pad (136-byte rows, HEAD)**        |   **901.5** | 16.0 | **860.6** |         8 |
| 32-byte block `^= (row >> 2) & 3` (Rd 37)   | 2084.6 |      43.2 |   1008.8 |         6 |
| 32-byte block `^= row & 3`                  | 2050.5 |      41.2 |   1690.9 |         6 |
| 16-byte unit `^= (row >> 1) & 7`            | 1820.1 |      44.5 |    954.3 |         6 |
| 8-byte unit `^= (n >> 1) & 15`              | 1477.0 |      34.5 |    873.4 |         6 |
| 8-byte unit `^= n & 15`                     | 1402.2 |      32.5 |    839.7 |         6 |

Subtracting the address arithmetic (one wave64 VALU op per wave-iteration is
~23 ns per CU at 1.4 GHz) leaves the HEAD pad with the lowest LDS time for both
patterns. Relative to it: reads 1.22x (8-byte XOR), 1.48x (16-byte), 2.0x
(both 32-byte rules), 11x (dense); writes 1.15x, 1.39x, 1.5x / 2.9x, 5.9x.
The Round 37 formula and the `row & 3` variant are 2x slower reads under the
real lane map, and no space-free XOR permutation measured beats the pad. A
4-byte pad is as slow as dense; its odd rows are only 4-byte aligned, which is
the likely cause (not measured further).

### Residency sensitivity of the macro64 fixtures

Extra written-once workgroup allocations added to `/tmp/route_u4/
macro64_bench_new.loom` (copies `/tmp/r38_work/swz/macro64_occ*.loom`), HEAD
tool, median of three interleaved runs:

| LDS bytes/workgroup | resident/CU | `q8_m512_k4096_n1024` (128 wgs) | `q8_m512_k768_n4096` (512 wgs) |
|--------------------:|------------:|--------------------------------:|-------------------------------:|
| 16896 (HEAD)        | 3 | 509.2 us | 237.2 us |
| 20992               | 3 | 507.1 us | 236.0 us |
| 25088               | 2 | 506.6 us | 258.1 us (+8.8%) |
| 33280               | 1 | 638.2 us (+25%) | 332.4 us (+40%) |

The 128-workgroup fixture is not residency-limited (128 panels, <= 2
workgroups per CU), and the 512-workgroup fixture has 4.27 workgroups per CU,
so four resident workgroups still leaves it two rounds. The 512 bytes the
swizzle saves therefore cannot shorten either schedule by a round, while the
swizzle costs LDS time on every K step.

### Decision

No landing. The space-free swizzle is a measured regression in LDS throughput
for every XOR rule tested, and its only benefit (one more resident workgroup)
is bounded to at most a few percent on a grid that stays two rounds. The
representation sketch from Round 37 stays unimplemented; if a future kernel
needs it, the only candidates worth carrying forward are the 8-byte-unit XORs,
and the byte-domain form `byte ^ (((byte >> (source_shift + log2(elem_bytes)))
& mask) << (target_shift + log2(elem_bytes)))` would let the planner apply it
after the linear byte cursor without element-unit restructuring.

### Adjacent finding: the LHS tile is 4-way conflicted (measured, not landed)

Under the same lane map the two LHS fragment reads on the dense 64-byte-row A
tile put eight rows of the same parity on each bank pair. Authoring the A tile
as `encoding.layout.strided [36, 1]` (72-byte rows, +1024 bytes: LDS 17920,
still 60% occupancy limited by LDS, VGPR 30 unchanged, instructions 478 -> 482
and VALU 154 -> 157 on `q8_m512_k4096_n1024`) in a copy of the fixture (`/tmp/r38_work/swz/macro64_apad.loom`) gave
`q8_m512_k4096_n1024` `508.4 -> 462.0 us` (`-9.1%`, spread <= 0.8%) and
`q8_m512_k768_n4096` `230.7 -> 229.9 us` (noise). This is a timing-only result:
the fixture's own scenario compares against a no-op oracle and fails at HEAD,
and the host-side bitwise differential prepared for it did not produce output
files in this round. Landing it needs that differential, a `workgroup-rhs-
layout` candidate for half-bank-period LHS tiles, and the standard suites.

Caveats: all timings are from one power-capped card shared with a concurrent
serving job (one A/B was discarded for 30-60% in-run spread and rerun); the
`loom-benchmark` device selector picked the same physical card for every
`--device` value on this host.
## Round 39 — Split-K and f16 activation staging for grid-limited macro projections

Date: 2026-12-27

Status: implemented in the loom-port fork (`hrx-system/.tmp/loom`, branch
`gfx908`, commits `c7288ec` and `6ca4f4a`); witnesses, fixture A/B and served
diagnostics below. No compiler change: this is the portable-IR half of plan
items 1 and 2 (the `launch-ksplit` pass remains the generic follow-up; its
executable specification is now the `macro.dispatch` template), and it lands
the LHS tile conflict Round 38 measured.

### What the profile said

- In the Round 35 short-prompt capture every macro launch takes ~200 us
  whatever its grid: `macro64` 224 us mean over 24-192 groups (1072
  dispatches), `macro32` 213 us mean over 2-24 groups (368 dispatches), while
  decode steps do not use the macro kernels at all (gemv_q8_0 8.5 ms,
  allreduce 5.2 ms, grouped 4.9 ms, head_logits 4.6 ms of a 32.5 ms step).
- Isolation probe (`macro64_split` launched directly, 64x3072x3072 q8_0, grid
  48, device time): the launch time does not depend on grid.z - S=1 222.5 us
  (the direct kernel: 245.7 us), S=2 236.6, S=4 203.1, S=10 185.7-228.0,
  S=24 238.1 - so a 48-group macro64 launch is not workgroup-starved. A first
  split budget of 480/960 groups (the plan's `ceil(target/grid)`) gave
  -41%/-62%/-70% on the 24-group macro64 and 4/24-group macro32 shapes but
  +9% on 48- and 96-group macro64 shapes.
- The launches are bound by activation re-reads: every workgroup stages its
  A panels from the f32 input (8 KB per 64-row panel). Feeding the unchanged
  kernel f16 activations (the kernel already narrows each f32 panel to f16,
  so the arithmetic is bit-identical) on the same host:
  m64 k3072 n3072 235.1 -> 187.0 us (-20.5%), m64 k3072 n1536 210.2 -> 174.0
  (-17.2%), m128 k3072 n3072 421.4 -> 208.4 (-50.5%), m512 k3072 n3072
  535.1 -> 489.6 (-8.5%), m512 k4096 n1024 334.6 -> 279.3 (-16.5%). With half
  the A traffic the small-grid launches become latency-bound again, so the
  split and the staging compound.

### Changes (loom-port `lib/platforms/portable/mma/macro_tile_wave64.loom`)

- `@llm.portable.mma.macro.consume`: the software-pipelined K loop, lifted
  out of `macro.body` unchanged and parameterized by the absolute panel range
  `[%depth_begin, %depth_end)`. `macro.body` calls it with `[0, k)`, so the
  direct kernels keep their code.
- `@llm.portable.mma.macro.body_split`: workgroup z reduces the contiguous
  range `[z * chunk, min((z + 1) * chunk, k))` with `chunk =
  ceil(panels / splits)` 32-deep panels, then publishes its whole result tile
  to a workspace laid out `[split][row tile][column tile][tm x 64]` f32.
  Panel and column tails keep the existing masking; inactive rows publish
  the zeros the staged A tile already holds.
- `@llm.portable.mma.macro32_split` / `macro64_split`: the split bodies with
  `grid.z = splits` as a class parameter; `macro32`/`macro64` are untouched.
- `@llm.portable.mma.macro_reduce`: one workgroup per output tile adds the
  partials in ascending split order and applies the direct epilogue's row and
  column bounds, so the result is run-to-run deterministic. It skips an
  invalid `%count` exactly like the macro bodies.
- `@llm.portable.projection.stage_f32_f16`: rounds an `[m x k]` f32
  activation to f16, one 16-element packet per thread (K is a multiple of 16
  on this path).
- A-tile pitch (`6ca4f4a`): the staged A tile keeps 72-byte rows (36 f16,
  four idle) instead of 64-byte rows. An LHS fragment read is one 8-byte
  load per lane on four consecutive rows per lane quad, so with 64-byte rows
  rows 0, 2, 4 and 6 of a half-wave share bank pairs; Round 38 measured the
  conflict and this lands it as a plain dense row width, with no layout
  encoding. The extra 1 KB per macro64 workgroup leaves the
  three-workgroups-per-CU tier intact and the values are unchanged.
- Selection is shape-keyed, never name-keyed:
  `@llm.portable.mma.macro_splits` returns `min(ceil(budget / groups), 32,
  panels)` with budgets of 192 eight-wave groups (macro64) and 384
  four-wave groups (macro32), measured below; `macro_stages_half` stages f16
  when the launch re-reads at least 131072 tile-row-panels
  (`row tiles x column tiles x K panels x tm`) and K is 16-aligned.
  `@llm.portable.mma.macro.dispatch` holds the split/direct and wide/narrow
  launch selection for one activation source; the priority(10) wave64
  provider stages first when worthwhile and otherwise dispatches the raw
  input. Both decisions fold to constants at call-site specialization.

### Split budget sweep

`macro*_split` plus `macro_reduce` launched directly, host-wall p50 per
launch, two interleaved repetitions (dispatches 8 per batch):

| shape (q8_0, k3072) | direct | S=2 | S=4 | S=8 | S=20/24 |
| --- | --- | --- | --- | --- | --- |
| macro64 m64 n3072 (48 groups) | 244.0-253.1 us | 230.5 | 226.7 | 219.6 | 228.8 |
| macro64 m64 n1536 (24 groups) | 207-211 us | 122 | 125-137 | 103-104 | 101-102 |
| macro32 m64 n768 (24 groups) | 172.0 | - | 58.2 | 42.7 | 43.8 |
| macro32 m64 n72 (4 groups) | 161.6 | - | 53.5 | 35.9 | 29.1 |

A 48-group macro64 launch gains at most 10% from splitting, a 24-group one
needs S >= 8, and four-wave macro32 launches are best from S=8 on; the
budgets above reproduce those points (48 groups -> S=4, 24 -> S=8, macro32 24
groups -> S=16, 4 groups -> S=32).

### Targeted verification

- `//lib/platforms/amdgpu/gfx908/testing:projection_mma_bc_test` PASS with 27
  scenarios (was 20), built against this fork with
  `--override_module=hrx=/home/curved/hrx-system`; the same module under
  `loom-test --sanitizer=access`: 27 trials, 0 failed, 0 planning issues.
  Seven new witnesses, all against independent goldens: composition-path
  `matrix_q8_0_64_256_1024` (macro64 split), `matrix_q4_k_63_256_1024`
  (macro32 split, Q4_K), `matrix_q8_0_63_288_71` (inactive count leaves the
  output untouched), packed `mma_q8_0_64_272_200` (panel tail inside the
  last chunk, inactive rows) and `mma_q8_0_20_224_300`, and two staging
  witnesses `staged_q8_0_512_512_1536` (staging only) and
  `staged_q8_0_64_4096_1024` (staging + S=12) whose Q8_0 columns keep one
  nonzero K block each, so a wrong K range or staged tile shows up as a
  misplaced block while the golden stays one block per output.
- Two shapes were rejected as witnesses, not as kernels: the composition path
  only admits K values that are multiples of the codec block, and
  `matrix_q8_0_64_272_130` / `matrix_q4_k_63_288_1024` leave the output
  unwritten identically on the pre-change library.

### Isolated fixture A/B

Through `@llm.portable.mma.macro_launch` (so the linked library picks the
path), HEAD `loom-benchmark`, `--measure=dispatch_complete --batch-size=8
--warmup-iterations=2 --iterations=8`, base/new interleaved and the order
reversed on alternate repetitions; median host-wall p50 per launch over three
independent sessions (3, 3 and 2 repetitions):

Final state against the pre-change library, one idle GPU, three
repetitions:

| shape (q8_0) | base | new | delta |
| --- | --- | --- | --- |
| m64 k3072 n3072 | 238.3 us | 90.0 us | -62.2% |
| m64 k3072 n1536 | 210.4 us | 60.4 us | -71.3% |
| m64 k3072 n9216 | 634.6 us | 200.0 us | -68.5% |
| m64 k3072 n768 (macro32) | 174.5 us | 46.0 us | -73.7% |
| m64 k3072 n72 (macro32) | 162.6 us | 32.8 us | -79.8% |
| m128 k3072 n3072 | 427.6 us | 145.4 us | -66.0% |
| m512 k3072 n3072 (staging + A pitch, no split) | 542.8 us | 477.4 us | -12.1% |
| m512 k4096 n1024 | 338.8 us | 227.7 us | -32.8% |
| m512 k768 n4096 | 174.6 us | 158.8 us | -9.1% |

Three earlier sessions of split + staging alone (before the A pitch) gave
the same small-grid numbers (within two points) and -6.1% to -7.3% on
m512 k3072 n3072. The A pitch in isolation (`c7288ec` -> `6ca4f4a`): m512
k3072 n3072 508.5 -> 476.9 us (-6.2%), m512 k4096 n1024 248.7 -> 227.8 us
(-8.4%), m512 k768 n4096 161.9 -> 159.2 us (-1.6%), and a further 1-6% on
the split shapes.

Compile reports: `macro64_split` 31 VGPR (32 rounded), 34 SGPR, 16896 B LDS,
484 instructions; `macro_reduce` 28 VGPR, 224 instructions; no spills.

### Served diagnostics

Package rebuilt from the fork with `loom-port --platform=amdgpu:gfx908
--context-capacity=400000 --prefill-capacity=512 --serving-world-size=4`; the
control package was rebuilt the same way from the pre-change library. Both
boot on the Round 35 `loom-serve` with `models=4` and
`compile_errors=0 compile_warnings=0` (control 1416 kernels, candidate
1486), and the known-answer request is identical on all four ranks and
correct on both (`d085963076de7bb2`).

Greedy C1 probe on the final state, sequential single-arm boots in
candidate, control, candidate order on an idle machine:

| | control | candidate (2 passes) | delta |
| --- | --- | --- | --- |
| short warm-up prompt (22 tokens) | 146.4 ms | 102.6 / 106.7 ms | -28.4% |
| W5 cold prompt (~3.2k tokens) | 5360.2 ms | 4877.7 / 5254.9 ms | -5.5% |
| 17.5k warm-prefix fill | 33753.5 ms | 30919.2 / 33322.9 ms | -4.8% |
| warmed prompt (122 tokens) | 362.9 ms | 325.5 / 346.4 ms | -7.4% |
| decode, cold / prefix / warmed | 33.3 / 36.4 / 36.1 ms/step | 32.4-33.9 / 35.8-37.2 / 35.2-36.6 ms/step | within 2% |

Two earlier passes of the split + staging state without the A pitch
(control, control, candidate, candidate, both orders) gave -25.1% on the
short warm-up prompt (151.1 -> 113.1 ms), -2.7% on the W5 cold prompt
(5854 -> 5693 ms), -2.3% on the prefix fill (36657 -> 35801 ms) and -4.6%
on the warmed prompt (386.0 -> 368.3 ms), with unchanged decode. A first
candidate pass was discarded: a concurrent single-GPU job on the card rank 0
shares stretched its decode to 99.5 ms/step, which this change cannot cause
because decode steps do not run the macro kernels. The control reproduces the
Round 35 content hashes on every probe row. The candidate is run-to-run
deterministic (five passes over separate boots, identical hashes, and the A
pitch does not change them) and keeps the Round 35 hash for the 17.5k prefix
content and the short warm-up; the W5 and warmed-prompt hashes change because
those prefills take the split path.

Per-launch device time from dispatch-profiled captures (one 8-token request
sent to all ranks, rank 0, mean per compiled variant; the profiler drops
about half of the dispatch records, so variants are matched by rank order):

| prompt | kernel | control | final state |
| --- | --- | --- | --- |
| 29 tokens | macro32 | 210.0 us | macro32_split 50.3 + macro_reduce 10.4 + stage_f32_f16 5.3 us (split + staging state) |
| 62 tokens | macro64 | 232.0 us | macro64_split 84.6 us (+12.6 combine, +5.7 staging) |
| 62 tokens | macro32 | 220.8 us | macro32_split 19.9 us (+12.6 combine) |
| 4437 tokens | macro64, four largest M=512 variants (no split) | 3076.7 / 3072.6 / 3052.8 / 3049.4 us | 2539.5 / 2523.2 / 2520.7 / 2499.6 us (-17.4% to -18.0%) |
| 4437 tokens | macro64, next four | 1712.4 / 1710.2 / 1664.2 / 1634.1 us | 1453.6 / 1447.0 / 1366.2 / 1284.6 us (-15.1% to -21.4%) |
| 4437 tokens | macro64, smaller variants | 1035.5 / 304.1 / 159.4 us | 863.3 / 280.7 / 138.8 us (-16.6% / -7.7% / -12.9%) |

All 20 macro64 variants of the long prompt are 6% to 21% faster (split +
staging alone: 6% to 14%); the untouched grouped-MXFP4 variants of the same
captures stay within -2.5% to +2.5% per variant. The single cold request
walls of the split + staging captures (profiling on, clocks starting at 300
MHz) went 25.2 -> 25.2 s (29 tokens), 28.1 -> 22.1 s (62 tokens) and
32.0 -> 27.6 s (4437 tokens).

### Follow-ups this rounds defines

- A generic `launch-ksplit` pass can take `macro.dispatch` as its executable
  specification: budget the split on launch waves rather than groups, keep the
  combine fixed-order, and gate on the launch being latency-bound (below about
  384 waves here), since a traffic-bound launch gains nothing from splitting.
- `workgroup-rhs-layout` could select the A-tile pitch for half-bank-period
  LHS tiles the same way it pads bank-period RHS tiles; the library now
  authors it directly.
- The macro launches are bound by A-tile re-reads once they are wide enough
  that splitting no longer applies; wider column tiles per workgroup are the
  next traffic lever and were not attempted.

### Caveats

- The split changes f32 association for the launches it covers: greedy content
  hashes differ from earlier rounds for prompts whose prefill takes the split
  path, while the 17.5k warm-prefix content and the short warm-up (unsplit or
  identical greedy path) are unchanged. Numerical acceptance rests on the
  27 golden witnesses (atol 2e-5 / rtol 2e-6 against exact sums) and the
  known-answer request, not on bitwise hashes.
- `loom-benchmark --device=amdgpu://N` does not pin a physical card on this
  host: every single-device run (including explicit device URIs) landed on
  the same GPU, so interleaving is what makes the fixture A/Bs comparable.
- Served figures are single-arm greedy C1 diagnostics on the 105 W-capped
  host, not recipe W1-W5 throughput.

## Round 40 — Auto-vectorized per-thread unit-stride loops (reblock-thread-loops)

Date: 2026-12-27

Status: compiler half of plan item 5, implemented on branch `r40-vec`
(worktree `.tmp/wt/vec` on `a3e9e89b83`, code commit `582b75bad2`). The
per-thread grid-stride loop `scf.for %i = [%start to %n step %T)` with
unit-stride accesses `view[%i]` now runs as 16-byte element groups, so the
existing adjacent-access coalescer emits 128-bit loads and stores. Fixtures,
differential program and run logs are under `/tmp/r38_work/r40/vec/`.

### Design and pipeline placement

- New function pass `reblock-thread-loops`
  (`loom/src/loom/transforms/scf/thread_loop_reblock.{c,h}`), registered in
  `pass/builtin_registry.c` and placed in `target/pipeline.c` after
  `loop-fusion` and before `pipeline-scf-for` / `unroll-scf-for`, in both the
  source-low and the worker pipelines. When it changes a function, `combine`
  (which owns the Rounds 2/4 view-access coalescing), `canonicalize` and
  `cse` run immediately so the lanes merge before loop scheduling sees them.
- Admission: a resultless single-block `scf.for` over `index` with no
  authored `pipeline`/`unroll` contract; step is a positive constant `T` or
  `kernel.workgroup.size<d>`; the start is `kernel.workitem.id<d>` for a
  dynamic size, or has facts in `[0, T)` for a constant one (a constant 0
  with `T == 1` covers serial single-thread row loops); the body is a
  straight-line sequence of `view.load`/`view.store` whose innermost index is
  exactly the induction value (other indices and the view defined outside the
  body, trailing axis dense, no encoding, memory flags limited to
  `root_in_bounds`/`type_disjoint`), pure region-less value operations, with
  every load already before the first store; all accesses share one element
  type. Any other use of the induction value (strided address, `assume` on
  `i + base`), nested regions, loops, barriers, fences, atomics, collectives
  or calls keeps the loop rolled. A loop-carried accumulator is a result, so
  carried floating-point sums are out of scope by construction.
- Coverage proof: thread `start` originally owns `start + m*T`; after
  reblocking it owns the groups `V*start + m*V*T + [0, V)`. Since
  `V*T*m + V*start + k` (`k < V`, `start < T`) is a unique mixed-radix
  decomposition, the union over the workgroup still covers `[0, n)` exactly
  once. This needs every thread of the workgroup to reach the loop with the
  same `%n`: for `T > 1` the bound must be workgroup-uniform by facts and
  every enclosing region must be an `scf.if` with a workgroup-uniform
  condition; a single-thread workgroup is exempt (this is what admits
  `gdp.output`'s row loops under its lane-varying `scf.if %active`).
- Emitted shape (V = 16 bytes / element size: 2 x 64-bit, 4 x 32-bit,
  8 x 16/f16/bf16-bit, 16 x 8-bit): `scf.for %i_group = [V*start to n step
  V*T)` containing `scf.if (i_group + V <= n)` (unsigned, so a wrapped sum
  only falls back to the tail) with the complete group - lanes cloned
  access-major so the four lanes of each view load back to back, then the
  scalar math lane by lane, then the stores - and an `else` scalar tail loop
  `scf.for %i = [i_group to n step 1)` for a partial final group. Lane
  indices carry `index.assume [lt(%idx, n)]` refinements; the group induction
  value keeps the loop-bound divisor `V`, which lets conditioned facts fold
  the complete-group guard when the bound makes every group full (see the
  `cooperative_pipeline` golden). Statistics: `loops-reblocked`,
  `lanes-materialized`; report rows `thread-loop-reblock` with lanes,
  threads (-1 for `kernel.workgroup.size`), loads/computes/stores and the
  provable `alignment_log2`.
- Why a new pass instead of extending `unroll-scf-for`: linear unrolling
  copies the body lane by lane under per-lane `scf.if` guards, which keeps
  every access in its own region and in `load, compute, store` order, so the
  coalescer never sees adjacent lanes; reblocking also changes the loop
  bounds (`V*start`, `V*T`), which is a different loop rather than an
  unroll. The plan sketch of one `< n` guard per cloned offset has the same
  problem, so the group is guarded once and only the partial group takes the
  scalar tail.
- Alignment is reported, not gated. Kernel buffer arguments carry no provable
  alignment (`alignment_log2 = 0` for every production loop below), so a
  16-byte gate would exclude every kernel; the existing coalescer already
  merges adjacent scalar accesses at their natural alignment and the
  pipeline emits `global_load_b128` at byte offsets (see
  `scalar_memory_alignment.loom-test`). The differential below includes
  buffers whose origins are 4, 8 and 12 bytes past 16-byte alignment and
  stays bitwise exact on MI100, including 16-bit element loops whose 128-bit
  packs are only 2-byte aligned.

### Targeted verification

- `//loom/src/loom/transforms/scf/test:thread_loop_reblock` (13 cases):
  copy, two-source load-compute-store (one `vector<4xf32>` load per view),
  single-thread row loop with invariant leading indices, f16 (8 lanes), i8
  (16 lanes), constant-stride grid loop over 64x256 threads, and the
  pass-report shape; negatives that stay scalar: carried f32 accumulator,
  `kernel.barrier` in the body, index derived from the induction value,
  start at or beyond the workgroup size, and a multi-threaded loop under
  lane-varying control flow.
- `//loom/src/loom/target/arch/amdgpu/test/source_low:thread_loop_reblock`
  (7 cases, gfx908): `global_load_dwordx4`/`global_store_dwordx4` for the
  copy, scaled, f16 and two-source loops with 32-bit accesses only in the
  tail; no 128-bit access for the carried accumulator, the strided index and
  the shifted start.
- Updated golden: `cooperative_pipeline.loom-test` now emits
  `global_load_b128` + `global_store_b128` per iteration with the group guard
  folded away (bound 1024 and divisor 4 prove every group complete).
- Suites `//loom/src/loom/transforms/... //loom/src/loom/ops/...
  //loom/src/loom/target/arch/amdgpu/... //loom/src/loom/codegen/low/...
  //loom/src/loom/target:pipeline_test
  //loom/py/loom/target/arch/amdgpu/...`: 1372 pass, 4 skipped, 0 fail (HEAD
  1370 pass / 4 skipped; the two new targets account for the difference).
  `//loom/src/loom/pass:builtin_registry_test` fails identically before and
  after (`pipeline-scf-for` declares one option schema but its pass info
  declares none), so it is pre-existing.

### Hardware differential (MI100, `--scenario-correctness=true`)

`/tmp/r38_work/r40/vec/diff_reblock.loom`: `out[i] = (x[i] + y[i]) * alpha +
beta` over a 4 x 256-thread grid-stride loop, compared with
`check.expect.bitwise` against serial host reference functions, run with
`loom-benchmark --device=amdgpu://0 --measure=dispatch_complete
--batch-size=8 --scenario-correctness=true`. 13 of 13 trials bitwise equal:
`n` in {3072, 3073, 3074, 3075, 1021, 1024, 3, 1, 12289, 16384} (every tail
shape, including fewer elements than one group and than the workgroup span),
plus three trials whose input and output buffers are sub-views at element
offsets 1, 3 and 2, so every 128-bit access is only 4-byte aligned.

16-bit follow-up (`/tmp/r38_work/r40/vec/diff_reblock_16bit.loom`, same
harness and flags): a grid-stride f16 copy and an i16 `x * 7 + y` loop, both
regrouped into 8-lane 16-byte groups (`global_load_dwordx4` /
`global_store_dwordx4`, confirmed with `loom-check emit source-low
target=amdgpu:gfx908`), over input and output sub-views at element offsets
0, 1, 2, 3, 4 and 8 of their storage (16-, 2-, 4-, 2-, 8- and 16-byte aligned
packs) with `n` = 16383, plus offsets 1 and 2 with `n` = 3073 and 1021, all
non-multiples of 8 so the last group of each thread is partial. 20 of 20
trials bitwise equal to the serial host references with no device fault:
gfx908 was observed to serve 2-byte-aligned `dwordx4` loads and stores
correctly, so the pass is not gated on sub-32-bit alignment. This is a
hardware observation, not an ISA guarantee; a target that traps on
misaligned vector accesses needs its own legalization check.

### Isolated fixture A/B

`loom-benchmark --measure=dispatch_complete --batch-size=8
--warmup-iterations=2 --iterations=8 --profile-final-batch=true`, HEAD
(`lb_base`) vs new (`lb_new`) binaries under the shared GPU lease, three
repetitions per binary with the order reversed on odd repetitions; median
host-wall p50 per dispatch, spread over the three runs in parentheses.

| fixture | base | new | delta |
| --- | --- | --- | --- |
| grid copy, 3072 x f32 | 13.39 us (0.8%) | 9.70 us (2.8%) | -27.6% |
| grid copy, 12288 x f32 | 31.16 us (0.4%) | 14.55 us (8.1%) | -53.3% |
| grid copy, 49152 x f32 | 102.85 us (1.4%) | 32.36 us (2.2%) | -68.5% |
| grid fma (`x*alpha + y`), 3072 | 13.09 us (0.9%) | 10.56 us (2.1%) | -19.4% |
| grid fma, 12288 | 33.51 us (2.5%) | 17.26 us (3.5%) | -48.5% |
| grid fma, 49152 | 110.50 us (2.5%) | 54.79 us (21.4%) | -50.4% |
| `gdp_out.loom` `@timing_gdp_out` | 314.96 us (8.5%) | 275.28 us (9.3%) | -12.6% |
| `att_linked.loom` `@timing_att` | 224.82 us (0.8%) | 224.98 us (0.5%) | +0.1% |
| `route_triple_bench.loom` `@timing_triple_main` | 1193.7 us (5.4%) | 1203.9 us (5.2%) | +0.9% |

The synthetic kernels are 4 workgroups of 256 threads at idle clocks, so they
are latency-bound loop-overhead measurements rather than bandwidth; the
`attend_selected` and routing-triple fixtures contain no eligible loop and
are unchanged within their spread (route triple runs overlap: 1255.9 /
1193.7 / 1191.2 us base vs 1254.6 / 1203.9 / 1191.7 us new).

Instruction mix before -> after (gfx908, `loom-compile
--compile-report=text-details`):

- grid copy: 82 -> 117 instructions, VGPR 8 -> 12; hot loop 4 x
  `global_load_b32` + 4 x `global_store_b32` (4x unrolled scalar) -> 1 x
  `global_load_b128` + 1 x `global_store_b128`, with the 4 x 32-bit accesses
  remaining only in the cold tail.
- grid fma: 115 -> 163 instructions, VGPR 8 -> 16; 2 x 4 `global_load_b32` +
  4 `global_store_b32` -> 2 x `global_load_b128` + 1 x `global_store_b128`.
- `llm.mistral5.gdp.output`: 618 -> 747 instructions (+20.9%), VGPR 11 -> 18,
  occupancy 100%, no spills; global loads 27 x 32-bit -> 3 x 128-bit (+27 x
  32-bit in the tails), stores 8 x 32-bit -> 2 x 128-bit (+8 x 32-bit), vector
  ALU 103 -> 135, scalar ALU 359 -> 431.
- `mistral5.attend_selected`: 1013 -> 1013 instructions, identical packets.
- `allreduce_large_e4.loom` (`@llm.collective.allreduce_large`): 659 -> 659
  instructions; 16 x `global_load_b128` + 16 x `global_load_b32`, 5 x
  `global_store_b128` + 5 x `global_store_b32` before and after. Its hot path
  is already hand-vectorized, and the scalar fallback loops derive
  `write_base + i` and nest a rank reduction, so neither matches.

Production kernels affected (standalone roots of
`/tmp/model_ep4multi10.loom`, `--target=amdgpu:gfx908`, representative
configs; identical compile status before and after):

- Reblocked: `llm.mistral5.gdp.output` (above), `llm.mistral5.add_rows` 104
  -> 144 instructions (loads 9 x 32-bit -> 2 x 128-bit, stores 4 -> 1 x
  128-bit, VGPR 5 -> 12), `llm.mistral5.rms_rows` 312 -> 334 (stores 8 -> 1 x
  128-bit, VGPR 11), `llm.ffn.relu2_bf16_rows` 108 -> 242 (1 x 128-bit load,
  1 x 128-bit store, VGPR 13 -> 26), `llm.ffn.grouped_generic.relu2_rows` 59
  -> 190 (VGPR 13 -> 23), `llm.mistral5.wide_row_serial` 948 -> 1005 (loads
  37 x 32-bit -> 2 x 128-bit, stores 22 -> 1 x 128-bit, VGPR 17),
  `llm.embedding.ordinary_f32_kernel` 1804 -> 1831 (one more 128-bit store,
  VGPR 48).
- Unchanged: `llm.collective.allreduce` (212), `llm.collective.allreduce_large`
  (899 in the model module), `llm.mistral5.gdp.decay` (87), `gemv_q4_0` (362),
  `gemv_q8_0` (304), `head_logits_rows` (1627), `rows_f16`/`rows_bf16` (477),
  `rows_q4_k` (333), `rows_q5_0` (327), `rows_q5_k` (310), `rows_q6_k` (757),
  `rows_q8_0` (228), `mistral5.attend_selected` (1013), `mistral5.publish_bf16`
  (359); the gemv fixture root is likewise 282 -> 282.
- `llm.mistral5.wide_row`, `llm.mistral5.wide_seed` and
  `llm.portable.rows_mixed` do not compile standalone with these configs in
  either compiler (20 / 2 unproven-footprint and one `index.div` divisor
  diagnostic), so the `wide_row`/`rows_mixed` effect is unmeasured; their
  per-thread loops have the admitted shape.

### `s_sleep` for spin-loop backoff (plan item 5, not landed)

Tiny HIP assembly probe (`/tmp/r38_work/r40/vec/sleep_probe.cpp`, `hipcc
--offload-arch=gfx908`, one 64-lane wave, 1000 back-to-back instructions
between `clock64()` reads, MI100): `s_sleep 0` 4,976 cycles, `s_sleep 16`
1,023,984 cycles (1,024 cycles each, exactly the documented 64 x SIMM16),
`s_nop 16` 68,692 cycles; all three launches complete with no error, so
`s_sleep` is a legal user-mode instruction on gfx908 and really parks the
wave. `s_sleep_var` is rejected by the assembler for gfx908. Proposal only:
an `amdgpu.s_sleep` SOPP packet (opcode 14, `0xBF8E0000 | simm16`) behind a
target-neutral hint op that pauses a wave for an approximate clock count,
legalized to `s_nop` where unsupported. The existing spin loops
(`allreduce_large` generation wait, `scf.while` on an atomic load) would
insert it between polls; no timing was taken, so it stays unlanded.

### Rejected variants

- Lane-major load cloning (first build, `/tmp/r38_work/r40/vec/ab_lanemajor`):
  cloning `x[i+k], y[i+k], ...` per lane left multi-source loads in separate
  runs, so only the stores coalesced; fma 12288 improved -9.5% instead of
  -48.5%, fma 49152 -8.1% instead of -50.4%, and `gdp.output` -4.0% instead
  of -12.6%. Access-major cloning replaced it and the litmus tests pin it.
- A 16-byte alignment gate: rejected, because no production buffer argument
  has a provable alignment (every reblocked loop reports
  `alignment_log2 = 0`) and the misaligned-origin differential trials pass.
- A separate tail loop after the main loop fed by a carried exit index (which
  would keep the main loop auto-unrollable): not attempted; it turns the loop
  into a carried-recurrence candidate for `pipeline-scf-for` and needs either
  a division or an extra induction chain to locate the partial group.
- The `kernel.barrier` negative at source-low: a barrier under lane-varying
  loop control is rejected by lowering in any form, so that negative stays a
  pass-level case.

### Caveats

- Static code grows: the complete-group body carries V scalar copies and the
  scalar tail is auto-unrolled 4x like any other small resultless write loop
  (`gdp.output` +20.9%, `relu2_bf16_rows` 108 -> 242, `relu2_rows` 59 -> 190
  instructions). VGPR counts stay small (max 26 on the reblocked production
  kernels, occupancy 100%, no spills), but instruction cache pressure of the
  tails was not measured.
- The reblocked main loop contains the tail loop, so `unroll-scf-for` no
  longer auto-unrolls it: one 128-bit load and store per iteration. The
  microbenchmarks show this is already faster than the 4x unrolled scalar
  loop at idle clocks; a variant that keeps the main loop unrollable is the
  follow-up above.
- Timing for `add_rows`, `rms_rows`, the `relu2` rows kernels and the
  embedding kernel was not measured; only `gdp.output`, `attend_selected`,
  routing triple and the synthetic loops were timed.
- All timings are single-card interleaved A/Bs on the 105 W-capped, idle-clocked
  host under the shared lease; `gdp.output` and routing triple carry 5-9%
  run-to-run spread.

## Round 41 — Library side of items 3, 5 and 6: all-reduce packed; chunked GDN and wave64 GEMV rejected on evidence

Date: 2026-12-27

Scope: the remaining plan items run as four isolated worktrees (three
loom-port worktrees at `6ca4f4a`, one hrx-system worktree at `a3e9e89b83`),
each with a private Bazel output base and one GPU lease, because every
`--device` value of `loom-benchmark` lands on the same physical card here.
Item 4 (grid-coarsening pass, parametric router kernel) was not attempted.

### Item 5, library: packed decode all-reduce (landed)

loom-port `a88e65b` (merged as `1e9bb40`), `lib/kernels/collective/allreduce.loom`
only. One 1024-thread workgroup (was 256). When the element count is a
multiple of four, both data loops move and reduce `vector<4xf32>` packs and
the rank loop is `unroll(4) schedule(interleaved)`, so the peer packs are
issued back to back and folded in ascending rank order; the f32 sum is
bit-identical to the scalar loop, which stays as the fallback. The protocol
(system-scope fences, arrive and generation words, slot layout) is unchanged
in source and assembly. Direct peer reads of the input buffers are out of
scope: the kernel receives only its own buffers and the shared arena.

- Compile report (unspecialized): 212 -> 420 instructions, VGPR 11 -> 28,
  0 spills, static load width 4 -> 16 bytes.
- Served own cost, measured as the last-arriving rank of each call (no peer
  wait): 101.4 -> 64.2 us and 161.9 -> 91.6 us in two of three capture pairs,
  call floor 75 -> 29 us. The pooled per-call time is dominated by
  rank-arrival skew and moved -9%, -22% and +76% across those pairs, so it
  is not the metric this change controls.
- Round 40 matrix captures, rank 0: mean per call 94.4 -> 77.5 us in the
  4437-token prompt (-17.9%) and 85.6 -> 71.1 us over a 64-token decode
  (-16.9%).

### Item 3: chunked GDN (rejected on the stop rule)

`@llm.mistral5.gdp.recurrent_chunk` on loom-port branch `r40-gdn`
(`1810a8d`, kernel and witness only, not merged; the GDP dispatch is
unchanged). Same launch signature as `recurrent_register`; a step is a
(token, update) pair so the recurrence is the standard chunked gated delta
rule with `K^F = sqrt(lambda) k~`, `V^F = v / sqrt(lambda)`; 64-step chunks
with token-unaligned edges; per chunk K/V staging, L2-normalized keys,
log-decay prefix, `T = K~ K~^T`, unit lower-triangular `A = (I + T)^-1` by
16-row block forward substitution, `A (b (v - e^G K~ S))`, outputs and the
state carry. The formulas were re-derived and verified in f64 to 1e-8.

- Numerics vs the serial kernel on gfx908 (10 scenarios: kd 128/64/32,
  updates 3/1, 1..512 tokens, spans not chunk-aligned, three spans with one
  empty): output max relative error 1e-5 to 3e-5, final state max 1.7e-4.
  f32 chunking is exact up to summation order.
- Performance: 0.51x to 0.61x the serial kernel. Served 512-token shape
  4086 -> 7947 us device, 1024 tokens 8270 -> 15728 us. VGPR 236, LDS
  64512 bytes, occupancy 10%, 11188 instructions, no MFMA. An LDS
  microbenchmark shows the row-per-lane design re-streams every key row once
  per output row (about 3.2 MB per chunk per workgroup at 29 B/cycle): it
  is LDS-bound, not VALU-bound.
- What a winner needs: VGPR-resident operands (f16 MFMA with fragment
  staging, numerics quantified) or 2D register tiles near 1 B/FMA. The
  serial kernel stays for every span.

### Item 6: wave64-native gemv_q8_0 (rejected, nothing committed)

- Baseline `llm.portable.gemv_q8_0`: VGPR 60, LDS 13824 bytes (staged
  activation row), occupancy 40%; a serialized 12-step staging loop per
  wave, then two main-loop iterations with lanes 32-63 idle in the second.
- Bound (N=3072, K=3072, 10 MB): HBM floor about 13-15 us device at the
  best measured pattern (0.8-0.9 TB/s); the incumbent takes 29.4 us here and
  reads the tile at 405 GB/s, so it is not bandwidth-bound, and about 390
  wave-instructions per wave rule out VALU. It is bound by its memory issue
  pattern (3.3 KB per-wave streams, ~3x sector-request amplification) and
  serialized latency chains.
- Six variants (one wave per workgroup with four channels; unrolled rounds;
  cooperative step-major reads with an LDS window; balanced half-blocks;
  the same with the activation row in LDS; quarter-granular assignment)
  measured 34.6 to 52.6 us against 29.4 us; none was bitwise identical to
  the incumbent (5.6e-6 rms relative, summation order only).
- A winner needs step-major weight reads, 16-byte-strided activation reads
  and a software-pipelined decode without a CU-wide barrier lockstep.
  Evidence: `/tmp/r38_work/r40/gemv/REPORT.md`.

### Round 40 served matrix

Round 39 final (library `6ca4f4a`, Round 35 `loom-serve`) against Round 40
(library `1e9bb40`, compiler `cac3243cf0`), quiet machine, sequential
single-arm boots in A, B, B, A order. Both boot with `models=4 kernels=1486
compile_errors=0 compile_warnings=0`; the known-answer request is identical
and correct on every rank, and the greedy content hashes are identical on
every probe row.

| | A (2 passes) | B (2 passes) |
| --- | --- | --- |
| short warm-up prompt / decode | 101.3 / 105.4 ms, 28.3 / 29.2 ms/step | 103.9 / 103.9 ms, 28.5 / 28.8 ms/step |
| W5 cold prompt / decode | 4855.7 / 5087.5 ms, 32.1 / 33.3 ms/step | 4973.0 / 5046.7 ms, 32.4 / 32.7 ms/step |
| 17.5k warm-prefix fill / decode | 30401 / 32237 ms, 34.8 / 36.6 ms/step | 31596 / 31995 ms, 35.7 / 35.8 ms/step |
| warmed prompt / decode | 322.9 / 340.2 ms, 34.7 / 36.1 ms/step | 331.1 / 334.6 ms, 35.1 / 35.4 ms/step |

Wall-clock is neutral: B lies between the two A passes on every metric.
Per-kernel device time where both captures kept identical record counts:

| capture | kernel | A | B | delta |
| --- | --- | --- | --- | --- |
| 4437 tokens | collective.allreduce | 94.4 us | 77.5 us | -17.9% |
| 4437 tokens | mistral5.add_rows | 18.9 us | 17.9 us | -5.1% |
| 4437 tokens | every other kernel (convolution, recurrent, sparse attention, topk, macro64, grouped, rms_rows) | | | within 0.6% |
| 64-token decode | collective.allreduce | 85.6 us | 71.1 us | -16.9% |
| 64-token decode | mistral5.add_rows (small-row variants) | 9.3 us | 5.3 us | -43% |
| 64-token decode | ffn.relu2_bf16_rows | 7.6 us | 6.2 us | -17.9% |
| 64-token decode | mistral5.wide_row (three largest variants) | 22.6 / 22.3 / 21.9 us | 22.9 / 22.4 / 22.4 us | +2.5% (sub-microsecond) |

`gdp.output` is unchanged in the served captures (its long-prompt variants
236.5 -> 236.9 us); the Round 40 fixture gain did not reproduce here. The
saved all-reduce time (about 0.4 ms per decode step) reappears as peer wait,
which is why decode does not move. The short and 62-token captures kept
different record fractions in the two arms and are not compared.

### Notes

- Pre-existing and untouched: `//loom/src/loom/pass:builtin_registry_test`
  fails before Round 40 (`pipeline-scf-for` declares 0 options against 1
  schema), and loom-port `sparse_bc_test_execute_x86_task_hardware_test`
  fails before Round 40 (the x86 task driver rejects `kernel.barrier` in
  `mistral5.index_select`).
- A GPU lease wrapper must close its lock descriptor before exec
  (`flock -o`): a Bazel server started under the lease inherited the
  descriptor and held the lease for 2.6 hours with the card idle.

## Round 42 — Kernel-level profile snapshot and bottleneck ranking (no landing)

Date: 2026-12-27

State: Round 40 deployment (`ep4r40`, compiler `cac3243cf0`). Method: fresh
profiled captures of a 16-step decode, a 521-token prompt and a 3181-token
prompt, plus the complete raw Round 35 captures for exact launch counts and
shapes (the decode path and the per-chunk kernel set are unchanged since;
kernels changed in Rounds 39-41 take their current per-launch times from
same-session A/Bs). Every profiled first request includes first-use JIT
specialization, which appears as peer wait inside the collectives, so
collective durations and request walls are not evidence; per-launch compute
durations and shares are. Absolute per-regime totals are within about 10%
of the unprofiled walls (decode 28.5 ms compute of 32-36 ms/step; 512-token
chunk 0.83-0.97 s compute of about 0.79-0.93 s wall).

Decode step, rank 0, 1277 launches, 28.5 ms compute: gemv_q8_0 9.5 ms (33%,
392 x 24 us), grouped_mxfp4_mma_wave64 5.7 ms (20%, 56 x 102 us), then a
tail of about 1230 launches: wide_row 2.1 ms (141 single-workgroup launches
x 14.6 us), allreduce 2.0 ms (28 x 71 us, mostly peer wait), gdp.output
1.4 ms (32 launches of 24 one-thread workgroups, 45 us each), head_logits
1.4-1.5 ms (one launch, 65536 workgroups), relu2_rows 0.8, wide_singleton
0.7, prepare_half 0.6, select_wide_singleton 0.6 (one 512-thread workgroup),
convolution_tiled 0.6, index_layernorm 0.4; 363 launches finish under 8 us
(2.2 ms). Wall exceeds compute by 4-7 ms per step (launch gaps and skew).

512-token prefill chunk, rank 0, 2378 launches, W5 class 0.83 s / W1 class
0.97 s compute: macro64 231-235 ms (24-28%, 398 x 0.58-0.59 ms), GDN
recurrent_register 144 ms (15-17%, 36 x 4.06 ms, serial), grouped experts
128 ms (13-15%, 56 x 1.65-2.36 ms), attention 166 ms at 3.2k (20%) rising to
302 ms at 17.5k (31%: sparse_qk 138, attend_selected 64, index_select 50,
index_scores 44, normalize 6), convolution_tiled 59 ms (6-7%), topk triple
37 ms (4%, 1.2 ms per launch), stage_f32_f16 5.4 ms. index_select (32
single-wave workgroups) and index_scores grow linearly with position
(78 -> 348 us and 78 -> 302 us per launch from the 3.2k to the 17.5k
average).

64-token prefill chunk: 122 ms compute (174.5 ms before Round 39): grouped
34.8 ms (28.5%), macro64 25.8 ms (21%), topk triple 15.4 ms (12.6%), GDN
recurrent 9.9 ms (8%), relu2_rows 8.3 ms, rows_mixed 5.2 ms, head_logits
4.9 ms (one launch), convolution 4.3 ms, macro32 3.4 ms.

Served weighting (Round 40 probes): a 256-token answer is 63% decode on a
3.2k prompt and 96% decode on a warmed 17.5k prefix; the 17.5k prefix fill
itself is 31 s once.

## Round 43 — Grouped MXFP4, staged Q8 GEMV, decode tails, sparse attention (landed)

Date: 2026-12-27

Four loom-port commits integrated into main `gfx908` (all gfx908/sparse/aux
test targets passing before the TP merge):

- `4578c84` grouped MXFP4 GEMV wave64 and 64-row wave64 paths: decode
  2.16-2.26x, prefill 1.42x on the served shapes; 4 new access-sanitized
  witnesses. Decode keeps the `grouped_mxfp4_gemv_wave64` shape (56 launches,
  1.375 ms/step after TP) and prefill uses `grouped_mxfp4_mma_wave64_rows4`
  (56 launches, 83.9 ms per 512-row chunk before Round 45).
- `8bce025` staged four-row Q8_0 decode GEMV: four adjacent output channels
  share one 256-thread workgroup; each 34-byte Q8_0 row is loaded into its own
  LDS slot and the three per-thread activation quarters are reused across the
  four rows. Isolated N=3072 1.20x, N=4096 1.23x, N=9216 1.28x; 8 bitwise
  witnesses (K tails, output tails, inactive rows, guard regions). Practical
  ceiling ~1.6-1.85x from LDS/issue; rejected variants recorded in
  `/tmp/r38_work/r43/gemv2/`.
- `6d10495` decode/prefill tail kernels: `gdp.output` 4.4x decode / 7.7x
  prefill, `wide_row` 1.5-1.9x plus `wide_row_pair` fusion (-28 launches),
  `wide_singleton_logits` 1.6x, `select_wide_singleton_logits` 1.17x,
  `head_logits_rows` rows4 2.05x / rows16 2.12x, `convolution_tiled` 2-4.9x
  prefill, `index_layernorm` 2.5x. Decode launches 1277 -> 1249.
- `6f41f2b` sparse attention/indexer: grouped pass 2.15x at 3.2k and 2.42x
  at 17.5k context (`index_scores` 1.94/2.54x, `index_select` 3.03/6.16x,
  `sparse_qk` 2.71/2.70x, `attend_selected` 1.49 -> 2.15x via split+reduce);
  9 new witnesses.
- Tail-kernel evidence and rejected variants: `/tmp/r38_work/r43/tail/`,
  `/tmp/r38_work/r43/attn/`, `/tmp/r38_work/r43/experts/`.

## Round 44 — Tensor-parallel dense attention and output head (landed)

Date: 2026-12-28. Commit `1ff313f` on `gfx908`
(`04e8a3c` on `r44-tp`).

Changes:
- Shards GDP attention q/k/v/gate/decay/beta/o column projections (and the
  corresponding convolution/state head ranges), sparse attention to four
  local query heads per rank (`sparse_qk4`, `normalize_sparse_qk4`,
  `attend_selected4`, `attend_selected_split4`, `attend_selected_reduce4`
  witness suite), and the 65536-vocab output head across ranks. Greedy uses
  a local argmax plus `argmax_exchange`; the sampled fallback gathers logits.
- Per-layer mixer and MoE routed-latent all-reduces use the shared
  system-coherent collective arena (`allreduce_rows` for mixer rows and
  `allreduce_large` for 512-row chunks, `allreduce` for decode).
- Saves 2,374,046,208 bytes (~2.21 GiB, 13.6%) of replicated dense weights
  per rank per step. Adds 40 mixer + 28 MoE all-reduces per step (68 launches,
  1318 dispatches/step) and 348 `allreduce_large` launches per 512-row
  prefill chunk.

Validation and served result:
- `//lib/platforms/amdgpu/gfx908/testing:all` 10/10,
  `//lib/kernels/mistral5/gdp/testing:scalar_test`, and
  `//lib/kernels/mistral5/testing:gfx908_sparse_witnesses_test` +
  `gfx908_tp_witnesses_test` pass (12/12 without the GDN chunk test).
- 4-rank boot (`model.loombc`, world 4, kernels=2155, compile_errors=0,
  compile_warnings=0) passes the four-rank known-answer and the greedy probe.
  Quiet A/B against Round 40 (`ep4r40`, `r40B1` vs `ep4r44tp`, `r44tp2`):

  | metric | Round 40 | Round 44 TP | change |
  |---|---:|---:|---:|
  | decode W5 cold | 30.9 tok/s (32.4 ms/step) | 56.0 tok/s (17.9 ms/step) | 1.81x |
  | decode 17.5k prefix | 28.0 tok/s | 52.3 tok/s | 1.87x |
  | prefill W5 3.2k | 652 tok/s (4973 ms) | 936 tok/s (3461 ms) | 1.44x |
  | 17.5k prefix fill | 551 tok/s (31.6 s) | 872 tok/s (20.0 s) | 1.58x |
  | warmed prompt (122 tok) | 331 ms | 213 ms | 1.56x |
  | short prompt | 104 ms | 90 ms | 1.15x |

- Greedy content is deterministic across boots for identical requests and
  identical on the short known-answer and 17.5k-prefix rows. Hashes change on
  some 3.2k prompts because TP changes the f32 summation association of the
  sharded projections (deterministic across r44tp/r44tp2/r44chk runs).
- Fresh rank-0 profile of one 512-row prefill chunk: 350.3 ms non-collective
  compute + 149.0 ms collective arena time (348 `allreduce_large` calls).
  Components: grouped experts 83.9 ms (23.9%), GDN `recurrent_register`
  81.5 ms (23.3%), macro64 family 92.4 ms (26.4%), router topk triple
  27.0 ms (7.7%), `rows_mixed` 14.6 ms, `relu2_rows` 13.1 ms, sparse/indexer
  group ~12.9 ms, rest ~23 ms. Decode step: 12.83 ms compute + 2.25 ms
  collective (68 all-reduces) + ~2.7 ms launch/skew gap.

### Rejected in Round 44: f16 MFMA chunked GDP recurrent kernel

Commit `d4e2fd1` on `r44-gdn` (cherry-picked as `246ed96`, then dropped)
implements a 64-step f16->f32 MFMA chunked GDN kernel with f32 MFMA diagonal
inverses and block solve, gated by target gfx908 and shape guards. Isolated
kernel: 512 tokens 4.13 ms serial -> 1.12 ms chunk (3.69x), access-sanitized
chunk-vs-serial witnesses pass the agent's 5e-2 max / 5e-3 RMS relative gate
(served_prefill max 3.94e-2, RMS 2.10e-3). Served 512-row chunk
recurrent_register 81.5 -> 42.2 ms (recurrent_chunk active), but tests with
the merged package show the chunk path breaks served numerics: any prompt
whose packed root is >= 64 rows (47-token prompt padded to t64, 119-token,
W5 3240) produces empty content (8 completion tokens, content "", finish
length), while forcing serial yields the normal response; gating chunk to
layer ordinal 0 still fails, so a single GDN layer breaks the model. Fixture
extensions with high dynamic range show the cause: output error relative to
serial is ~3-4% RMS for state +/-1e4 (`harsh_state`) and V +/-1500
(`harsh_v`), while final state stays ~4e-4; f16 staging of the recurrent
state into `st_phys` and Kn/qn f16 rounding are amplified by the intra-chunk
triangular solve, and real activation magnitudes collapse the model. Rejected
for served use; resumed `r44-gdn` to make the chunked path f32/compensated
precision and re-qualify it. Superseded by the all-f32 chunk in Round 45.

## Round 45 — GDN f32 chunk, narrow/gemv/macro providers, batched routing, expert rows16 (landed)

Date: 2026-12-28. Main `gfx908` commits `cff7bb2` through `4e59454`.

Changes:
- `bb416d2` allreduce row-block autosizing in `lib/programs/mistral5/ffn.loom`:
  row blocks are chosen from `collective_bytes` (16 MiB arena -> 128-row
  blocks, 188 `allreduce_large` calls per 512-row chunk) with a statically
  unrolled eight-slot loop (`scf.for` around kernel launches is rejected by
  registration). W5 3328 ms and 17.5k fill 19.2 s vs base 3429 ms / 19.9 s;
  outputs bitwise identical. Rejected: 64 MiB arena (single 512-row call)
  3348 ms / 19.3 s (no better); 120-workgroup `allreduce_large` variant
  3033 ms / 17.5 s vs 64 workgroups 2961 ms / 17.2 s.
- `cff7bb2` small-batch projection provider (`small_batch.loom`, priority 55):
  rows 2..16 reuse each weight load across live rows via `gemv_batch` with
  generic `gemv` fallback. Deterministic; hashes identical to the TP baseline;
  served probes did not exercise rows < 17 (neutral on the probes).
- Macro Q8 cut `031c4a9` (re-applied after reverting the earlier unguarded cut
  `2d87d3e` via `92bf255`), `7e34a4e` split partial-stride fix for partial N
  tails, and `b303557` clamp for inactive wide A-staging offsets (threads
  512..639). Isolated 512-row shapes 1.48-1.80x, M64 1.21-1.38x; codec gates
  no regressions; isolated determinism 51 wide + 24 narrow tuples x 6 outputs
  single hash; `projection_mma_bc_test` 29 scenarios pass.
- GDP recurrent chunk landed as all-f32 MFMA (`08181a0`, `8e25780`) instead
  of the rejected f16 variant (see Round 44 section): initial 26 scenarios
  with tight gates and deterministic output. `025ecca` fixes zero/underflowed
  decays: real `ssm_a` values reach -2549 so `exp(retention)` underflows to
  exact 0 and `logf(0) = -inf` produced NaN in the chunk solve (45696/49152
  non-finite before the fix, masked by `max(0,nan)`). Decays below 2^-30 use a
  zero barrier with `zc` prefix count and f64 log prefix `gv`; LDS 64,640 B;
  test harness now rejects non-finite values. 30 scenarios pass;
  served_prefill output error vs serial max 3.82e-5, RMS 1.90e-6,
  deterministic. 512 tokens serial 4.096 ms -> chunk 1.326 ms (3.09x), 1024
  tokens 3.14x; served 512-row GDN recurrent 81.5 ms -> chunk.
- `36664f6` router batch-six (`probability_topk_wide_batch6`,
  `project_f32_token_batch6`, `sigmoid_select_wave`), shape-keyed tokens >= 5,
  width <= 4096, width % 256 == 0, groups == 0. Isolated 512x512x3072 topk:
  host 1179.8 -> 583.9 us (2.02x), device 1126 -> 521 us (2.16x); VGPR 76,
  LDS 61,440 B, occupancy 20%; `routing_bc_test` 11 scenarios pass; ids exact,
  weights within 2e-4 / 5e-4; determinism passed.
- `83231b0` narrow-N prefill projection provider (`narrow_rows.loom`,
  priority 45): tags 0/8, N 1..64, K <= 3072, rows 17..512; a
  workgroup-per-row kernel spreads K16 packets over 192 threads and reduces
  four columns per subgroup. Also adds the missing tag-0 case to
  `decode_weights16`: the previous `rows_mixed` tag-0 path returned zeros for
  F32 weights, so `indexer.proj` now computes its real F32 projection instead
  of zero (semantic fix; greedy hashes change vs Round 44). Tag-8 n6
  6.43x (183.9 -> 28.6 us), n18 4.01x (199.4 -> 49.7 us), tag-0 n4 2.88x
  (was zero output); modeled 13.4 -> 2.9 ms/chunk; `narrow_bc_test` 56
  scenarios pass.
- `b613a8a` Q8_0 decode GEMV providers: retained the coalesced four-row staged
  kernel for K=3072 at N>256 and K=2048 at N<2048; added a double-buffered
  1024-element-tile four-row provider for remaining 256-aligned K in
  [256, 4096] (including previously unstaged 768/1536/4096), and a one-row
  provider for N<=256. Interleaved 3-rep A/B host/device: K1536 N3072
  30.44/26.54 -> 21.58/18.06 us (1.41x/1.47x); K768 N3072 21.85/20.56 ->
  16.69/14.60 us (1.31x/1.41x); K4096 N3072 48.08/46.24 -> 40.26/36.54 us
  (1.19x/1.27x); K3072 N18 11.53/12.92 -> 10.16/9.12 us (1.13x/1.42x);
  N6 11.37/12.84 -> 10.08/9.48 us (1.13x/1.35x). Large-N K3072 unchanged.
  Q8 witnesses 8 -> 31 scenarios. Rejected: pairfix2, head_lin, head_pipe,
  non-temporal/guarded stores, parity helper (numerically broken), dynamic
  row-sized LDS slots (rounded to 13312 B, still 4 waves/SIMD), fixed
  K3072-specialized tiled kernel (correct, 449 instr/36 VGPR/70% but slower
  host 34.09 vs 32.71 us at N3072).
- `4e59454` grouped MXFP4 linear MMA widened to 64-column cohorts
  (`grouped_mxfp4_mma_wave64_rows16` in `mma_wave64.loom`/`mma_body.loom`):
  four-wave workgroup, one 16x16 MFMA tile per wave, padded 16x128 activation
  LDS tile, register prefetch of next weight/activation stage, serial scan of
  the bucket's four 16-row slices so empty slices launch no workgroups; gate-up
  kind=4 keeps rows4. VGPR 74, LDS 20,736 B, occupancy 30%, 8 MFMA. Realistic
  fixture (10 rows/expert, occupied=8192), interleaved 5 reps reversed:
  prefill up host 2046.1 -> 1108.1 us (1.85x), device 987.0 -> 485.2 us
  (2.03x); prefill down host 1813.0 -> 1037.2 us (1.75x), device 868.1 ->
  460.3 us (1.89x); decode unchanged (112.2/110.3 -> 112.6/110.2 us).
  3 access-sanitized witnesses added (multi-slice buckets, sparse slice gaps,
  tails, clipped dispatch, extreme-exponent replay); expert scenarios 16 -> 19;
  19/19 repeated determinism trials pass. Risk: synthetic 40 rows/expert
  legacy fixture activates three slices per bucket (prefill up 0.78x, down
  1.04x); served routing ~10 rows/expert reads weights once per bucket.

Validation:
- `//lib/platforms/amdgpu/gfx908/testing:all`,
  `//lib/kernels/mistral5/gdp/testing:{chunk_gfx908_test,scalar_test}`, and
  `//lib/kernels/mistral5/testing:all`: 15/15 test targets pass, including
  `projection_bc_test` 102, `routing_bc_test` 11, `expert_bc_test` 19,
  `projection_mma_bc_test` 29, `gemv_q8_bc_test` 31, `narrow_bc_test` 56,
  GDP chunk 30 scenarios.
- Formatting/access sanitizer checks pass; BUILD files canonicalized
  (`5964593`).

Served result (round-robin A,B,B,A quiet probe; A = Round44 `ep4r44tp`,
B = Round45 `ep4r45h`, 4-rank TP4, all four boots compile_errors=0
compile_warnings=0 and known-answer correct; numbers are means of the two
boots per arm):

| metric | A Round44 TP | B Round45 | change |
|---|---:|---:|---:|
| decode W5 cold | 17.84 ms/step (56.0 tok/s) | 17.33 ms/step (57.7 tok/s) | 1.03x |
| decode 17.5k prefix | 19.01 ms/step (52.6 tok/s) | 18.44 ms/step (54.2 tok/s) | 1.03x |
| prefill W5 3.2k | 3390 ms (956 tok/s) | 2669 ms (1214 tok/s) | 1.27x |
| 17.5k prefix fill | 19.60 s (888 tok/s) | 15.56 s (1119 tok/s) | 1.26x |
| warmed prompt (122 tok) | 210.9 ms | 175.6 ms | 1.20x |
| short prompt | 88.0 ms | 73.4 ms | 1.20x |

Both arms produced identical greedy content hashes across their two boots
(A1=A2, B1=B2 on every slot: warmup_short, three W5 cold prompts, 17.5k warm
prefix and three warmed prompts); boot manifests had 2155 kernels (A) and
2161 kernels (B). B hashes differ from A because Round45 changes numeric
association/fixes: the narrow tag-0 F32 indexer projection fix (previously
`rows_mixed` returned zero), tiled Q8 GEMV accumulation, macro64 wide tiles,
GDN f32 chunking and batched routing weights. B content lengths (1148-1310)
and coherent previews match A qualitatively.

Profile (fresh rank-normalized dispatch capture of `ep4r45h`, same 521-token
`chunk512` prompt, which splits 512 + 9 rows; the profiler retained its first
4096 dispatches per rank, covering both prefill chunks plus only 23 decode
dispatches, so decode is profiled separately. Non-collective compute 332.1 ms,
collective-adjusted 146.2 ms; first-use JIT max outliers replaced as in
Round 42): grouped MXFP4 rows16 68.5 ms (20.6%),
GDN `recurrent_chunk` 57.0 ms (17.2%), small-batch `gemv_batch` (the 9-row
tail chunk) 43.9 ms (13.2%), macro64 family 53.9 ms (16.2%:
macro64 42.3 + split 6.7 + stage 3.9 + reduce 1.0), routing batch6 31.6 ms
(9.5%), `relu2_rows` 20.7 ms (6.2%), generic MXFP4 MMA (tail chunk) 10.7 ms,
`prepare_half_large` 3.7 ms, narrow Q8 2.4 ms, sparse/indexer kernels
~15 ms combined. Collectives over the request: 228 `allreduce_large` + 34
`allreduce` calls, ~146 ms adjusted (still ~PCIe/host-coherent bandwidth
bound). The rows16 capture shows its up path (~50 ms) much slower than down
(~21 ms), consistent with real-weight replay/occupied-slice overhead that
the 10-row fixture does not show; the tail-chunk small-batch cost also stands
out.

Next bottlenecks: fused MXFP4 relu2 + half preparation (active), macro64
family another pass (active), GDN `recurrent_chunk` optimization (active),
collective arena traffic reduction/overlap, tail-chunk small-batch GEMM, and
decode launch/gemv work (17.3 ms/step is still far from 400 tok/s).

## Round 46 — GDN chunk rewrite, fused ReLU²/half, rows16 replay, decode GEMV, macro scale gather (landed)

Date: 2026-12-28. Main `gfx908` commits `50a4534` (ReLU² fusion),
`bab6130` (rows16 replay), `3fc9b81` (decode GEMV), `99a3470` (macro scale
gather/splits), `ffe11d9` (GDN chunk rewrite), and `834e865` (allow fused
ReLU² provider for sharded expert offsets).

Changes and isolated evidence:
- `50a4534` fused grouped-MXFP4 ReLU² + scaled-F16 preparation
  (`lib/platforms/portable/experts/relu2_wave64.loom`): one 256-thread
  wave64 workgroup per grouped row; live rows apply exact
  `@llm.experts.relu2_bf16`, reduce `maxnumf`, derive portable
  `scaled_f16_factors`, write scaled F16 + factors; dead rows write zero F16
  with unit factors, rows outside the clipped prefix untouched. A priority(10)
  provider for `@llm.ffn.grouped_generic.relu2_products` (tag 39, shapes)
  launches up -> fused conversion -> down, removing `relu2_rows` and the
  down `prepare_half_large` launch. Isolated conversion shape G=13184,
  M=512/T=10, F=4096, occupied=8192, 1280 live rows: host p50 1060.4 ->
  240.3 us (**4.41x**), device mean 332.2 -> 85.4 us (**3.89x**); fused
  kernel 19 VGPR, 18 SGPR, 16 B LDS, 100% occupancy, 421 instr. Rejected:
  512-thread variant (245.3/80.0 vs 242.6/79.4 us). The provider originally
  carried `eq(expert_offset, 0)` (copied from gfx11); full TP4 model compile
  failed template selection on runtime expert offsets, so `834e865` removed
  the constraint (the body passes `%expert_offset` through the count/pack
  kernels).
- `bab6130` fast per-block replay for grouped MXFP4 rows16: out-of-window
  E8M0 blocks stage as zero in F16 tiles; per-lane-group stage masks shuffle
  into a per-column replay mask, normal columns remain on the wide MMA path,
  only flagged columns replay. For K<=4096 replay walks set mask bits with
  `scalar.cttzi`, decodes each bad block once per lane, shares it across four
  guarded output rows with `vector.dot2f`, and adds the F32 correction to the
  MMA accumulator; K>4096 keeps the scan fallback. Isolated mixed fixture
  (25% flagged columns, one bad block each): up host 2768.2 -> 1088.7 us
  (**2.54x**), device 1329.1 -> 479.9 us (**2.77x**); down host 3416.3 ->
  1007.8 us (**3.39x**), device 1669.7 -> 441.9 us (**3.78x**). Normal
  fixture neutral (0.99-1.01x); replay-heavy all-bad 1.54-1.63x. Final
  rows16 compile: 1294 instr, VGPR 76, SGPR 56, LDS 20,736 B, 30% occupancy,
  8 MFMA, 0 spills. Rejected: flat stage/group mask loop, LDS mask scratch
  view, scalar `dotf`, unconditional 4-row dots, per-column power-of-two
  rescale.
- `3fc9b81` decode GEMV: grouped MXFP4 GEMV prefetches map rows one ahead
  with hole early-exit, decodes E2M1 nibbles directly to exact F16 codebook
  values, uses `vector.dot2f` against F16 activations and applies block
  scale once after reduction (shared `mxfp4_aligned_parts`). Long-K Q8_0
  `gemv_q8_0_longstaged` handles K>4096 <=12288, 1024-aligned shapes with
  four-row weight blocks staged into four LDS slots and single-pass decode.
  Isolated grouped served shapes: up host 66.28 -> 56.13 us (1.18x), device
  26.35 -> 15.80 us (1.67x); down host 61.75 -> 54.77 us (1.13x), device
  21.66 -> 15.10 us (1.43x); hypergeometric device 1.48x up / 1.47x down.
  Q8 K=12288 N=3072 host 202.08 -> 149.06 us (1.36x), device 173.95 ->
  117.66 us (1.48x); edge K=5120/9216 tails 1.05-1.37x; other served Q8
  shapes unchanged. Compile: grouped up 472 -> 446 instr, 81 -> 64 VGPR,
  occupancy 30% -> 40%; Q8 longstaged 317 instr, 45 VGPR, 52,288 B LDS,
  10% occupancy (LDS), no spills. Numeric report: real-GGUF MXFP4 max
  relative error 7.74e-6 vs f64, new-vs-old 6.52e-6; extreme synthetic
  exponents 1.17e-6; deterministic repeat hashes. Rejected variants G1-G7,
  S1, alternate Q8 long/small kernels.
- `99a3470` macro64 Q8 scale gather + split policy
  (`lib/platforms/portable/mma/macro_tile_wave64.loom`): `gather_q8_scales`
  / `macro64_q8s` and `wide.consume_scales`/`body_scales` gather staged Q8
  scales when weight row stride is 256-byte aligned, rows>=256, grid crowded
  or K>=8192, and scale table <=1,048,576 entries; split policy uses 3
  splits for wide Q8 rows>=256, depth>=2048, 61..80 group tiles to fill 120
  CUs. Isolated q8 M512 K4096 N3072 host 500.0 -> 408.6 us (**1.22x**),
  device 471.1 -> 406.1 us (1.16x); K3072 N1536 host 192.4 -> 169.4 us
  (1.14x); all other served shapes neutral within noise, no K12288/M64
  regression. Compile: macro64 714 instr/38 VGPR/16 AGPR/30 SGPR/30,976 B
  LDS/50% occupancy; macro64_q8s 717 instr/38/16/32/30,976 B/50%; gather 37
  instr/2 VGPR/100%; split 623 instr/44 VGPR/50%. Rejected variants include
  deeper prefetch, unroll(2), non-temporal hints, padded A stride, wider
  stage_f32_f16 packets, wider split sweep.
- `ffe11d9` GDN chunk rewrite (`lib/kernels/mistral5/gdp/chunk.loom`):
  all-f32 MFMA retained with the zero/underflow decay barrier + f64 log
  prefix; added subgroup-shuffle key norms and register prefix scans, key
  column rotation, unrolled shared-LHS kd128 T+p and QK+QS with independent
  accumulator chains/distinct zero-init tiles, fused state update, parallel
  per-wave DUt partials with 256-thread output, interleaved diagonal inverse,
  subgroup-scope intra-wave barriers + fewer solve barriers, and wave0 scan
  overlapped with waves1-3 T/p compute. Isolated 512 tokens: host 1324.8 ->
  850.0 us (**1.559x**, device 1.541x); 1024 tokens host 2634.1 -> 1692.4 us
  (**1.556x**, device 1.573x); tail 65 1.488x, offset/tail 1.531x,
  zero-decay 1.521x, underflow 1.530x. Serial-vs-chunk: 512 tokens 4.797x
  host / 4.881x device; 1024 tokens 4.902x / 4.935x. Final compile: 4079
  instr, VGPR 174, SGPR 72, AGPR 20, LDS 64,640 B, 10% occupancy
  (VGPR-limited), 0 spills, 628 MFMA, 11 exec barriers; baseline 3326
  instr/128 VGPR/8 AGPR/188 MFMA/31 barriers. Rejected: coalesced vector<4>
  loads, 256-thread query norm, SSA fragment-init (miscompile),
  multi-accumulator scf.for (emitter segfault), AGPR add combine, explicit
  epilogue hoist, 32x32x2/chunk32/vd32/8-wave variants.

Validation:
- `//lib/platforms/amdgpu/gfx908/testing:all`,
  `//lib/kernels/mistral5/gdp/testing:{chunk_gfx908_test,scalar_test}`, and
  `//lib/kernels/mistral5/testing:all`: **15/15 test targets pass**.
  Scenario totals: `expert_bc_test` **29**, `gemv_q8_bc_test` **37**,
  `projection_mma_bc_test` **31**, `projection_bc_test` 102,
  `narrow_bc_test` 56, `routing_bc_test` 11, GDP chunk **30**, plus tail and
  sparse/TP witnesses. Access sanitizer, determinism, loom-format,
  buildifier, py_compile checks pass.

Served result (round-robin A,B,B,A quiet probe; A = Round45 `ep4r45h`,
B = Round46 `ep4r46`, 4-rank TP4; all four boots compile_errors=0,
compile_warnings=0, known-answer correct; means of two boots per arm):

| metric | A Round45 | B Round46 | change |
|---|---:|---:|---:|
| decode W5 cold | 17.35 ms/step (57.6 tok/s) | 15.57 ms/step (64.3 tok/s) | 1.11x |
| decode 17.5k prefix | 18.52 ms/step (54.0 tok/s) | 16.44 ms/step (60.8 tok/s) | 1.13x |
| prefill W5 3.2k | 2674 ms (1211 tok/s) | 2312 ms (1401 tok/s) | 1.16x |
| 17.5k prefix fill | 15.58 s (1117 tok/s) | 13.77 s (1265 tok/s) | 1.13x |
| warmed prompt (122 tok) | 171.6 ms | 149.8 ms | 1.15x |
| short prompt | 72.9 ms | 61.9 ms | 1.18x |

Both arms were deterministic across their two boots (all greedy hashes
identical A1=A2 and B1=B2); boot manifests were 2161 kernels (A) and 2153
kernels (B). B content hashes differ from A because Round46 changes
numeric association in the replay/GEMV dot paths, GDN MFMA accumulation and
related kernels; B content lengths (1211-1398) and previews remain coherent.

Next bottlenecks:
Following the Round45 profile plus Round46 isolated deltas, the remaining
hot paths are cross-rank collectives (~120 ms per full chunk, bandwidth-bound
over the host-coherent arena; active investigation of lower-traffic
reduce-scatter/allgather protocols), decode launch/skew gap (~2.9 ms of the
15.6 ms step across ~1280 dispatches) plus the Q8 staged GEMV family
(~2.4 ms/step), the macro64 family (~50 ms/chunk before scale-gather/split),
grouped MXFP4 rows16 replay/up overhead in real-weight exponents, GDN chunk
after the 1.56x rewrite, routing batch6 (~16 ms/chunk), and the small-batch
tail chunk cost (`gemv_batch` 43.9 ms for the 9-row tail in the Round45
capture).
