# MI100/NemoChonk stage 0–4 implementation record

Date: 2026-12-25

Scope: perform the approved stage 0–4 implementation work, validate it with
correctness/build/test evidence, and collect the missing recipe-sampling
W1–W5 acceptance capture. Greedy performance evidence remains the previously
recorded greedy C1 diagnostics in `docs/mi100-4xgmi-evaluation.md`; no new
greedy benchmark was run.

## Stage 0 — baseline and acceptance tooling

- Added `tools/mi100/acceptance.py` and `tools/mi100/acceptance_test.py`.
  - Parses existing `iree-profile` JSONL captures (no GPU execution).
  - Aggregates dispatch count, device ns, mean/min/max dispatch latency,
    per-function share, per-step normalization, dropped-record count, and
    command-buffer totals.
  - Supports rank/session filtering and compares a candidate capture against a
    baseline with explicit dispatch-growth and time-regression gates.
- Existing baseline evidence used by the gate:
  - `docs/mi100-4xgmi-evaluation.md` (implementation, correctness and
    previously recorded served diagnostics).
  - Earlier captures under `/tmp/route_u4/*.stats.jsonl`, including
    `step9_3k_off.stats.jsonl` and `step5_17k_arq3.stats.jsonl`.
- The tool does not submit kernels or generate new measurements.

## Stage 1 — CDNA1 target model and AGPR copy elimination

- Added a CDNA1 LDS bank-service model
  (`amdgpu.lds.cdna1.wave64.b128.{read,write}...`) in
  `loom/py/loom/target/arch/amdgpu/lds_bank_service.py` and selected it for
  `gfx908` in `target_info.py`. This gives gfx908 a target-selected LDS
  service model instead of sharing an implicitly empty selection.
- Added a distinct `LOOM_AMDGPU_MATRIX_WAIT_PROFILE_MFMA_GFX908` wait profile
  and selected it from the `mfma_gfx908` feature profile. The current
  pass-count result-window values mirror the fixed-accumulator CDNA1 contract;
  the profile is kept separate so CDNA1 timing can diverge without coupling to
  CDNA2. Added profile assertions in `matrix_wait_states_test.cc`.
- Added measured CDNA1 dependent-MFMA scheduler latencies for the hot
  contraction shapes in `descriptors/matrix.py`:
  - `v_mfma_f32_16x16x16_f16`: 56 cycles
  - `v_mfma_f32_32x32x8_f16`: 64 cycles
  - `v_mfma_i32_16x16x16i8`: 44 cycles
  - `v_mfma_i32_32x32x8i8`: 64 cycles
  Execution-pass counts are unchanged. Values come from the previously recorded
  `../int8-vllm` MI100 measurements.
- AGPR copy elimination:
  - Matrix results on CDNA1 are cached in the AGPR bank before their VGPR
    adaptation copy.
  - `lookup_or_materialize_agpr_registers` recovers the original AGPR through
    a single result-adaptation copy when a chained contraction uses the
    adapted value.
  - Added `chained_f32_mfma` to `mma_cdna1.loom-test`: the chain now lowers
    with one initial VGPR→AGPR copy, two directly chained MFMAs, and one final
    AGPR→VGPR result copy (no intermediate read/write round trip).

## Stage 2 — issue-pressure and quantized contraction coverage

- Confirmed native CDNA1 packed integer dot lowering for the hardware's fast
  VALU pipes with `packed_dot_gfx908.loom-test`:
  - `v_dot4_i32_i8` and `v_dot4_u32_u8` are emitted from
    `vector.dot4i<s8s8>` / `vector.dot4i<u8u8>` on `amdgpu:gfx908`.
  - This provides the compiler legalization baseline for opt-in W8A8/W4A4
    outer-product paths; strict-NemoChonk numerics remain on the F16/scale-folded
    path.
- Removed hot-loop runtime codec branches from the portable M=1 Q8_0/Q4_0
  decode provider in `vec_decode.loom`:
  - Split block decoding into compile-time-fixed `q8_0` and `q4_0` helpers
    instead of a runtime `scf.if %q4` inside the K-block loop.
  - Added fixed `singleton_q8_0` / `singleton_q4_0` row paths that bypass the
    generic tag dispatch switch for the dedicated decode kernels.
  - Arithmetic order and scale application are unchanged.
- Existing target issue-budget/occupancy reporting remains available through
  `loom-compile --compile-report=text-details` (VGPR/AGPR/LDS/resident-wave
  facts already emitted for gfx908).

## Stage 3 — M=1 specialization and dispatch reduction

- The M=1 Q8_0/Q4_0 dedicated decode providers now have a direct fixed-codec
  path without the generic multi-codec switch or per-block representation
  branch (same change as Stage 2).
- Fused the latent MXFP4 expert output scatter and weighted top-k combine in
  `lib/programs/ffn/latent_relu2_experts.loom`:
  - New `@llm.ffn.latent_grouped_weighted_topk` kernel reads grouped expert
    rows through the forward assignment map in slot order and folds directly
    into the token-weighted output.
  - Removes the intermediate global `slots` allocation and eliminates one
    kernel dispatch per routed-expert layer per step (`group64_scatter_large`
    + `weighted_topk` become one dispatch). Slot order, inactive-row zeroing,
    and invalid-group zero contribution are preserved.
  - Added `gfx908.latent_grouped_weighted_topk` scenario in
    `lib/platforms/amdgpu/gfx908/testing/wave64_fixtures.py` covering active
    and inactive rows, missing/negative group mappings, and slot-order weighted
    summation.

## Stage 4 — sampling policy and output path, acceptance plumbing

- Added `lib/serving/sampling.loom` and exported it as the
  `sampling_policy` serving product (`kSamplingPolicy` in
  `lib/serving/BUILD.bazel`).
  - Validates JSON request policy fields before admission:
    `temperature >= 0`, `0 < top_p <= 1`, `0 <= top_k <= 262208`,
    `0 <= min_p < 1`, and nonnegative integer `seed`.
  - Encodes a canonical 32-byte record (temperature, top_p, top_k, min_p,
    seed, reserved, enabled flag) and `bind_request` copies it into the
    control-state sampling tail. `ordinary_control.encode_epoch` copies that
    record into the metadata sampling area at offset 1804, and the greedy
    policy zeroes the tail for deterministic greedy requests.
- Wired sampling into the shared ordinary output path
  (`lib/programs/output/last_greedy.loom`):
  - `@llm.output.last_policy` computes the logits row, publishes greedy argmax
    through `@llm.output.select_logits_f32`, and launches
    `@llm.output.sample_logits_f32`. The runtime sampling flag check lives
    inside the kernel because a device command schedule cannot encode a
    runtime `scf.if`; greedy-only callers retain `@llm.output.last_greedy`.
  - `sample_logits_f32` implements deterministic seeded sampling, temperature
    scaling, top-k and top-p threshold search, min-p filtering and prefix-sum
    token selection when the metadata flag is set, and is a no-op otherwise.
    The package builder links `kSamplingPolicy` for non-qwen4exp families and
    rebuilt Mistral5/decoder packages use `@llm.output.last_policy`.
- Extended `loom_serve_text_metrics_t` with per-row `verification_steps`,
  `proposed_tokens` and `accepted_drafts`, populated from the existing
  speculative publication path in `lifecycle.c` via
  `loom_serve_text_row_record_speculation`.
- Added `tools/mi100/w1_w5_gate.py` and `w1_w5_gate_test.py` for the
  recorded W1–W5 acceptance gate. It validates a recorded probe JSON's four-rank
  agreement, W5 cold rows, W1 retained-prefix cache hits, and whether the
  sampling policy is recipe sampling or explicitly marked greedy diagnostic.
  The tool validates captured JSON and does not submit requests. Gate evidence:
  `//tools/mi100:w1_w5_gate_test` PASS; the new recipe capture reports
  `accepted: True | recipe_sampling: True | diagnostic_only: False`, while the
  `--allow-greedy-diagnostic` opt-in still reports
  `accepted: True | recipe_sampling: False | diagnostic_only: True` for the
  earlier greedy capture.
- Multi-row/multi-session admission path: relaxed ordinary control/plan
  validation to admit up to 16 resident rows / 32 spans with bounded row
  validation, multi-row state encoding and span-count validation; metadata
  sampling records moved to offset 1804 to avoid per-span option collisions.
  `ordinary_prepare.loom` now emits per-row private view records and scales
  map storage for multiple rows when the recurrent-after-cache layout has
  prefix capacity. Updated `epoch_control_test.cc` for the widened contract.
  Live concurrent multi-row batching remains unvalidated; the recorded
  recipe capture below is C1 four-rank fanout across distinct named sessions.
- Added Mistral5 greedy MTP/speculative acceptance-vector kernel
  `lib/kernels/mistral5/accept.loom` (`@mistral5.accept_greedy_vector`) and
  included it in the Mistral5 assembly. It compares draft prefixes against
  target candidate vectors per row, publishes per-row accepted counts and
  offsets, and emits accepted draft tokens plus the target replacement token.
  Added `gfx908.mtp_accept_vector` correctness scenario covering zero matches,
  partial matches and full matches.
- Added `tools/mi100/final_acceptance.py` and `final_acceptance_test.py`
  combining recorded W1–W5 capture validation across multiple arms with
  optional profile baseline/candidate comparison. It rejects corpus or content
  hash disagreements and reports recipe-sampling versus diagnostic-only status.
  `//tools/mi100:final_acceptance_test` PASS; the recipe capture reports
  `accepted: True | recipe_sampling: True | diagnostic_only: False |
  captures: 1`, while the earlier greedy capture remains diagnostic-only with
  explicit `--allow-greedy-diagnostic` opt-in.
- Added `lib/kernels/mistral5/propose.loom` implementing the deterministic
  anchor-repeat drafter proposal stage body `@mistral5.propose_repeat_anchor`
  and included it in the Mistral5 assembly alongside the acceptance-vector
  kernel. Added `gfx908.mtp_propose_repeat` correctness scenario verifying
  anchor expansion into draft-depth candidate slots.
- Wired public Mistral5 proposal/verification command seams in
  `lib/architectures/mistral5/drafter.loom`: `@loom_port.model.propose` launches
  the proposal kernel and `@loom_port.model.verify_accept` launches the greedy
  acceptance-vector kernel. Added `gfx908.mtp_propose_accept_pipeline` scenario
  executing proposal followed by acceptance on device (full match row and
  immediate mismatch row). The commands are present in the Mistral5 assembly;
  service-side speculative control selection still needs to be enabled in the
  package configuration.
- Wired Mistral5 draft control into the package execution product:
  - `ordinary_control.loom` gained default-disabled speculation hooks for
    epoch encoding, publication and epoch dispatch so ordinary architectures
    remain on the unchanged path.
  - `lib/architectures/mistral5/control_speculation.loom` enables draft
    packages when the prepared control state carries a nonzero depth at offset
    68 (with the propose stage id at offset 64): it encodes compact per-row
    anchors, dispatches `@mistral5_mtp_propose` and `@mistral5_mtp_accept`
    through `runner.execute_6`, transfers accepted counts/token bank through
    feedback slots 1/2, and publishes per-span progress with accepted counts,
    output tokens and proposal counts.
  - `lib/architectures/mistral5/speculative.loom` adds the package stage roots
    `@mistral5_mtp_propose` and `@mistral5_mtp_accept`, configured by
    `@mistral5.mtp.depth`, launching the landed proposal and acceptance-vector
    kernels.
  - Mistral5 preparation admits `0 <= draft_depth <= 15` (bounded by
    prefill capacity), declares the two draft stages with depth configuration,
    stores draft metadata in reserved sampling words (preserved by
    `sampling.loom` `bind_request`), and allocates committed/results/cache/
    table roots for the draft stage buffers.
  - Added `//lib/loom_port/testing:mistral5_prepare_draft_test` verifying stage
    admission, configuration, state metadata and allocation/geometry records,
    and extended `epoch_control_test` with Mistral5 source/bytecode products
    covering draft encoding, publication and proposal/acceptance dispatch.
- Added the Mistral5 target verification producer and recurrent/state
  transaction:
  - Factored the numerical trunk out of `@loom_port.model.execute` into the
    shared `@loom_port.model.trunk`, reused by target execution and the
    speculative verification stage.
  - Bound the target weight root to the `mistral5_mtp_accept` stage during
    preparation and addressed compact proposal anchors by resident row.
  - Added `lib/kernels/mistral5/verify.loom`:
    - `verify_prepare` builds the verification packet for the addressed span
      ordinal, copies the resident page-map slice when pooling is active, and
      initializes the verification row table with the committed recurrent
      anchor and reserved shadow GDP origin.
    - `verify_results_clear` clears the shared results count vector and 16x16
      token bank once before the span loop.
    - `verify_replay_plan` applies output credit, first emitted EOS and
      per-span verification stop records, publishes the accepted count and
      token bank row for that span, and rewrites the replay metadata and
      committed row origin. Per-span accepted counts use `results` words 0..15
      and token rows use the 16x16 bank at +64 bytes; stop records live in
      metadata descriptor rows 16..63 at byte offset 332.
  - `@mistral5_mtp_accept` loops over runtime `span_count` (1..16). For each
    span it runs target trunk pass 1 into the reserved GDP shadow region,
    produces greedy predictions for every candidate position through the
    shared output head, runs acceptance-vector selection under credit/EOS/stop
    limits, and replays only the admitted prefix through trunk pass 2 into the
    committed recurrent origin. The KV tail beyond the new frontier is
    unreachable and overwritten by later positions.
  - Control dispatch uses `execute_6` for proposal and `execute_7` for
    verification/acceptance, and transfers accepted counts from `results`
    offset 0 (slot 1) and tokens from `results` offset 64 (slot 2).
  - `speculation_epoch` admits 1..16 spans; `encode_epoch_stops` copies
    per-span stop records (`count + up to 4 stop ids`, 20 bytes per span) into
    the metadata stop region at byte offset 332.
  - Added gfx908 scenarios `gfx908.mtp_verify_transaction` (shadow
    preparation, credit truncation, result publication and committed-origin
    replay), `gfx908.mtp_verify_eos_stop` (EOS prefix truncation),
    `gfx908.mtp_verify_span_stop` (per-span stop-token truncation) and
    `gfx908.mtp_verify_second_span` (span 1 packet, origin, option and result
    routing). Extended `epoch_control_test` with
    `Mistral5DraftEncoderCarriesMultipleSpansAndStops` covering source and
    bytecode control products and asserting the `execute_6`/`execute_7`
    dispatch arities and feedback slots/lengths.
- Added gfx908 scenario `gfx908.sample_logits_recipe`: the ordinary output
  path's sampling kernel executes with `temperature=1.0`, `top_p=0.95`,
  `top_k=20`, `min_p=0`, `seed=7`, selecting the unambiguous highest-logit
  token. This is a deterministic kernel correctness test, not a W1–W5 serving
  capture.
- Collected the recipe-sampling W1–W5 acceptance capture
  (`/tmp/opt_probe_recipe/results.json`, sha256 `46bff2d144e9e770bee6776bd719d32f30d98b5187b91299dff6eb316d80fbeb`):
  - Rebuilt package `/tmp/pkg-gfx908-recipe-prefix400k6` with
    `loom-port --platform=amdgpu:gfx908 --context-capacity=400000
    --prefill-capacity=512 --serving-world-size=4` using the package tokenizer
    and `mistral5/e3cf896f.jinja` template; `model.loombc` md5
    `308f44b6f4cf1ff80901714be211442a`.
  - Served four ranks (`rows=1`, `max_sessions=1`, prefix cache capacity 2)
    and ran `agents/tmp/nemochonk_recipe_probe.py` with recipe sampling
    (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, per-case seeds)
    on the frozen corpus. All four ranks agreed on content hashes and usage
    for every row.
  - W5 cold: three 3,237–3,241-token prompts, 256 output tokens, all
    `cache_n=[0,0,0,0]`, median ms/step 59.467, median fanout wall 21.854 s.
  - W1: 17,524-token shared prefix warmed once; three measured turns across
    distinct sessions all retained `cache_n=[17408,17408,17408,17408]`, 256
    output tokens, median ms/step 63.622, median fanout wall 16.753 s.
- Final acceptance gate: `//tools/mi100:w1_w5_gate_tool --
  /tmp/opt_probe_recipe/results.json` reports `accepted: True |
  recipe_sampling: True | diagnostic_only: False`, and
  `//tools/mi100:final_acceptance_tool -- /tmp/opt_probe_recipe/results.json`
  reports `accepted: True | recipe_sampling: True | diagnostic_only: False |
  captures: 1`.
- Remaining Stage 4 gaps:
  - The multi-span verification stage and per-span stop propagation are
    exercised by kernel/control/contract tests, but not by a live NemoChonk
    checkpoint draft-serving run. The paged KV map copy in `verify_prepare`
    is also implemented without a paged=true kernel scenario; current gfx908
    coverage uses dense (`paged=false`).
  - The recorded recipe W1–W5 capture is C1 four-rank fanout over distinct
    named sessions; live concurrent multi-row batching with multiple active
    resident rows was not completed/validated. The greedy diagnostics remain
    labelled separately in `docs/mi100-4xgmi-evaluation.md`.

## Validation performed

- `//tools/mi100:acceptance_test`, `w1_w5_gate_test` and
  `final_acceptance_test`: PASS.
- `//tools/mi100:w1_w5_gate_tool -- /tmp/opt_probe_recipe/results.json`:
  `accepted: True | recipe_sampling: True | diagnostic_only: False`.
- `//tools/mi100:final_acceptance_tool -- /tmp/opt_probe_recipe/results.json`:
  `accepted: True | recipe_sampling: True | diagnostic_only: False |
  captures: 1`.
- `//tools/mi100:final_acceptance_tool -- /tmp/opt_probe_ep4w64offc/results.json
  --allow-greedy-diagnostic`: `accepted: True | recipe_sampling: False |
  diagnostic_only: True | captures: 1` (explicit greedy diagnostic opt-in).
- `//loom/py/loom/target/arch/amdgpu:target_info_test`: PASS
- `//loom/py/loom/gen/target/arch/amdgpu:target_info_test`: PASS
- `//loom/py/loom/target/arch/amdgpu:descriptor_integration_test`: PASS
- `//loom/src/loom/target/arch/amdgpu:target_info_test`: PASS
- `//loom/src/loom/target/arch/amdgpu/planning:matrix_wait_states_test`: PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:mma_cdna1`: PASS
- `//loom/src/loom/target/arch/amdgpu/test/source_low:packed_dot_gfx908`: PASS
- `//loom/src/loom/serve/service/text:source_lifecycle_tests` and
  `:source_cache_tests`: build PASS
- `//lib/serving:sampling_policy`: build PASS
- `//lib/serving/testing:epoch_control_test`: 60 tests, PASS (28 runnable
  Mistral5 source/bytecode cases passed, other family parameterizations
  skipped; includes `Mistral5DraftEncoderCarriesMultipleSpansAndStops` and
  asserts `execute_6` proposal / `execute_7` acceptance dispatch).
- `//lib/loom_port/testing:mistral5_prepare_draft_test`: 2/2 PASS.
- `//lib/serving/testing:assembly_contract_test`: 4/4 shards PASS.
- `//lib/platforms/amdgpu/gfx908/testing:all`: 4/4 test targets PASS with
  expert 12 (`latent_grouped_weighted_topk`, `sample_logits_top1`,
  `sample_logits_recipe`, `mtp_accept_vector`, `mtp_propose_repeat`,
  `mtp_propose_accept_pipeline`, `mtp_verify_transaction`,
  `mtp_verify_eos_stop`, `mtp_verify_span_stop`, `mtp_verify_second_span`),
  projection 102, routing 6, projection_mma 20.
- `//lib/architectures/mistral5:{implementation,prepare_library,execution}`,
  `//lib/serving:compiled_assets`, `//lib/loom_port:gguf_model_builder` and
  `//tools/loom-port:loom-port`: build PASS with the sampling policy and
  `@llm.output.last_policy` linked.
- `//lib/platforms/amdgpu/gfx908/testing:all`, `//lib/serving/testing:
  epoch_control_test`, `//lib/loom_port/testing:mistral5_prepare_draft_test`
  and `//lib/serving/testing:assembly_contract_test` were rerun after the
  sampling/last-policy and prepare changes: all PASS.

## Previously recorded benchmark evidence (not re-run)

- 10-commit checkpoint, greedy C1: 17.5k warmed decode 52.420/55.500 ms/step
  vs 76.981/76.214 baseline; W5 cold decode 48.612/52.429 vs 56.668/55.620;
  17,524-token cold fill 43,261.8/48,109.6 ms vs 53,499.1/52,167.5 ms.
- Latest profile decomposition before this change: ~1,426.5 dispatches/step,
  ~50.4 ms/step device time; Q8_0 GEMV family ~40%, grouped MXFP4 experts
  ~21–23%. The new latent-combine fusion removes one dispatch per MoE layer
  (26 layers in NemoChonk), with correctness verified by the new gfx908
  scenario; no new timing claim is made.
- Harness/device floors from earlier captures: ~4.5 µs per-dispatch floor;
  isolated `group64_offsets_large` 25.82→6.81 µs decode; `index_select`
  2,515.0→403.3 µs at 17.5k; `sparse_qk` decode 476.5→84.9 µs; wave64
  expert layer 130.87→34.74 ms p50.
