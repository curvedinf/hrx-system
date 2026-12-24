# Supporting MI100 (gfx908) and 4-way XGMI: evaluation

Date: 2026-12-23

- Fork: <https://github.com/curvedinf/hrx-system> (parent: `ROCm/hrx-system`)
- Source baseline: `main` at `ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b`
  (2026-12-20). Relevant gates were checked in this source tree.
- Runtime probes: published `hrx-loom` 0.3.0 wheel
  (`e2c41a720363911c04606ce0f4417e2d55630352`, 2026-11-21). The source tree
  at `main` has the same target/queue exclusions listed below.
- Model library inspected: `ROCm/hrx-loom-library` at
  `8966651c36f2895cd53ac904e32954f9213a4c55` (current `main`).
- Host: 4x AMD Instinct MI100 (gfx908, ASIC revision 2), 120 compute units
  each, 64-lane waves, 65,536 B LDS/CU, 32 GiB HBM2 each, 105 W socket limit
  (`SOCKET_POWER_LIMIT: 105 W` on PPT0), Linux 7.0.0-38-generic, Mesa 26.0.8.

## Implementation update (2026-12-23, later)

The fork now carries a working gfx908 bring-up for the compiler, `libamdf`,
the runtime HAL, and Loom's portable model path. The evaluation below remains
the gap analysis that drove the work; "not functional today" describes the
pre-bring-up baseline.

### Landed on the forks

- `5620fd0947` `[Loom] Add gfx908 CDNA1 target and descriptors`:
  `amdgpu.cdna1.core` descriptor set, gfx908 target row and occupancy/ISA
  facts, CDNA1 memory coherency/cache controls and atomics, AGPR metadata
  (`AGPR_COUNT`) with fixed-AGPR MFMA operand lowering and VGPR/AGPR bridge
  copies, matrix wait states, and `mma_cdna1.loom-test`.
- `9ce48e7e54` `[libamdf] Admit gfx908 compute queues and HDP remap`: admit
  GC 9.0.8 to the GFX9 compute queue predicate and GC 9.4.1 to HDP remap;
  MI100 topology, compute-storage and queue-plan tests.
- `9d32bb4fe2` `[Runtime] Add GFX908 queue ISA and builtin AQL image`: GFX908
  queue ISA mapping, embedded AQL builtin image, and builtin/queue test
  updates.
- Companion model-path fork: <https://github.com/curvedinf/loom> branch
  `gfx908` (`a6863ef`, `7ff1026`, `25d8cc9`, `20e27c3`):
  `amdgpu:gfx908` portable profile (dense, recurrent, grouped experts, 64-lane
  target bindings and live target `90008` detection); wave64 routing fixes in
  `lib/kernels/routing/{project_f32,sigmoid_topk}.loom` (use
  `target.subgroup.size` for lane strides/workgroup widths rather than
  assuming 32-lane waves); an `iree_vm_invoke` error-return compatibility
  update for newer HRX; and NemoChonk Mistral5 numerical fixes (`20e27c3`):
  `mistral5.gdp_baked_decay` enabled for both fused GGUF layouts whose
  `ssm_a` is already `-exp(A_log)` (confirmed byte-for-byte against the
  safetensors source), GDP key/value/beta decoded from the converter's
  update-major `[householder][head][...]` order rather than head-major, and
  the Mamba2 output gate applied before the per-head RMSNorm as in the
  reference graph. Build it against this fork with
  `--override_module=hrx=/home/curved/hrx-system` (for example
  `--output_base=/home/curved/loom-port-bazel`).

### Hardware and numerical verification on this MI100 host

- Compiler target, descriptor, encoding, matrix planning, and
  `mma_cdna1.loom-test` suites pass on the fork. Two pre-existing hardware
  tests whose fixtures author `amdgpu.target<gfx11-generic>` fail on a live
  gfx908 as expected from their fixture target.
- `libamdf` endpoint-profile, topology, compute-storage, and user-queue tests
  pass; `amdf-info --activate --device=cdna://0` reports device-local memory
  and queue families `0x2e0` (AQL).
- Runtime builtin/family-spec/code-object/identity tests pass;
  `loom-run --list_devices` lists all four `cdna://` and `amdgpu://` MI100
  endpoints; `mfma_smoke.loom` runs natively and matches `4.0`.
- Portable-path golden checks executed on MI100 with
  `loom-test --device=amdgpu://... --target=amdgpu:gfx908`: wide residual
  (7/7 scenarios), GDP (6/6 at the fixture key width and 6/6 at production
  key width 128 after updating the independent oracle/fixture for update-major
  K/V/beta and gate-before-RMSNorm), sparse attention/indexer (4/4), Q8_0
  embedding rows (8/8), portable projection/codec coverage including
  Q8_0/Q8_1/QKV (103/103), wide-head greedy/logits including Q8_0 (12/12),
  and greedy argmax cross-tile tie (1/1). The synthetic NemoChonk MXFP4
  expert fixture (512 experts, top-10, 768x4096 geometry) passes decode,
  512-token prefill, varied-weight and inactive cases on MI100.
- A diagnostic portable routing fixture (512 experts, width 512, top-10
  biased sigmoid, `tokens=1` and `tokens=4`) failed before the routing fixes
  (wrong expert IDs and weights) and passes both cases after them.

### NemoChonk Q4 through the standard Loom path

Checkpoint: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL`,
2 shards). Text-only tensor bytes total 53,363,635,456 B (49.70 GiB): 541
F32, 359 Q8_0, and 52 MXFP4 tensors. It is exported through the standard
`loom-port` GGUF path (Mistral5/Nano architecture: 40 blocks, 8 sparse
attention + 32 GDP recurrent layers, 3 residual streams, 512 experts with
top-10 + shared expert) with `--platform=amdgpu:gfx908
--prefill-capacity=8 --context-capacity=64`.

The GGUF's official 10,060-byte `tokenizer.chat_template` is rejected by
loom-port's template engine (`namespace objects support field access and
defined tests, not JSON values`); the run used the stock
`mistral5/e3cf896f.jinja` fallback template. For a simple user turn with
`reasoning_effort=low` it matches the official prefix; it defaults to `low`
instead of the official `high` and omits the official thinking/tool branches.

Because 49.7 GiB exceeds one MI100's 32 GiB HBM, the serving diagnostic used
one `amdgpu://` device with a fixed `host_numa:0` pool
(`storage.reserved_bytes = storage.committed_bytes = 53,392,953,344` B) on the
61.6 GiB host. Cold activation streams weights from the GGUF into the pool on
the first request; with the final package the first request took 10m14s
end-to-end (`queue_ms = 584070`, 9m44s activation), while later requests reuse
the active pool (about 3-5 s for short greedy prompts). A raw completion
`The capital of France is` generated ` Paris. The capital of Germany is
Berlin`, and a chat request asking `17 + 25` generated
`[THINK]I need to respond only answer 42. Should comply.[/THINK]42` with a
stop token. Timings: diagnostic observation only, not a recipe performance claim
(single MI100, greedy, fixed host pool): first request prompt 20 tokens
5.85 s (~3.4 tok/s), 16 decode tokens 4.51 s (~3.3 tok/s); a warm raw prompt
5 tokens prefill 1.42 s (~3.5 tok/s), 8 decode tokens 1.99 s (~3.5 tok/s);
warm 29-token chat prefill 7.76 s (~3.7 tok/s), 16 decode tokens 4.29 s
(~3.5 tok/s).

### 4-way XGMI NemoChonk and prefix-cache validation (2026-12-24)

The working tree now extends the single-card bring-up above to the 4xMI100
XGMI service path and fixes the shared prefix-cache policy that caused cache
entries to disappear between long-context requests:

- Runtime/package work: a generic sharded model-package contract (`#rankxworld`
  parameter keys, grouped-expert offsets, `--serving-world-size` package
  specialization), multi-device collective/all-reduce injection with a shared
  coherent arena, and Mistral5 package support for sparse-attention KV pages
  and dynamic recurrent checkpoint slots. The Mistral5 provider now admits
  contexts up to its 1,048,576-token training limit (its sparse kernels and
  page map support that range); a package was built for
  `--context-capacity=400000 --prefill-capacity=512 --serving-world-size=4`.
- Prefix-cache policy ported from `int8-vllm` semantics into Loom's serving
  layer: content-keyed exact-token/media lookup with LRU recency and touch on
  hit; no freeze for shared, touched, full-cache, or reincarnated entries;
  pin-before-evict through a spare exchange slot (capacity+1 endpoints) so a
  denied native pin leaves the old entry intact; pending and protected records
  preserved; and capture of final-prefill frontiers after the request enters
  decode. Endpoint accounting was updated through model/source/cache-policy,
  service registry reservation, and server configuration validation.
- Unit/integration gates running on this host: `cache_policy_test`,
  `source_text_prefix_test`, `source_text_prefix_elastic_test`,
  `source_text_service_test`, `source_text_media_test`,
  `source_text_cache_test`, `source_text_admission_test`,
  `source_text_checkpoint_test`, `source_text_checkpoint_elastic_test`,
  `configuration_test`, `model_resolution_test`, and `registry_test` all pass.
  The loom-port model fork builds and its `loom-port` package runner accepts
  the 400k-context Mistral5 package; model-path tests updated for the newer
  HRX raise-receiver VM API pass (`token_policy_test`,
  `stock_chat_template_test`; `padded_attention_test`'s ordinary geometry case
  passes, while its production admission case exceeds the 300s test timeout).
- Live 4-rank serving (one process, four deployment models
  `nemochonk-ep4-r0..r3`, `prefix_cache_capacity=2`, greedy, distinct named
  sessions to force fresh rows through the prefix cache) on this host:
  - 92-token chat prompt: wave 1 cold took about 120.8s including first-use
    weight activation; wave 2 on all four ranks reported `cached_tokens=88`
    (`prompt_n=4`) and finished in about 0.27s.
  - 1,065-token prompt (context512 package, prefill8): wave 1 cold prompt time
    included activation; wave 2 reported `cached_tokens=1024` (`prompt_n=41`)
    on all four ranks.
  - 4,075-token prompt (context400000 package, prefill512): wave 1 reused an
    existing 1,024-token prefix and prefilled 3,051 new tokens in about 63.2s
    prompt time; wave 2 on all four ranks reported `cached_tokens=3584`
    (`prompt_n=491`) and finished in 10.57s wall time.
  - 16,395-token prompt (the same 400k-context package): wave 1 cold on all
    four ranks prefilled 16,395 tokens in 377.0s prompt time with
    `cached_tokens=0`; wave 2 on distinct sessions on all four ranks reported
    `cached_tokens=16384` (`prompt_n=11`, `prompt_ms` about 371-391ms) and
    finished in 0.744s wall time. The server reports `context_length=400000`
    for all four deployments.
  - A full 400,000-token prompt was not run end-to-end; at the measured
    ~43-50 tok/s prefill rate it is a multi-hour cold prefill. These timings
    are diagnostic observations on a power-capped MI100 host, not a recipe
    throughput claim.

### Wave64 cooperative MXFP4 experts (2026-12-24)

The gfx908 expert package now selects a native 64-lane CDNA1 MFMA provider
for the NemoChonk MXFP4 (GGUF tag 39) grouped-expert path instead of the
portable vector-dot fallback:

- Split the portable expert cooperative body into the shared
  `mma_body.loom`, the existing wave32 WMMA provider file `mma.loom`, and a
  new `mma_wave64.loom` whose CDNA1 providers use the 16x16x16 F16/F32 MFMA
  fragment ABI (`vector<4xf16>` A/B and `vector<4xf32>` accumulators per lane).
  `platforms.cc` points the `amdgpu:gfx908` `grouped_experts` capability at
  the new `kPortableCooperativeExpertsWave64` product
  (`//lib/platforms/portable/experts:cooperative_wave64`).
- Generalized the cooperative K-staging loop so every lane of a staging
  subgroup contributes a 32-value K packet (four packet groups on a 64-lane
  wave, stage depth 128 for MXFP4; two groups on wave32), vectorized the
  f16 staging conversion and lossless-scale check, and combined per-group
  loss flags before the f32 wide-dot replay. Fixed unpaired kind 0/5 token
  input indexing in the cooperative body and removed duplicate gate/up
  decoding for unpaired kinds in the portable fallback (`grouped_generic.loom`).
- Added a `gfx908.mxfp4_small_geometry_wave64` hardware scenario to the
  gfx908 wave64 fixtures (kind 5, M=16, G=64, K=96, N=320, X=1) and included
  the wave64 cooperative product in that test. `mma_offline_test` (wave32
  shared body) and `gfx908/expert_bc_test` (2 scenarios) both pass; the
  `loom-benchmark` decode fixture passes its scalar golden with the wave64
  provider active as well.
- Single-layer `loom-benchmark` diagnostic on one MI100 with the synthetic
  NemoChonk geometry (C=512, D=768, F=4096, X=512, T=10, MXFP4):
  portable baseline p50 130.87 ms (up 69.29 ms, down 58.69 ms) -> wave64
  MFMA p50 34.74 ms (up 16.41 ms, down 15.47 ms), about 3.77x faster.
  Decode fixture (C=1) diagnostic kernel totals moved from about 807 us
  (portable up 239 us + down 568 us) to about 546 us in a warm replay
  (up 277 us, down 269 us); the wave64 down launch showed run-to-run
  replay variance on this capped host. These are `loom-benchmark` fixture
  diagnostics, not recipe W1-W5 throughput claims.
- Rebuilt the 400k-context 4-rank package and deployed it to
  `ep4-rank0..3`: all four ranks returned identical coherent text, and a
  635-token prompt from a fresh request hit the retained 512-token prefill
  checkpoint (`cached_tokens=512`, `prompt_n=123`) and returned in 3.05 s
  wall after the first-use weight activation request (104.06 s including
  activation).

### End-to-end validation and served diagnostic (2026-12-24)

The optimized package (`model.loombc` md5
`dc49233e63c3e4b0b7c6c3b1c76085e6`, identical on `ep4-rank0..3`) was booted
with four release models (`rows=1`, `max_sessions=1`, `context_capacity=400000`,
`prefill_capacity=512`, `prefix_cache_capacity=2`, `session_cache_capacity=0`,
`loom_rank=0..3`, `loom_world_size=4`, `loom_collective_bytes=16777216`).

- **Coherence**: all four ranks returned the identical greedy continuation
  `[THINK]I need to respond with the number only. 17+25=42. Respond 42.[/THINK]42`
  (`finish_reason=stop`, 42 prompt tokens, 24 completion tokens, 2.08 s wall).
- **16,395-token prefix-cache probe** (repeated-sentence cache probe, greedy;
  not a real-text benchmark):
  - Wave 1, cold, distinct session: all ranks `cache_n=0`, `prompt_n=16395`,
    prompt times 323,866.7–323,871.6 ms (median 323,870.2 ms; 50.62 tok/s),
    `predicted_n=4`, `predicted_ms=224–230 ms`, fanout wall 324.24 s, identical
    text. The earlier package's corresponding diagnostic was 377,056.6 ms
    prompt time (377.1 s, 43.48 tok/s), so this cold diagnostic is **14.1%
    lower / about 1.16× faster**; the two are separate single runs, not a
    matched-clock A/B.
  - Wave 2, same prompt in a new session: all ranks `cache_n=16384`,
    `prompt_n=11`, prompt times 338.3–343.6 ms, fanout wall 0.695 s, identical
    text.
  - Wave 3, distinct prompt sharing the first 16,384 rendered tokens (trailing
    sentence changed): all ranks `cache_n=16384`, `prompt_n=20`,
    `prompt_tokens=16404`, prompt times 493.3–508.5 ms, fanout wall 0.848 s,
    identical text. This confirms prefix cache reuse across distinct requests
    and long prompts.
- **Real-text served diagnostic** (`agents/tmp/nemochonk_c1_probe.py`,
  gitignored diagnostic harness; frozen source-excerpt corpus from
  `hrx-system` revision `48567cb8b6`, corpus SHA-256
  `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, shared
  prefix SHA-256 `a991e7ea86b6c5a6b2f73387835100237652474d46df282e7decafa4271cebf1`,
  256 output tokens, tools present, one logical request fanned out to all four
  rank models, usage/timings counters):
  - **Why a diagnostic**: the Loom text package is greedy-only (`@greedy`
    request policy accepts `temperature=0`, `top_p=1`, `top_k` 0/1) and the
    deployment is single-row (`rows=1`, `max_sessions=1`), so the vLLM recipe
    sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`) and C12 W1–W5
    accepted arm cannot be run on this service. There is no speculative draft
    or acceptance vector; each decode step emits one token per stream. The
    `dflash_bench.py` runner rejects this package (`use one text deployment,
    one row/session and disabled caches`), and `model_bench.py` is an offline
    seven-buffer epoch runner without the served prefix-cache/collective path.
    All figures below are labelled **greedy C1 diagnostics**, not recipe W1–W5
    throughput claims.
  - **W5-shaped cold runs** (three distinct real-text prompts, 3,237–3,241
    tokens including tools): prompt times 61,017.8 / 64,538.8 / 67,252.3 ms
    (median 64,538.8 ms, spread 6,234.5 ms); per-stream decode 18.011 / 17.923
    / 17.651 tok/s (median 17.923, spread 0.360); ms/step 55.521 / 55.793 /
    56.655 (median 55.793, spread 1.134); TTFT 61.049 / 64.576 / 67.288 s
    (median 64.576 s, spread 6.239); fanout wall 75.215 / 78.811 / 81.743 s
    (median 78.811 s). All ranks identical per run and `cache_n=0`.
  - **Shared 17,500-token real-text prefix, warmed once then warmed decode**:
    cold warm-up prompt 17,524 tokens took 397,346.3 ms prompt time (44.10
    tok/s) and 397.74 s wall for 4 output tokens. Three measured distinct user
    turns (same prefix/tools, new sessions): all ranks `cache_n=17408`,
    `prompt_n=120–123`, prompt times 2,898.5–2,985.9 ms (median 2,949.2 ms,
    spread 87.3), per-stream decode 12.683 / 12.651 / 12.653 tok/s (median
    12.653, spread 0.032), ms/step 78.846 / 79.044 / 79.031 (median 79.031,
    spread 0.198), TTFT 3.013–3.099 s (median 3.062 s), fanout wall 23.181 /
    23.181 / 23.263 s (median 23.181 s). All ranks identical per run.
  - GPU sysfs sampling observed active clocks up to 1502 MHz on this 105 W
    capped host. The isolated wave64 expert-layer gain did **not** translate
    proportionally into full-model prefill: the 16k cold diagnostic improved
    ~1.16×. Only 26 of the 40 blocks carry the 52 MXFP4 expert tensors in the
    NemoChonk checkpoint; the remaining projections, attention/recurrent paths
    and collectives dominate the rest of prefill.
- **Final test gate after live validation**:
  `bazel test --local_test_jobs=1 --nocache_test_results` passed
  `mma_offline_test` (all offline cases), `projection_bc_test` (102 scenarios),
  `routing_bc_test` (2 scenarios), and `expert_bc_test` (2 scenarios including
  `gfx908.mxfp4_small_geometry_wave64`).

### Wave64 MFMA dense projection (2026-12-24)

The prefill profile above showed `llm.portable.rows_mixed` consuming
7,526.6 ms of the clean rank's 8,920.3 ms first 495-token prefill command
buffer (84.4%, 1,896 dispatches). The portable projection composition on
gfx908 now selects a native 64-lane CDNA1 MFMA dense projection provider
instead of that scalar/vector fallback.

- **Implementation** (`hrx-system/.tmp/loom` commit `2dc1471`): new
  `lib/platforms/portable/mma/macro_tile_wave64.loom` stages F16 operands and
  uses 16x16x16 F16/F32 MFMA fragments (`vector<4xf16>` A/B,
  `vector<4xf32>` accumulators per lane); new `dense_composition_wave64` and
  `dense_wave64` products replace the wave32 dense composition on gfx908; the
  `amdgpu:gfx908` platform profile selects `kPortableDenseWave64` and
  early-binds `llm.platform.projection.opaque_mma=1`. The macro32/macro64
  launch templates cover the full composition admission domain; runtime
  `mma.admit` still gates the path. The fused gated-MMA path remains off.
- **Package**: rebuilt with `loom-port --platform=amdgpu:gfx908
  --context-capacity=400000 --prefill-capacity=512 --serving-world-size=4`,
  the existing package tokenizer and the stock
  `mistral5/e3cf896f.jinja` chat template
  (`--chat-template-file`, since the GGUF template is rejected by the Loom
  template engine). Output
  `/home/curved/models/NemoChonk-UD-Q4_K_XL/pkg-gfx908-w64-prefix400k`;
  `model.loombc` md5 `5f00708f1ce022692aa76025df54478b`, identical on the four
  `ep4w64-rank0..3` deployments.
- **Targeted test gate**: `bazel test --local_test_jobs=1
  --nocache_test_results //lib/platforms/amdgpu/gfx908/testing:all` passes
  **4/4**: `projection_bc_test` (102), `routing_bc_test` (2),
  `expert_bc_test` (2), and the new `projection_mma_bc_test` (**20/20**:
  12 direct macro32/macro64 cases, 3 staged packed-activation cases, and 5
  `@llm.projection.matrix` composition cases with `opaque_mma=1`, including
  `m=17` and q4_k). The hardware run uses
  `loom-test --device=amdgpu://0 --target=amdgpu:gfx908 --sanitizer=access`.
- **Live dispatch profile** (separate boot, one 495-token prompt, 4 output
  tokens, all four ranks fanned out): new
  `/tmp/nemo_profile_w64_512.ireeprof` / `.stats.jsonl` (03:24 UTC) versus
  baseline `/tmp/nemo_profile_512.ireeprof` / `.stats.jsonl` (02:56 UTC).
  On the clean rank (session 4, first prefill command buffer):
  - Total dispatch time **8,920.3 ms -> 1,367.2 ms**, dispatches
    **3,339 -> 1,843**.
  - `llm.portable.rows_mixed`: **7,526.6 ms / 1,896 dispatches -> 9.8 ms /
    40 dispatches** (the residual is non-admitted small-row/F32 work).
  - New `llm.portable.mma.macro64`: **417.9 ms / 360 dispatches**.
  - Next largest on the clean prefill buffer: `llm.collective.allreduce`
    327.4 ms (28), `grouped_mxfp4_mma_wave64` 206.5 ms (56) + 16.5 ms (100),
    `probability_topk_wide` 139.0 ms (28), `gdp.recurrent_register`
    115.8 ms (32), `gdp.convolution_tiled` 48.9 ms (96).
  The all-reduce rows on the other three sessions are inflated by the
  first-request activation/queue stagger, as in the baseline capture; use the
  session-4 rows or aggregated statistics, not per-dispatch events from the
  staggering ranks.
- **Served greedy C1 diagnostic A/B** (same frozen corpus
  `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, shared
  prefix `a991e7ea86b6c5a6b2f73387835100237652474d46df282e7decafa4271cebf1`;
  previous `/tmp/opt_probe/results.json` at 02:48:18 UTC versus
  `/tmp/opt_probe_w64/results.json` at 03:21:37 UTC; 256 output tokens,
  tools present, one logical request fanned out to all four ranks). These are
  **greedy C1 diagnostics, not recipe W1-W5 throughput claims**; the
  recipe-sampling C12 accepted arm cannot run on this greedy-only
  `rows=1`/`max_sessions=1` service.
  - **W5-shaped cold** (three 3,237–3,241-token prompts): median prompt
    **64,538.8 -> 9,462.2 ms (6.82x faster)**; median per-stream decode
    **17.923 -> 19.080 tok/s (+6.5%)**; median ms/step **55.793 -> 52.411
    (-6.1%)**; median fanout wall **78.811 -> 22.872 s (3.45x faster)**.
  - **17,524-token shared-prefix cold fill**: prompt time
    **397,346.3 -> 60,662.6 ms (6.55x faster)**; prompt rate
    **44.10 -> 288.9 tok/s**; fanout wall **397.74 -> 61.01 s**.
  - **Warmed 17.5k-prefix decode** (three distinct user turns, all ranks
    `cache_n=17408`, `prompt_n=120–123`): median prompt
    **2,949.2 -> 639.3 ms (4.61x faster)**; median per-stream decode
    **12.653 -> 13.638 tok/s (+7.8%)**; median ms/step **79.031 -> 73.323
    (-7.2%)**; median TTFT **3.062 -> 0.755 s**; median fanout wall
    **23.181 -> 19.440 s (-16.1%)**.
  - Coherence on the new package: all four ranks returned the identical
    greedy answer `[THINK]I need to respond with the number only.
    17+25=42.[/THINK]42` (`finish_reason=stop`, 29 prompt / 20 completion
    tokens). The first request after boot took 83.4 s including initial
    weight activation; it is not a steady-state timing.
- The 4-rank package was served on port 18128 with the same four
  `ep4w64-rank0..3` models and `devices-ep4.json` used for the baseline; the
  profile server used the same package on port 18129. The result is a single
  matched-package A/B on the power-capped 105 W host, not a repeated
  multi-boot statistical sample.

### Two-symbol all-reduce for large prefill (2026-12-24)

After the dense-projection change, the clean 495-token prefill profile showed
`llm.collective.allreduce` as the next largest universal cost (327.4 ms of
1,367.2 ms, 28 dispatches, average 11.7 ms). The collective ran as a single
256-thread workgroup, leaving most of the GPU idle while it copied and summed
the rank slices.

- **Implementation** (`hrx-system/.tmp/loom` commit `ddecf3a`): keep the
  original 256-thread `@llm.collective.allreduce` for small decode
  collectives and add a fixed 1024-thread `@llm.collective.allreduce_large`
  kernel. The Mistral5 FFN selects the large kernel when
  `collective_elements >= 16384`; both kernels use the same shared-arena
  arrival/generation protocol and launch ABI.
- **Rejected variants**: a fixed 1024-thread kernel for every collective
  improved prefill but made the small decode collectives slower in the first
  A/B; a dynamic workgroup-size selection was numerically invalid (the four
  ranks disagreed) and was reverted. The committed two-symbol form keeps the
  original decode path unchanged.
- **Validation**: known-answer request returned the identical greedy answer
  on all four ranks (`[THINK]I need to respond with the number only.
  17+25=42.[/THINK]42`, `finish_reason=stop`, 29 prompt / 20 completion
  tokens). `bazel test --local_test_jobs=1 --nocache_test_results
  //lib/platforms/amdgpu/gfx908/testing:all` passes **4/4** (`projection_bc_test`
  102, `routing_bc_test` 2, `expert_bc_test` 2, `projection_mma_bc_test` 20).
- **Matched served greedy C1 A/B** (same frozen corpus
  `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`;
  control `/tmp/opt_probe_w64control/results.json` at 04:25:11 UTC on the
  committed wave64 package versus all-reduce
  `/tmp/opt_probe_w64ar2/results.json` at 04:19:38 UTC; 256 output tokens,
  one logical request fanned out to all four ranks). These are **greedy C1
  diagnostics, not recipe W1-W5 throughput claims**; recipe-sampling C12
  cannot run on this greedy-only `rows=1` service.
  - **W5-shaped cold** (three 3,237–3,241-token prompts): median prompt
    **10,088.2 -> 8,560.3 ms (15.2% lower)**; median per-stream decode
    **17.944 -> 18.373 tok/s (+2.4%)**; median ms/step **55.730 -> 54.427
    (-2.3%)**; median fanout wall **24.342 -> 22.484 s (-7.6%)**.
  - **17,524-token shared-prefix cold fill**: prompt time
    **64,112.5 -> 55,847.6 ms (-12.9%)**; fanout wall
    **64.468 -> 56.199 s (-12.8%)**.
  - **Warmed 17.5k-prefix decode** (three distinct user turns, all ranks
    `cache_n=17408`, `prompt_n=120–123`): median prompt
    **664.5 -> 618.3 ms (-6.9%)**; median per-stream decode
    **13.070 -> 13.310 tok/s (+1.8%)**; median ms/step **76.512 -> 75.134
    (-1.8%)**; median TTFT **0.781 -> 0.727 s (-6.9%)**; median fanout wall
    **20.284 -> 19.878 s (-2.0%)**.
  - The earlier wave64 baseline probe at 03:21:37 UTC is not the comparison
    point here: the matched control at 04:25:11 UTC ran slower across the
    board (host drift on the 105 W-capped machine), so the matched pair is
    the valid A/B.

### Two-accumulator wave64 macro tiles (2026-12-24)

The first wave64 dense-projection body used 16 one-accumulator waves per
64x64 tile (1024 threads). The wave32 macro body already used two 16x16
accumulators per wave; porting that structure to wave64 halves the threads and
doubles the MFMA work per wave.

- **Implementation** (`hrx-system/.tmp/loom` commit `96a31d7`): the wave64
  `macro.body` now uses 8 waves/512 threads for a 64x64 tile (4 waves/256
  threads for macro32), with two 16x16 result fragments per wave and four MFMA
  per K panel. Staging and launch configurations use the same wave count.
- **Validation**: `bazel test --local_test_jobs=1 --nocache_test_results
  //lib/platforms/amdgpu/gfx908/testing:all` passes **4/4** (`projection_bc_test`
  102, `routing_bc_test` 2, `expert_bc_test` 2, `projection_mma_bc_test` 20).
  The 4-rank known-answer request returned the identical greedy answer on all
  ranks.
- **Served greedy C1 A/B** (frozen corpus
  `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`;
  all-reduce package `/tmp/opt_probe_w64ar2/results.json` at 04:19:38 UTC
  versus two-accumulator macro `/tmp/opt_probe_w64macro2/results.json` at
  05:03:16 UTC; 256 output tokens, one logical request fanned out to all four
  ranks). These are **greedy C1 diagnostics, not recipe W1-W5 throughput
  claims**; recipe-sampling C12 cannot run on this greedy-only `rows=1`
  service. The runs are separate boots on the 105 W-capped host; the
  all-reduce package is the immediately preceding committed state.
  - **W5-shaped cold** (three 3,237–3,241-token prompts): median prompt
    **8,560.3 -> 7,854.2 ms (-8.2%)**; median per-stream decode
    **18.373 -> 18.567 tok/s (+1.1%)**; median ms/step **54.427 -> 53.859
    (-1.0%)**; median fanout wall **22.484 -> 21.634 s (-3.8%)**.
  - **17,524-token shared-prefix cold fill**: prompt time
    **55,847.6 -> 52,237.5 ms (-6.5%)**; fanout wall
    **56.199 -> 52.578 s (-6.4%)**.
  - **Warmed 17.5k-prefix decode** (three distinct user turns, all ranks
    `cache_n=17408`, `prompt_n=120–123`): median prompt
    **618.3 -> 591.9 ms (-4.3%)**; median per-stream decode
    **13.310 -> 13.433 tok/s (+0.9%)**; median ms/step **75.134 -> 74.446
    (-0.9%)**; median TTFT **0.727 -> 0.706 s (-2.9%)**; median fanout wall
    **19.878 -> 19.676 s (-1.0%)**.

### Token-pair router projection for wide expert banks (2026-12-24)

After the two-accumulator macro change, the clean prefill profile still showed
`llm.routing.probability_topk_wide` at **139.8-147.3 ms per chunk** (28 calls,
5.0-5.3 ms each), the largest remaining compute kernel after the dense
projections and the MXFP4 experts. For a bank of more than 256 experts the
fused kernel ran `project_f32_expert_tail`: one workgroup per token, each
wave walking one expert at a time, so every token's workgroup re-read the
whole 6.29 MB router matrix and every expert re-read the token's 12 KB
activation row from global memory.

- **Compiler evidence** (offline:
  `loom-compile <module> --format=amdgpu-hsaco --target=amdgpu:gfx908
  --root=@<kernel> --compile-report=text-details`): the production kernel used
  76 VGPRs, 16 SGPRs and 2 KB LDS with 3 resident waves per SIMD, limited by
  VGPRs. The compiler's CDNA1 model is a pool of 256 VGPR units per SIMD and
  at most 10 waves, so 32 VGPRs buy 8 waves, 64 buy 4, 85 buy 3 and 128 buy 2.
  `dot32` lowers to a chain of 32 dependent `v_fmac_f32`, its 16 loads are
  drained two at a time, and the cross-lane sum is six dependent levels. A
  four-experts-at-a-time projection needs 152 VGPRs and is inadmissible
  (1 resident wave per SIMD).
- **Kernel-level diagnostics** (one idle MI100,
  `loom-benchmark <module> --benchmark=@<name> --device=amdgpu://0
  --target=amdgpu:gfx908 --measure=dispatch_complete`, batch of 4,
  512 tokens x 512 experts x width 3072, p50 per launch, p50-to-p90 spread
  under 0.5%): production **4,832.9 us**; activation row staged in LDS
  3,064.5 us; two experts per step 3,457.3 us; two tokens per workgroup
  **1,989.7 us**; three tokens 1,924.0 us; four tokens 2,372.2 us. Under this
  load the card ran at 1,235 MHz and 91 W.
- **Implementation** (`hrx-system/.tmp/loom` commit `22cc812`):
  `probability_topk_wide_pair` stages both activation rows of a token pair in
  workgroup storage, streams each router row once and selects each live
  token's route from its own logits; a token that is not live holds zeros.
  `project_f32_token_pair` keeps the dot-product order and the subgroup
  reduction of `project_f32_expert_wave`, so the logits are bit-identical.
  The fused `wide_topk` template selects it for router widths up to 4096 and
  keeps the one-token-per-workgroup kernel above that.
- **Validation**:
  `bazel test --local_test_jobs=1 --nocache_test_results
  //lib/platforms/amdgpu/gfx908/testing:all` passes **4/4** (`projection_bc_test`
  102, `routing_bc_test` **6**, `expert_bc_test` 2, `projection_mma_bc_test`
  20). The routing fixture now has an exact host reference for the pair
  projection and three device byte comparisons between the pair and the
  previous projection on full-mantissa inputs (512x512x3072, 5x288x2048,
  3x512x512), all equal. The 4-rank known-answer request returned the
  identical greedy answer on all ranks.
- **In-situ dispatch profile** (`loom-serve
  --device_profiling_mode=queue-events,dispatch-events,executable-metadata`
  then `iree-profile statistics --format=jsonl`; queue events alone carry no
  device timings): 28 routing calls per chunk went from **147.3 / 145.1 /
  139.8 / 139.8 ms** to **72.5 / 72.2 / 70.1 / 69.9 ms** across the four
  sessions (4,993-5,262 -> 2,495-2,590 us per call). The earlier capture used
  a 495-token prompt and this one 417 tokens, so the other kernels also read
  lower; the isolated benchmark above is the matched comparison.
- **Served greedy C1 A/B** (frozen corpus
  `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`;
  two-accumulator macro `/tmp/opt_probe_w64macro2/results.json` at 05:03:16
  UTC versus token-pair routing `/tmp/opt_probe_w64pair/results.json` at
  07:17:38 UTC; 256 output tokens, one logical request fanned out to all four
  ranks; package `pkg-gfx908-w64pair-prefix400k`, `model.loombc` md5
  `e36fe219b41bdd925f3e7e5e3a9e2c81`). These are **greedy C1 diagnostics,
  not recipe W1-W5 throughput claims**; recipe-sampling C12 cannot run on this
  greedy-only `rows=1` service. The runs are separate boots on the 105 W-capped
  host. The response content SHA-256 is identical on **all 8 probe requests**.
  - **W5-shaped cold** (three 3,237-3,241-token prompts): median prompt
    **7,854.2 -> 7,406.7 ms (-5.7%)**; median per-stream decode
    **18.567 -> 18.707 tok/s (+0.8%)**; median ms/step **53.859 -> 53.457
    (-0.7%)**; median fanout wall **21.634 -> 21.082 s (-2.6%)**.
  - **17,524-token shared-prefix cold fill**: prompt time
    **52,237.5 -> 49,488.5 ms (-5.3%)**; fanout wall
    **52.578 -> 49.833 s (-5.2%)**.
  - **Warmed 17.5k-prefix decode** (three distinct user turns, all ranks
    `cache_n=17408`, `prompt_n=120-123`): median prompt
    **591.9 -> 562.2 ms (-5.0%)**; median per-stream decode
    **13.433 -> 13.563 tok/s (+1.0%)**; median ms/step **74.446 -> 73.728
    (-1.0%)**; median fanout wall **19.676 -> 19.484 s (-1.0%)**.
  - The saving matches the kernel mechanism rather than host drift: about
    70 ms per chunk is roughly 490 ms over W5's seven chunks (observed
    448 ms) and 2.45 s over the 17.5k fill's 35 chunks (observed 2.75 s).
- **What did not help, and what is unexplained**: admitting fewer waves per
  SIMD (2 instead of 3) timed the same, and four tokens per tile were slower
  despite halving the router traffic again. Below about 1.6 GB of router
  traffic a fixed cost near 2 ms per call remains unexplained; routing still
  costs about 70 ms per chunk. Under four-rank load the cards ran at a median
  1.15-1.24 GHz and 101-106 W, so clock throttling does not explain it. The
  256-expert-or-fewer path (`project_f32`) has the same one-token-per-workgroup
  structure and has not been measured.

### Expert activation prefetch, an unresolved served re-check, and the Q8_0
### decode kernel limiter (2026-12-24)

After token-pair routing, the per-iteration assembly of the wave64 MXFP4 expert
GEMM (`grouped_mxfp4_mma_wave64`) showed one weight load with an immediate wait
followed by eight serialised `global_load -> s_waitcnt -> ds_write` chains for
the activation packets. A candidate was built, verified at kernel level and then
**not committed**, because its served A/B changed sign with run order. The same
order effect was then found when the token-pair routing commit itself was
re-checked. All served figures in this section are **greedy C1 diagnostics, not
recipe W1-W5 throughput claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, with
identical response content on all 8 probe requests in every run.

- **Expert activation prefetch, implementation** (not committed; patch
  `agents/tmp/route_tune/expert_prefetch_port.patch` and a `git stash` in the
  loom checkout, on top of `22cc812`): the wave64 path requests all eight
  four-value activation packets of a K stage before the weight decode and
  stores them exactly as production does; the original loop remains for wave32.
- **Validation of the candidate**: `bazel test --local_test_jobs=1
  --nocache_test_results //lib/platforms/amdgpu/gfx908/testing:all` passes
  **4/4** (`projection_bc_test` 102, `routing_bc_test` 6, `expert_bc_test` 2,
  `projection_mma_bc_test` 20). The tracked expert fixture's independent oracle
  passes on nine cases (1, 2, 3, 4, 8, 17 and 512 tokens, edge, inactive). In
  one module holding both kernels, the candidate is byte-identical to the
  committed kernel on eight cases (decode, 2, 4 and 8 tokens, prefill partial,
  prefill, edge, inactive).
- **Process error, corrected before any number below**: the first version of
  the helper divided the already-converted source row by the top-k count a
  second time, so with top-k 10 every token 1 to 9 read token 0's
  activations. It failed the oracle on every multi-token case while a byte
  comparison against a clone built from the same ported sources passed. The
  lesson: a byte comparison only counts when the two sides are built from
  different sources, and an oracle has to run on the committed kernel before a
  defect is attributed to it.
- **Kernel-level timing** (one idle MI100, interleaved, six repetitions per
  side, batch of 16, oracle passing in every run): one-token MoE layer
  **952.0 -> 910.7 us (-4.3%)**; 512-token layer **35.60 -> 33.78 ms (-5.1%)**.
- **Served greedy C1 A/B of the candidate, both orders** (separate boots;
  candidate package `pkg-gfx908-w64lhs-prefix400k`, `model.loombc` md5
  `92626ee0481c5794c1cb871418f1c946`, against the committed token-pair package
  `e36fe219b41bdd925f3e7e5e3a9e2c81`):
  - **Candidate first** (candidate 09:15:23-09:18:11 UTC
    `/tmp/opt_probe_w64lhs/results.json`, committed 09:21:14-09:24:10 UTC
    `/tmp/opt_probe_w64control2/results.json`): W5-shaped cold median prompt
    **7,533.2 -> 7,145.6 ms (-5.2%)**, ms/step **54.132 -> 51.731 (-4.4%)**;
    17,524-token cold fill prompt **50,236.4 -> 47,905.6 ms (-4.6%)**; warmed
    17.5k-prefix ms/step **74.528 -> 72.211 (-3.1%)**.
  - **Committed first** (committed 09:25:25-09:28:22 UTC
    `/tmp/opt_probe_w64control3/results.json`, candidate 09:29:58-09:32:59 UTC
    `/tmp/opt_probe_w64lhs2/results.json`): W5-shaped cold median prompt
    **7,583.7 -> 7,932.6 ms (+4.6%)**, ms/step **54.439 -> 55.485 (+1.9%)**;
    17,524-token cold fill prompt **50,702.2 -> 52,199.2 ms (+3.0%)**; warmed
    17.5k-prefix ms/step **75.069 -> 75.959 (+1.2%)**.
  - **Verdict**: not committed. The two orders disagree in sign. The candidate
    package differed by 11% between its own two runs (W5 prompt 7,145.6 and
    7,932.6 ms) while the committed package stayed within 0.9% of itself over
    the same period. The kernel-level gain stands; a request-time gain under
    the four-rank 105 W cap is not demonstrated, and a small regression there
    is not excluded.
- **Re-check of the token-pair routing commit (`22cc812`) in both orders**
  against the two-accumulator macro package
  (`model.loombc` md5 `6d2317f639aba67b336d5f5b7e290dd4`), with a fixed 240 s
  idle pause before the second pair:
  - **Macro first** (macro 09:38:15-09:41:14 UTC
    `/tmp/opt_probe_ep4w64macro2b/results.json`, pair 09:42:47-09:45:50 UTC
    `/tmp/opt_probe_ep4w64pairb/results.json`): pair relative to macro: W5
    prompt **+1.0%**, ms/step **+3.6%**, cold fill prompt **+0.2%**, warmed
    ms/step **+2.4%**.
  - **Pair first** (pair 09:51:16-09:54:12 UTC
    `/tmp/opt_probe_ep4w64pairc/results.json`, macro 09:55:40-09:58:46 UTC
    `/tmp/opt_probe_ep4w64macro2c/results.json`): pair relative to macro: W5
    prompt **-10.6%**, ms/step **-3.9%**, cold fill prompt **-8.4%**, warmed
    ms/step **-2.8%**.
  - **What this does and does not show**: each package varied between its own
    three runs of the day (W5 prompt 7.2% for macro, 7.9% for pair; cold fill
    5.0% and 6.0%), and the sign of the difference followed run position. The
    served gain recorded above for `22cc812` (-5.7% W5 prompt) is therefore
    **unconfirmed**; it is neither reproduced nor refuted at this noise level.
    The kernel-level evidence is unaffected: the routing kernel is 2.4x faster
    in the matched isolated benchmark and faster per call in the in-situ
    profile. The two-accumulator macro commit rests on a single pair of the
    same kind and has not been re-checked.
- **Method consequence**: on this host a single pair of separate boots cannot
  resolve a served effect below about 10%. The cards sat at their 105 W cap
  (median 102-106 W per card in the four runs sampled). In those four runs the
  fastest one, the candidate's first run after about four minutes idle, also
  ran one DPM clock state higher (1,147 against 1,087 MHz median on two
  cards); a later first-position run after a shorter idle did not. The cause
  of the position effect is therefore not established. Commit decisions need
  both run orders or a validated steady-state protocol. The all-reduce
  (-15.2% W5 prompt) and wave64 dense projection changes are far outside this
  band; the two later commits are inside it.
- **Q8_0 decode kernel limiter** (diagnostic, `agents/tmp/route_tune/
  gen_gemv_diag.py`; one idle MI100, single-kernel dispatch timing, batch of
  16, 16 timed iterations, five interleaved repetitions, spread under 2%;
  10:17-10:26 UTC). `llm.portable.gemv_q8_0` serves every one-row Q8_0
  projection and, through the same dot kernel, `head_partial`. Four variants
  keep its launch, row mapping, loop and store and each remove one resource;
  they do not compute the dot product and are unchecked:

  | Variant | K=3072, N=4096 | Share | K=3072, N=9216 | K=3072, N=256 |
  |---|---:|---:|---:|---:|
  | production | 59.7 us (224 GB/s) | 100% | 133.2 us (226 GB/s) | 13.6 us |
  | loads only | 59.7 us | 100% | 130.7 us | 14.1 us |
  | arithmetic only | 27.1 us | 45% | 52.5 us | 9.4 us |
  | no activation loads | 45.7 us | 77% | 89.0 us | 13.1 us |
  | no weight loads | 41.4 us | 69% | 83.8 us | 12.3 us |

  - **Not HBM-bound**: removing the weight loads, the only bytes that must
    come from HBM, saves about a third of the time, and with no loads at all
    the kernel still runs at only about 500 GB/s-equivalent.
  - **Waits add up instead of overlapping**: production is close to arithmetic
    (27 us) plus weight fetch (19 us) plus activation fetch (14 us). Each
    32-lane wave computes one output column and re-reads the f32 activation row
    for every column.
  - **The arithmetic is expensive per weight**: in disassembly each 32 weights
    cost about 177 issued instructions, 64 of them a byte extract plus an
    int-to-float convert, at 83 VGPRs and so 3 resident waves per SIMD.
  - **Why earlier single-change variants gained little** (two columns per wave
    +7-13% at 127 VGPRs; activation row staged in LDS -3 to -9%): each moved
    one term of a sum. A material gain needs both a cheaper per-weight
    operation and overlapped or fewer load waits.
- **Steady-state protocol validation, and re-check of the two-accumulator macro
  commit** (10:33-11:08 UTC; each arm boots, answers the known-answer request,
  runs one complete warm probe pass that is never compared, then the measured
  pass; all-reduce package `model.loombc` md5
  `4b1b767b9e5f144f03573a7b3744bdb5` against macro `6d2317f639aba67b336d5f5b7e290dd4`):

  | Measured pass (medians) | W5 cold prompt | W5 cold ms/step | 17,524-token cold fill | Warmed 17.5k ms/step |
  |---|---:|---:|---:|---:|
  | All-reduce, position 1 (10:37:28-10:40:37 UTC) | 8,783.3 ms | 55.567 | 56,624.1 ms | 76.031 |
  | All-reduce, position 2 (11:04:31-11:07:48 UTC) | 9,465.0 ms | 57.924 | 60,045.7 ms | 77.899 |
  | Macro, position 1 (10:56:45-10:59:52 UTC) | 8,458.5 ms | 56.290 | 55,004.9 ms | 76.649 |
  | Macro, position 2 (10:45:08-10:48:19 UTC) | 8,784.0 ms | 57.479 | 56,475.8 ms | 77.527 |

  Sources: `/tmp/opt_probe_ep4w64ar2s1/`, `ep4w64ar2s2/`, `ep4w64macro2s1/`,
  `ep4w64macro2s2/` (each `results.json`); outputs identical on all 8 requests
  in every pass.
  - **The macro commit (`96a31d7`) holds, at about half the recorded size.**
    Against all-reduce it is **-3.7%** on W5 prompt in position 1 and **-7.2%**
    in position 2; the cold fill is **-2.9%** and **-6.0%**; decode is within
    **+/-1.3%**. The single pair recorded above (-8.2% prompt, -6.5% fill) sat
    at the high end of the position effect.
  - **A warm pass does not remove the position effect.** The same package
    differs between positions: all-reduce +7.8% on W5 prompt and +6.0% on the
    fill, macro +3.9% and +2.7%. The measured pass was 1-7% slower than the
    warm pass on the same boot.
  - **Protocol adopted**: both run orders, a fixed idle (240 s) before every
    arm, accept a change only when both orders agree in sign, and report the
    range. Token-pair routing's served effect remains unresolved under the
    earlier unequal-idle re-check.
- **Bit-identical prototypes of the Q8_0 decode kernel: no gain**
  (`agents/tmp/route_tune/gen_gemv_proto.py`; 11:08-11:26 UTC; one idle MI100,
  interleaved, four repetitions, batch of 16). Three variants are
  **byte-identical to production on six shapes**:

  | K=3072 unless noted | Production | Exact conversion | Weight prefetch | Both |
  |---|---:|---:|---:|---:|
  | N=9216 (30.1 MB) | 136.8 us | -0.2% | +1.3% | +6.5% |
  | N=4096 (13.4 MB) | 61.8 us | +2.5% | +1.9% | +13.7% |
  | N=3072 (10.0 MB) | 48.8 us | +1.8% | +6.2% | +12.0% |
  | K=768, N=3072 | 22.0 us | -0.7% | +13.1% | +22.5% |
  | N=256 | 13.7 us | +3.4% | +3.1% | +1.7% |
  | N=64 | 12.5 us | +3.6% | +5.8% | +4.0% |

  The exact conversion replaces the byte-extract plus int-to-float convert
  with an offset-bias trick (104 full-rate instructions against 32 extracts
  plus 32 converts); the prefetch issues the next block's weight loads before
  the current block's arithmetic and keeps 84 VGPRs. **Neither is faster.**
- **Dense path for the one-row Q8_0 projection: slower** (11:42-11:43 UTC;
  `gen_dense_m1.py`; the merged matrix-core text with its one-row GEMV provider
  removed, so `@llm.projection.matrix` resolves to the dense path; tolerance
  ladders against a float64 host reference, then interleaved timing):

  | K=3072 | Production GEMV | Dense, 16 row slots, 1 active | Dense, 64 row slots, 1 active |
  |---|---:|---:|---:|
  | N=4096 dispatch | 67.9 us | 88.0 us (+30%) | 242.8 us (+258%) |
  | N=9216 dispatch | 150.9 us | 194.1 us (+29%) | 385.0 us (+155%) |
  | N=256 dispatch | 14.3 us | 14.5 us | 198.8 us |
  | Against the reference | passes atol 1e-4, rtol 1e-5 | identical to the GEMV | fails every level (0.1-5% off) |

  With 16 slots the composition routes back to the exact GEMV kernel and adds
  overhead; with all 16 slots active it takes 894.8 us at N=4096. With 64 slots
  it is both slower and wrong against the raw weight layout, with the same
  values when all slots are active. At rows=1 the dense composition returned
  garbage. Switching the Q8_0 decode projection to the matrix-core path is
  closed.
- **Coalesced activation reads: hypothesis refuted** (11:47-11:56 UTC; a
  loads-only variant in which consecutive lanes read consecutive 16-byte
  chunks, eight blocks per wave-iteration, 32 VGPRs and 8 resident waves):
  **82.7 us against production's 59.7 us at N=4096 (1.39x)**, 180.8 against
  133.4 us at N=9216, 18.6 against 13.6 us at N=256. L1 wavefront throughput is
  not the limiter.
- **What the diagnostics do support**: across the variants, dispatch time
  tracks the bytes moved per round through the cache path. Every GEMV wave
  re-reads the whole f32 activation row for its column: about 50 MB per
  N=4096 dispatch against 13.4 MB of weights. With activation loads removed
  the kernel takes 45.2 us, with weight loads removed 41.1 us, with no loads
  27.2 us. The limiter itself is not identified; runtime counters are
  unavailable on this device. Six bit-identical restructures have now been
  measured (two columns per wave, LDS-staged row, exact conversion, weight
  prefetch, both combined, coalesced mapping) and none is faster.
- **Current per-decode-step breakdown** (in-situ dispatch profile of the
  committed package, 29-token prompt, about 11:57 UTC,
  `/tmp/route_u4/dec_pair_t24.stats.jsonl`; the profiler keeps a fixed window,
  so the capture holds the prefill command buffer and the first two decode
  steps, attributed per function by command buffer; all four ranks agree):
  **1,426.5 dispatches and about 50.4 ms of device time per step**.

  | Function | Dispatches per step | ms per step | Share |
  |---|---:|---:|---:|
  | `llm.portable.gemv_q8_0`, every dense projection | 443 | 17.3 | 34% |
  | `llm.portable.experts.grouped_mxfp4_mma_wave64` | 62 | 10.4-11.7 | 21-23% |
  | `llm.mistral5.wide_row` | 159 | 3.25-3.54 | 6.5-7% |
  | `llm.portable.head_partial`, same dot kernel | 1 | 2.78-2.99 | 5.5-6% |
  | `llm.collective.allreduce` | 31 | 2.23-3.76 | 4.4-7.4% |
  | expert-chain auxiliaries (scatter, relu2 rows, prepare-half, offsets, pack, counts) | 217 | 4.9-5.7 | 10-11% |
  | attention and GDP kernels | about 330 | about 6.5 | 13% |

  The per-dispatch floor is about 4.5 us; kernels near it cost about 2 ms per
  step. The Q8_0 GEMV family (projections plus head) is 40% of the step.
- **Multi-column coalesced structure: closed** (16:28-16:44 UTC, one idle MI100,
  four interleaved repetitions, batch of 16). A first run of these kernels
  launched a quarter of the needed workgroups (the grid helper divides by its
  second argument) and reported spurious gains of 32-66%; those numbers are
  void. With the launch corrected:
  - **Order-preserving variant** (`gen_gemv_ord.py`): lane = 4 * block position
    + element group, each block's activations loaded once, coalesced, and used
    for 2 columns; the block loop unrolled by residue so every per-lane partial
    sum keeps production's order, partials exchanged through workgroup memory
    so the subgroup tree sees the same 32 values in the same lanes. It is
    **byte-identical to production on ten shapes** (K=3072 and 768, N from 8 to
    9216) and **slower on every one**: N=9216 **193.3 against 133.3 us (+45%)**,
    N=4096 **99.9 against 59.7 us (+67%)**, N=3072 73.9 against 48.6 us (+52%),
    N=256 27.6 against 13.6 us (+103%).
  - **Unchecked variants without the ordering constraint** (2 or 4 columns per
    wave): also slower on the production shapes, N=9216 152.5 us (+14%) and
    153.6 us (+15%), N=4096 72.3 us (+21%) and 80.9 us (+36%); only the short
    K=768 shape gains 9%.
  - Halving the activation re-reads costs more than it saves once the extra
    accumulators are paid for, and a summation-order change buys nothing. No
    numerics decision is required.

### Long-context decode profiles and the sparse indexer select (2026-12-24)

A direction reset after the kernel experiments above. Re-capturing in-situ
dispatch profiles on the committed package (`22cc812`) corrected the picture:

- **Profile method**: the device profiler ring keeps only the first 4096
  dispatch events per rank unless `--device_profiling_flush_interval_ms` is
  set; with 200 ms the 3.2k and 17.5k captures have 0 dropped records
  (`/tmp/route_u4/step0_3k.stats.jsonl`, `step0_17k.stats.jsonl`).
- **17.5k warmed decode** (6 long steps + 1 short in one buffer, 496.5 ms
  total; per long step about 74 ms): average per step including the short
  step `index_select` 20.44 ms (28.8%), `gemv_q8_0` 13.78 (19.4%),
  `grouped_mxfp4_mma_wave64` 8.50 (12.0%), `allreduce` 5.04 (7.1%),
  `sparse_qk` 3.63 (5.1%), `attend_selected` 3.60 (5.1%), `head_partial`
  2.81 (4.0%), `wide_row` 2.60 (3.7%), `output` 1.43, `relu2_rows` 1.33,
  `group64_scatter_large` 1.22, `normalize_sparse_qk` 0.57, `index_scores`
  0.36. On the six long steps the sparse-attention group (`index_select`
  ~23.9, `sparse_qk` ~4.2, `attend_selected` ~4.2, `normalize_sparse_qk`,
  `index_scores`) is about 33 ms of the 74 ms step: **~45%**.
- **3.2k decode** (4 steps incl. one short): `gemv_q8_0` 14.30 ms/step
  (27.3%), `grouped_mxfp4_mma_wave64` 9.09 (17.4%), `attend_selected` 3.30
  (6.3%), `sparse_qk` 3.24 (6.2%), `allreduce` 3.59 (6.9%), `head_partial`
  2.77, `wide_row` 2.71, `index_select` ~1.2 per step on the three 3.2k
  steps (2.38 ms averaged with the short step). Sparse attention ~13 ms/step
  (~24%).
- **17.5k prefill** (34 chunks, 49.21 s): `macro64` 20.9%, `index_select`
  14.9% (7.32 s), `grouped_mxfp4_mma_wave64` 13.7%, `allreduce_large` 12.5%,
  `recurrent_register` 8.4%, `sparse_qk` 6.5%, `attend_selected` 5.6%,
  `probability_topk_wide_pair` 5.1%.
- **Why `index_select` was slow**: for `tile=1` (decode) it launches one
  workgroup (one 64-lane subgroup) and runs a 32-pass 1-bit radix search:
  each pass re-reads every visible score (`visible` up to 17.5k) with one
  scalar load per lane per iteration (`274` serial loads per lane per pass,
  32 passes). Same kernel also runs in prefill for every 32-row tile.
- **Concurrency**: `rows=4`, `max_sessions=4` in the model document is
  rejected at preparation (`"Mistral 5 requires the 40-block Nano trunk and
  bounded target-only serving"`; `ordinary_prepare.loom` requires
  `rows == 1`), so C2/C4 still cannot be served without a package change.
- **Implementation** (loom checkout, on top of `22cc812`, uncommitted):
  `mistral5.index_select` now runs four 8-bit histogram passes (256-bin
  workgroup histogram in LDS via workgroup-scope atomic adds, rank from a
  descending bin scan, same unsigned key order and remaining-tie count) with
  16-wide vectorized score loads and a masked causal tail; the causal-order
  emission part is unchanged. Compiles to 40 VGPRs, 1024 B LDS, 6 resident
  subgroups/SIMD.
- **Exactness**: bit-identical output to the old kernel on 16/16 cases
  (`/tmp/route_u4/sel_runs/`): visible 1, 2048, 2049, 3200, 4000-4096, 17k,
  32.7k; random/tie-heavy/all-equal/sorted/zero keys; invalid rows; 1, 2, 4,
  8 and 32 rows.
- **Isolated dispatch timing** (one idle MI100, three interleaved
  repetitions, `/tmp/route_u4/sel_time/`): rows=1 visible ~17.5k
  **2,515.0 -> 403.3 us (-84.0%)**; rows=1 visible ~8k 1,166.2 -> 253.1 us
  (-78.3%); rows=32 visible ~8k 1,203.5 -> 254.0 us (-78.9%); rows=1
  visible 4096 550.2 -> 189.8 us (-65.5%).
- **Gate**: `bazel test --local_test_jobs=1 --nocache_test_results
  //lib/platforms/amdgpu/gfx908/testing:all` passes **4/4** (17:32:48-17:33:37
  UTC).
- **Package**: `pkg-gfx908-w64sel-prefix400k`, `model.loombc` md5
  `ec1add81d453d4ecfa449ca283675ea2`, four rank dirs `ep4w64sel-rank0..3`.
- **Fresh in-situ profile** (`/tmp/route_u4/step1_17k_sel.stats.jsonl`,
  17:34-17:36 UTC): 17.5k decode 7-step buffer 496.5 -> 379.2 ms
  (`index_select` avg per step 20.44 -> 3.64 ms); 17.5k prefill
  49.21 -> 42.54 s.
- **Served greedy C1 probe, single arm** (17:40:51-17:43:28 UTC,
  `/tmp/opt_probe_w64sel/results.json`; not recipe W1-W5 throughput):
  17.5k warmed ms/step **73.728 -> 57.141 (-22.5%)**, decode
  **13.563 -> 17.501 tok/s (+29.0%)**, wall **19.484 -> 15.189 s (-22.0%)**;
  17.5k cold fill **49,488.5 -> 45,967.7 ms (-7.1%)**; W5-shaped cold prompt
  7,406.7 -> 7,564.6 ms (+2.1%, within the 7,522-7,990 control range),
  ms/step 53.457 -> 53.238, 18.707 -> 18.784 tok/s, wall 21.082 -> 21.185 s.
  Both-orders fixed-idle validation is in progress.
- **Both-orders fixed-idle served A/B** (`recheck_ab_both_orders.sh
  ep4w64sel ep4w64pair 240`; 17:44:08-18:05:15 UTC; four separate boots, one
  probe each, 240 s idle pause between the two orders; outputs content
  SHA-256 identical across all four arms on all 8 probe requests):
  | Arm (position) | 17.5k warmed ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64selb` | 57.996 | 17.242 | 15.418 | 47,615.9 | 7,919.6 | 54.104 |
  | committed (2) `ep4w64pairb` | 77.186 | 12.956 | 20.397 | 53,354.7 | 8,158.0 | 56.818 |
  | committed (1) `ep4w64pairc` | 74.602 | 13.404 | 19.714 | 50,493.7 | 7,564.9 | 54.045 |
  | new (2) `ep4w64selc` | 58.613 | 17.061 | 15.582 | 48,711.6 | 8,050.1 | 54.954 |
  - **New vs committed, position 1 / position 2**: 17.5k warmed ms/step
    **-22.26% / -24.06%** (tok/s **+28.63% / +31.69%**, wall -21.79% /
    -23.61%); 17.5k cold fill **-5.70% / -8.70%**; 17.5k warmed prompt
    -10.92% / -12.54%; W5 prompt +4.69% / -1.32%, W5 ms/step +0.11% / -3.28%
    (within the run-position spread).
  - **Position effect on the committed package**: p2 vs p1 +3.46% on 17.5k
    ms/step, +5.67% on the fill, +7.84% on W5 prompt. The new package was
    steadier (+1.06% ms/step, +2.30% fill, +1.65% W5 prompt).
  - The ~22-24% long-context decode gain and ~6-9% fill gain agree in both
    orders and are far outside the position noise; accepted as the fifth
    committed optimization.

### Sparse attention decode split and four-wide attend packets (2026-12-24)

Follow-up to the indexer select, on top of `e34da1d` (the sixth committed
optimization). All served figures are **greedy C1 diagnostics, not recipe
W1-W5 throughput claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, with
identical response content on all 8 probe requests in every arm.

- **Targets from the E2 profile** (`/tmp/route_u4/step1_17k_sel.stats.jsonl`,
  17:34-17:36 UTC): on a 17.5k warmed decode step (~54 ms/step in that
  buffer), `sparse_qk` was 0.499 ms/call at 8 calls/step (~4 ms/step) and
  prefill `attend_selected` 0.699 ms/call (3.04 s over 4,352 calls).
- **Implementation** (`lib/kernels/mistral5/sparse_attention.loom`):
  - `mistral5.sparse_qk` now launches 8 z-workgroups when `tile < 8`
    (decode tile=1 has only 16 head workgroups) and keeps the old grid for
    prefill tiles. The visible slot count is partitioned across z with the
    quotient/remainder distribution (first `leftover` splits get one extra)
    and each workgroup walks its range strided by the subgroup width. Every
    slot writes its own `weights[tile_row, head, slot]`, so the split is
    exact; the stored slot uses an in-range assume for the vectorizer.
  - `mistral5.attend_selected` uses four-value packets (`vector<4xi16>` /
    `<4xf32>`, `decode_bf16_packet4`) instead of eight-value packets, 64
    packets instead of 32, so all 64 lanes of the subgroup are active rather
    than half. Per-column accumulation order is unchanged.
- **Exactness**: old-vs-new byte compare on the device, outputs equal:
  - `sparse_qk`: **8/8** cases (`/tmp/route_u4/spqk_runs/`): decode capacities
    2,600 with visible ~2,048 / 800 / 801 / 3,000; prefill `rows=32, tile=32`
    capacity 3,000; invalid rows (`nrows=2 < rows=4`); `tile=8` boundary.
  - `attend_selected`: **7/7** cases (`/tmp/route_u4/att_runs/`): decode
    visible 2,048 / 800 / 801 / 3,000; prefill `rows=32, tile=32` full and
    partial; invalid rows.
  - Gate: `//lib/platforms/amdgpu/gfx908/testing:all` **4/4** (18:09:04-
    18:09:53 UTC).
- **Isolated dispatch timing** (one idle MI100, three interleaved
  repetitions, batch 16, `dispatch_complete` p50):
  - `/tmp/route_u4/spqk_time/`: decode `tile=1` **476.5 -> 84.9 us
    (-82.2%)**; prefill `tile=32` 1,339.8 -> 1,339.5 us (unchanged).
  - `/tmp/route_u4/att_time/`: decode `tile=1` 373.5 -> 372.8 us (-0.2%,
    latency-bound); prefill `tile=32` **678.6 -> 612.7 us (-9.7%)**.
- **In-situ profile** (`/tmp/route_u4/step2b_17k_spq.stats.jsonl`,
  18:14:07-18:16:15 UTC) against the E2 profile:
  - Both captures report 3,952 dropped records: every decode operation's
    sample count falls by ~11% (50 calls vs 56 for 7 steps), i.e. the last
    ~0.8 unflushed decode step is missing; per-call timings are comparable,
    absolute 7-step totals are not. Prefill has the full 62,662 samples.
  - Per call: decode `sparse_qk` **0.499 -> 0.084 ms (-83.1%)**, about
    **-3.3 ms/step** at 8 calls/step; decode `attend_selected` unchanged
    (0.4905 -> 0.4964 ms); decode `index_select` unchanged (0.455 -> 0.454).
    Prefill `attend_selected` **0.699 -> 0.609 ms (-13.0%)**, ~-0.39 s over
    the fill; prefill `sparse_qk` unchanged per call (0.835 -> 0.853);
    `macro64` 10,427 -> 10,435 ms unchanged. Prefill total 42.54 -> 43.98 s
    (+3.4%) is entirely `allreduce_large` run variance (4.17 -> 5.53 s;
    baseline capture read 6.18 s).
- **Package**: `pkg-gfx908-w64spq-prefix400k`, `model.loombc` md5
  `cafa83d6f72ae99343c53c1af23b17a7`, rank dirs `ep4w64spq-rank0..3`.
- **Cumulative check against the pre-E2 package** (`recheck_ab_both_orders.sh
  ep4w64spq ep4w64pair 240`; 18:17:17-18:37:58 UTC; archived results
  `/tmp/opt_probe_spq_vs_pair_{b,c}` and `_ctrl_{b,c}`): this compared E2+E1
  against the pre-E2 base, not E1 alone. New vs control at position 1 / 2:
  17.5k warmed ms/step **53.741 / 55.435 vs 74.865 / 76.888 (-28.22% /
  -27.90%)**; tok/s 18.608/18.039 vs 13.357/13.006; 17.5k fill 45,839.4 /
  47,909.9 vs 50,350.4 / 52,642.4 ms (-8.96% / -8.99%); W5 ms/step 50.189 /
  52.002 vs 54.335 / 56.436 (-7.63% / -7.86%); W5 prompt +0.09% / -1.00%.
  Outputs content-identical across all 4 arms on 8/8 requests.
- **Direct E1-vs-E2 both-orders A/B** (`recheck_ab_both_orders.sh ep4w64spq
  ep4w64sel 240`, control = committed E2 `ec1add81...`; 18:38:26-18:58:30
  UTC; arms: new p1 `ep4w64spqb` 18:39:48-18:42:27, control p2 `ep4w64selb`
  18:43:48-18:46:35, 240 s idle, control p1 `ep4w64selc` 18:51:53-18:54:30,
  new p2 `ep4w64spqc` 18:55:50-18:58:29; outputs content-identical across
  all 4 arms on 8/8 requests):
  | Arm (position) | 17.5k ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | 17.5k prompt ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64spqb` | 55.457 | 18.032 | 14.775 | 48,320.7 | 512.183 | 7,987.9 | 52.000 |
  | E2 (2) `ep4w64selb` | 59.110 | 16.918 | 15.718 | 49,677.8 | 518.087 | 8,244.5 | 55.771 |
  | E2 (1) `ep4w64selc` | 56.901 | 17.574 | 15.125 | 45,836.3 | 489.903 | 7,510.7 | 52.864 |
  | new (2) `ep4w64spqc` | 55.391 | 18.053 | 14.754 | 47,962.5 | 504.696 | 7,941.3 | 51.959 |
  - **New vs E2, position 1 / position 2**: 17.5k warmed ms/step **-2.54% /
    -6.29%** (tok/s +2.60% / +6.71%, wall -2.32% / -6.13%); 17.5k fill
    +5.42% / -3.45%; 17.5k prompt +4.55% / -2.58%; W5 prompt +6.35% /
    -3.68%; W5 ms/step -1.63% / -6.83%.
  - **Position effect**: control p2 vs p1 +3.88% ms/step, +8.38% fill, +5.50%
    W5 ms/step, +9.77% W5 prompt; the new package was position-stable (-0.12%
    ms/step, -0.74% fill, -0.08% W5 ms/step). Both orders agree decode is
    faster; position 2 is the clean normal-clock comparison and matches the
    profiled ~-3.7 ms/step, while position 1's E2 control ran an anomalously
    fast first boot (its fill 45.8 s is below every prior E2 fill of
    47.6-49.7 s). The bit-identical `sparse_qk` split and `attend_selected`
    packets are accepted as the sixth committed optimization, with the
    position-1 caveat recorded.
- The direct E1-vs-E2 result files were later preserved under
  `/tmp/route_u4/archive_e1_ab/` before those tag names were reused for E3b.

### Expert activation prefetch and rejected paired-SwiGLU staging (2026-12-24)

Universal grouped-expert follow-up on top of `d164c72` (the seventh committed
optimization). All served figures are **greedy C1 diagnostics, not recipe
W1-W5 throughput claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, with
identical response content on all 8 probe requests in every arm.

- **Rejected paired-SwiGLU staging split**: an E3 attempt moved MXFP4 `up`
  weight staging from subgroup 0 to subgroup 1 (and published gate/up loss
  flags per subgroup) so paired `gate_up` launches decode both weights in
  parallel. It passed the side-by-side oracle and byte checks (5/5 and 5/5)
  and gate 4/4, but isolated timing was neutral/slower (decode +0.1%, prefill
  +0.3%, partial +0.3%; `/tmp/route_u4/e3_time/`). Reason confirmed: latent
  ReLU2 experts use `kind=0` (down) and `kind=5` (up), not paired `kind=4`,
  so that staging path never runs on NemoChonk. Patch reverted; not committed.
- **Implementation (wave64 expert activation prefetch)** in
  `lib/platforms/portable/experts/mma_body.loom`: one lane loads one
  four-value activation packet for its row of the 16-row slice; the eight
  packets of a 128-K stage are requested together before weight decode and
  consumed unchanged by the wave64 stores below. Wave32 keeps the original
  loop. Patch: `agents/tmp/route_tune/expert_prefetch_port.patch`.
- **Exactness**: side-by-side module against the saved baseline golden
  (`/tmp/route_u4/e3b_expert_tune.loom` built from
  `/tmp/route_u4/expert_checks_baseline.loom`): **5/5 byte-identical** pair
  checks and **5/5 golden oracle** checks (decode, prefill, prefill_partial,
  edge, inactive; `/tmp/route_u4/e3b_runs/`, 19:04:52-19:05:29 UTC).
  Gate `//lib/platforms/amdgpu/gfx908/testing:all` **4/4** (19:07:28-
  19:08:15 UTC).
- **Isolated dispatch timing** (`/tmp/route_u4/e3b_time/`, 19:05:33-19:07:13
  UTC, 3 interleaved repetitions, batch 16, `dispatch_complete` p50):
  decode **959.3 -> 915.6 us (-4.6%)**; prefill **35,905.6 -> 34,276.9 us
  (-4.5%)**; prefill_partial 831.7 -> 815.8 us (-1.9%).
- **Package**: `pkg-gfx908-w64lhs2-prefix400k`, `model.loombc` md5
  `3449bc009dc3cfdc1d51103612d49ec9`, rank dirs `ep4w64lhs2-rank0..3`.
- **In-situ 17.5k profile** (`/tmp/route_u4/step3_17k_lhs2.stats.jsonl`,
  19:09:02-19:11:11 UTC): again 3,952 dropped records (same missing ~0.8
  unflushed decode step), per-call comparison against
  `/tmp/route_u4/step2b_17k_spq.stats.jsonl`: `grouped_mxfp4_mma_wave64`
  per call decode **0.1633 -> 0.1479 ms (-9.4%)**, prefill **3.5716 ->
  3.2952 ms (-7.7%)**. Per-call `gemv_q8_0` also drifted -2.6% (clock
  variation); `macro64` unchanged (10,435 -> 10,466 ms); diagnostic only.
- **Both-orders fixed-idle served A/B** (`recheck_ab_both_orders.sh
  ep4w64lhs2 ep4w64spq 240`; control = committed E1 package `cafa83d6...`;
  19:11:37-19:31:13 UTC; arms: new p1 `ep4w64lhs2b` 19:12:58-19:15:27,
  control p2 `ep4w64spqb` 19:16:46-19:19:24, 240 s idle, control p1
  `ep4w64spqc` 19:24:45-19:27:16, new p2 `ep4w64lhs2c` 19:28:37-19:31:12;
  outputs content-identical across all 4 arms on 8/8 requests):
  | Arm (position) | 17.5k ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | 17.5k prompt ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64lhs2b` | 52.758 | 18.955 | 14.059 | 44,836.8 | 478.701 | 7,375.4 | 49.118 |
  | E1 (2) `ep4w64spqb` | 55.288 | 18.087 | 14.728 | 47,730.9 | 504.544 | 7,905.0 | 51.881 |
  | E1 (1) `ep4w64spqc` | 53.521 | 18.684 | 14.261 | 45,307.1 | 485.203 | 7,432.7 | 49.811 |
  | new (2) `ep4w64lhs2c` | 54.362 | 18.395 | 14.491 | 47,270.9 | 500.095 | 7,807.3 | 50.952 |
  - **New vs E1, position 1 / position 2**: 17.5k warmed ms/step
    **-1.43% / -1.68%** (tok/s +1.45% / +1.70%, wall -1.41% / -1.61%);
    17.5k fill **-1.04% / -0.96%**; 17.5k prompt -1.34% / -0.88%; W5
    prompt -0.77% / -1.24%; W5 ms/step **-1.39% / -1.79%**.
  - **Position effect**: control p2/p1 +3.30% ms/step (+5.35% fill); new
    p2/p1 +3.04% ms/step (+5.43% fill). Every metric improves in both
    orders by ~1-1.8%, consistent with a -4.5% expert-kernel gain on the
    ~15-17% expert share; accepted as the seventh committed optimization
    (fifth universal kernel vs two Mistral5-specific ones).

### Parallel vectorized allreduce_large and rejected kernels (2026-12-24)

Universal collective follow-up on top of `347e8a1` (the eighth committed
optimization), plus two rejected universal candidates. Served numbers are
**greedy C1 diagnostics, not recipe W1-W5 throughput claims**, on the frozen
corpus `db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`,
with identical response content on all 8 probe requests in every arm.

- **Rejected `macro64` Q8 staging split**: splitting the 128 sixteen-value
  weight-staging tasks into 512 four-value tasks passed gate 4/4 but was
  slower on 7 interleaved kernel reps (19:33:14-19:33:30 UTC,
  `/tmp/route_u4/e4_time/`): 491.76 -> 566.94 us (+15.29%) at
  512x4096x1024 and 273.40 -> 301.06 us (+10.12%) at 512x768x4096. Cause:
  the original 128 tasks occupy 2 of the 8 waves, leaving 6 waves to execute
  MFMA while those 2 wait on weight loads; using all 8 waves serializes
  staging and adds 4x address/scale-load overhead. Reverted.
- **Rejected router triple**: three tokens per workgroup
  (`project_f32_token_triple` / `probability_topk_wide_triple`) passed
  bitwise pair-vs-triple checks on 512x512x3072 and 5- and 7-token tails
  (`/tmp/route_u4/route_triple_runs/`, 19:42:24-19:42:25 UTC) and gate 4/4,
  but isolated timing (`/tmp/route_u4/e4r_time/`, 19:42:31-19:42:39 UTC,
  5 reps) was only 2,409.3 -> 2,319.9 us (-3.7%, ~0.2% of prefill): with
  120 CUs the slowest CU still processes 6 tokens (pair 3 waves x 2; triple
  2 waves x 3). Patch saved at `/tmp/route_u4/router_triple.patch`; reverted.
- **Rejected row-per-workgroup `group64_scatter_large`**: replacing the
  element-per-thread scatter with one 256-thread workgroup per assignment
  (single active/map computation, vector<4xf32> row copy/zeroing) passed
  direct old-vs-new bitwise checks on decode/prefill/edge shapes and gate
  4/4, and improved isolated scatter (57.68 -> 42.49 us, -26.3% on the
  prefill shape) and the 3k in-situ scatter (71.75 -> 29.73 us/call in the
  112-call CB; content hashes identical). However, both-orders fixed-idle
  served A/B against committed E4 (20:30:42-20:49:45 UTC) showed a small
  consistent decode regression: 17.5k ms/step +0.88% / +0.68% and W5
  ms/step +0.87% / +0.61% at position 1/2, prefill neutral, outputs
  content-identical on 8/8 requests. Rejected; patch saved at
  `/tmp/route_u4/scatter_row_rejected.patch`.
- **Implementation (`lib/kernels/collective/allreduce_large.loom`)**:
  - One workgroup x 1024 threads -> 64 workgroups x 256 threads (16,384
    threads) so copies and sums run across the whole device.
  - Vectorized `<4xf32>` write and reduce loops with scalar fallback when
    `elements % 4 != 0`; per-element rank addition stays r=0..world-1.
  - Each workgroup reads its own rank's slice from the local input buffer
    instead of the shared arena, cutting shared-arena reads from 4E to 3E
    per rank while preserving the exact accumulation order (0 + s0 + ...).
  - Each workgroup adds one to a dedicated arrival counter (control slot 1)
    after its system release fence; the last arrival publishes the shared
    generation slot 16. Slot 0 remains decode `allreduce`'s arrival counter;
    the first attempt shared slot 0, deadlocked after mixed decode calls
    (3k smoke timeout at 19:51:59 UTC), and was fixed.
- **Validation**: 3k smoke capture (`/tmp/route_u4/step4_3k_arq3.stats.jsonl`)
  completed with matching content hashes (`1fea7fa033172621`,
  `854881cb0acac7b5`) and 0 dropped records; in-situ `allreduce_large`
  4.5237 -> 4.0003 ms/call (-11.6%; macro64-normalized -11.1%). The 17.5k
  profile (`/tmp/route_u4/step5_17k_arq3.stats.jsonl`) also completed with
  matching prompt/warmed hashes but reported 5.3618 vs 4.7004 ms/call
  (+14.1% raw, 4,320 dropped records); it conflicted with the 3k profile and
  was resolved by the served A/B. Gate 4/4 (20:00:12-20:01:00 UTC).
- **Package**: `pkg-gfx908-w64arq3-prefix400k`, `model.loombc` md5
  `a31efd6fc764167ff42f8db1974075e5`, rank dirs `ep4w64arq3-rank0..3`.
- **Both-orders fixed-idle served A/B** (`recheck_ab_both_orders.sh
  ep4w64arq3 ep4w64lhs2 240`; control = committed E3b package `3449bc00...`;
  20:01:27-20:20:52 UTC; arms: new p1 `ep4w64arq3b` 20:02:42-20:05:11,
  control p2 `ep4w64lhs2b` 20:06:31-20:09:08, 240 s idle, control p1
  `ep4w64lhs2c` 20:14:22-20:16:51, new p2 `ep4w64arq3c` 20:18:18-20:20:51;
  outputs content-identical across all 4 arms on 8/8 requests):
  | Arm (position) | 17.5k ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | 17.5k prompt ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64arq3b` | 53.299 | 18.762 | 14.195 | 44,428.8 | 475.524 | 7,266.8 | 49.722 |
  | E3b (2) `ep4w64lhs2b` | 54.701 | 18.281 | 14.573 | 47,477.7 | 504.903 | 7,853.0 | 51.331 |
  | E3b (1) `ep4w64lhs2c` | 52.603 | 19.010 | 14.017 | 44,836.5 | 475.865 | 7,341.3 | 48.982 |
  | new (2) `ep4w64arq3c` | 54.117 | 18.479 | 14.414 | 46,043.2 | 492.703 | 7,577.3 | 50.733 |
  - **New vs E3b, position 1 / position 2**: 17.5k fill **-0.91% / -3.02%**;
    17.5k prompt -0.07% / -2.42%; W5 prompt **-1.02% / -3.51%**; decode
    17.5k ms/step +1.32% / -1.07%, W5 ms/step +1.51% / -1.17% (kernel not
    changed on decode; within position noise).
  - **Position effect**: control p2/p1 +3.99% 17.5k ms/step, +5.89% fill,
    +4.80% W5 ms/step, +6.97% W5 prompt; new p2/p1 +1.53% ms/step, +3.63%
    fill, +2.03% W5 ms/step, +4.27% W5 prompt.
  - All four prefill metrics improve in both orders (~1-3%), decode is
    neutral within noise, and outputs are bit-identical on every request;
    accepted as the eighth committed optimization (sixth universal kernel).

### Two-phase allreduce_large and rejected local-barrier arrival (2026-12-24)

Universal collective follow-up on top of `db27edc` (the ninth committed
optimization). Served numbers are **greedy C1 diagnostics, not recipe W1-W5
throughput claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`, with
identical response content on all 8 probe requests in every arm.

- **Implementation (`lib/kernels/collective/allreduce_large.loom`)**: for
  vector-aligned widths, phase 1 writes each rank slice as before; barrier 1
  publishes generation + 1; phase 2 has each rank reduce one contiguous quad
  chunk (rank order 0..world-1 preserved; local slice from input) into its
  own arena slice and local output; barrier 2 publishes generation + 3 (odd
  jump keeps the double-buffer slot alternating); phase 3 copies the other
  ranks' reduced chunks into local output. Shared-arena traffic drops from
  4E to 3E per rank; the non-multiple-of-4 scalar path keeps the E4
  single-barrier reduction.
- **Exactness**: 3k smoke capture (`/tmp/route_u4/step7_3k_arq4.stats.jsonl`,
  0 dropped records) completed with baseline content hashes
  (`1fea7fa033172621`, `854881cb0acac7b5`). Gate 4/4 (20:55:33-20:56:23
  UTC). Package `pkg-gfx908-w64arq4-prefix400k`, md5
  `8c51c526bc2a590e7dd3ad1dee9f7c42`, rank dirs `ep4w64arq4-rank0..3`.
- **In-situ 3k profile**: `allreduce_large` **4.0003 -> 3.3590 ms/call
  (-16.0%, macro64-normalized ~-17%)**; 168-call CB total 672.1 -> 564.3 ms;
  28-call buffers 0.5601 -> 0.4937 and 1.6840 -> 1.3431 ms.
- **Both-orders fixed-idle served A/B** (`recheck_ab_both_orders.sh
  ep4w64arq4 ep4w64arq3 240`; control = committed E4 package `a31efd6f...`;
  20:56:31-21:15:30 UTC; arms: new p1 `ep4w64arq4b` 20:57:45-21:00:13,
  control p2 `ep4w64arq3b` 21:01:26-21:03:59, 240 s idle, control p1
  `ep4w64arq3c` 21:09:13-21:11:40, new p2 `ep4w64arq4c` 21:12:56-21:15:29;
  outputs content-identical across all 4 arms on 8/8 requests):
  | Arm (position) | 17.5k ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | 17.5k prompt ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64arq4b` | 52.937 | 18.890 | 14.096 | 43,537.0 | 468.888 | 7,117.4 | 49.337 |
  | E4 (2) `ep4w64arq3b` | 54.262 | 18.429 | 14.451 | 46,015.3 | 493.149 | 7,578.6 | 50.913 |
  | E4 (1) `ep4w64arq3c` | 52.494 | 19.050 | 13.981 | 43,508.3 | 468.489 | 7,094.0 | 48.952 |
  | new (2) `ep4w64arq4c` | 54.205 | 18.448 | 14.437 | 45,838.5 | 487.516 | 7,541.1 | 50.756 |
  - **New vs E4, position 1 / position 2**: 17.5k fill +0.07% / -0.38%;
    17.5k prompt +0.09% / -1.14%; W5 prompt +0.33% / -0.49%; W5 ms/step
    +0.79% / -0.31%; 17.5k ms/step +0.84% / -0.10%.
  - Position effect: control p2/p1 +3.37% ms/step, +5.76% fill, +4.01% W5
    ms/step, +6.83% W5 prompt; new p2/p1 +2.40% ms/step, +5.29% fill, +2.88%
    W5 ms/step, +5.95% W5 prompt.
  - The -16% kernel-level reduction is verified and bit-identical, but the
    served wall effect is below the position noise (prefill geometric mean
    slightly favorable, about -0.1 to -0.5%; decode neutral/noise). Accepted
    as the ninth committed optimization on the verified kernel reduction and
    non-regressive served result, recording that the served wall gain is not
    resolved; seventh universal kernel vs two Mistral5-specific ones.
- **Rejected local-barrier arrival variant**: replacing 64 per-workgroup
  system arrival atomics with per-rank device-scope counters plus one system
  arrival per rank made `allreduce_large` **3.3590 -> 4.7406 ms/call (+41%)**
  in the 3k profile at similar macro64 clock (0.8817 vs 0.8837, 4,960
  dropped records). Reverted before packaging further.

### Router triple and 10-commit quality validation (2026-12-24)

Tenth committed optimization on top of `b25467d`, reaching the 10-commit
checkpoint with **8 universal kernels : 2 Mistral5-specific kernels** (the
4:1 ratio). Served figures are **greedy C1 diagnostics, not recipe W1-W5
throughput claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`.

- **Implementation (`lib/kernels/routing/{project_f32,sigmoid_topk}.loom`)**:
  - `project_f32_token_triple` stages three activation rows per workgroup,
    loads each router row once, and computes three independent dot32
    accumulators. A three-iteration token loop inside the group loop caps
    live vector registers (the initial straight-line version needed 136
    VGPRs on 2048-wide tail specializations, over the 128-VGPR limit;
    the loop version passes all specializations).
  - `probability_topk_wide_triple` is dispatched for wide routers
    (`width <= 4096`) with `tokens >= 5`; grid `ceil(tokens/3)` replaces
    `ceil(tokens/2)`, cutting router-matrix rereads by 33%. Per-token dot
    order and subgroup reduction are unchanged.
- **Validation**: direct pair-vs-triple bitwise checks passed on
  512x512x3072 and 5-/7-token tails (`/tmp/route_u4/route_triple_runs/`);
  isolated pair/triple timing median 2,409.3 -> 2,319.9 us (-3.7%;
  `/tmp/route_u4/e4r_time/`, 5 reps). Gate 4/4 (21:20:11-21:20:58 UTC).
  Package `pkg-gfx908-w64tri-prefix400k`, md5
  `6807816aa505b0d9b8a7698c18aa94d7`, rank dirs `ep4w64tri-rank0..3`.
- **10-commit thorough output-quality validation**: both-orders comparison
  of final `ep4w64tri` against the pre-loop baseline package `ep4w64pair`
  (md5 `e36fe219b41bdd925f3e7e5e3a9e2c81`), using
  `recheck_ab_both_orders.sh ep4w64tri ep4w64pair 0`
  (21:22:12-21:38:22 UTC; arms: final p1 `ep4w64trib` 21:23:28-21:25:54,
  baseline p2 `ep4w64pairb` 21:27:09-21:30:11, baseline p1 `ep4w64pairc`
  21:31:24-21:34:29, final p2 `ep4w64tric` 21:35:42-21:38:21):
  - **All 8 frozen probe requests have byte-identical `content_sha256`
    across all 4 arms** (warmup, 3 W5 cold prompts, 17.5k fill, 3 warmed
    17.5k requests), with identical corpus and shared-prefix hashes.
  - **Known-answer coherence**: all 4 arms returned the identical correct
    answer on all four ranks (`[THINK]I need to respond with the number
    only. 17+25=42. Respond 42.[/THINK]42`, sha `d085963076de7bb2`).
  - Because each commit was validated bit-identical at kernel level, the
    final package is byte-for-byte equal in greedy output to the pre-loop
    package across every request; this exact textual equality is stronger
    than a tolerance-based perplexity/KLD gate. Standard int8-vllm recipe
    W1-W5/C12 sampling workloads still cannot run on this greedy
    single-session Loom deployment (documented in Remaining gaps).
  - **Cumulative served performance vs pre-loop baseline** (greedy C1
    diagnostics; p1/p2 arms): 17.5k warmed ms/step **52.420 / 55.500 vs
    76.981 / 76.214 (-31.9% / -27.2%)**; 17.5k cold fill 43,261.8 / 48,109.6
    vs 53,499.1 / 52,167.5 ms (-19.1% / -7.8%); W5 ms/step 48.612 / 52.429
    vs 56.668 / 55.620 (-14.2% / -5.7%); W5 prompt 7,047.3 / 7,956.0 vs
    8,181.5 / 7,923.6 ms.
- Committed as the tenth optimization (`93071f8`), completing the first 10-commit quality checkpoint.

### Parallel expert-offset scan (2026-12-24)

Post-checkpoint universal optimization on top of `93071f8` (the eleventh
committed optimization; AITER `moe_sort_quant` parallel-cumsum pattern).
Served figures are **greedy C1 diagnostics, not recipe W1-W5 throughput
claims**, on the frozen corpus
`db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb`.

- **Implementation (`lib/kernels/experts/assignment_grouping.loom`)**:
  replaced the serial per-thread prefix in `group_offsets` (every active
  thread re-summed up to X-1 expert counts, O(X^2) global loads) with flat
  `-1` zeroing loops, one coalesced padded-count load per expert into
  workgroup LDS, a 9-stage double-buffered Hillis-Steele inclusive scan
  (X<=512, supports 32/128/256-thread launchers), exclusive offsets from
  `inclusive[e-1]`, and occupied total `inclusive[X-1]`. Integer sums and
  all map contents are unchanged.
- **Exactness**: direct old-vs-new bitwise fixture (`/tmp/route_u4/offsets_bench.loom`)
  passed on decode (1x128xT10), prefill (512x128xT10), X=288 and X=32
  across all five outputs (offsets, inverse, forward, tiles, occupied;
  `/tmp/route_u4/offsets_runs/check_*.json`, 21:44:15-21:44:16 UTC).
  Gate 4/4 (21:41:59-21:42:46 UTC).
- **Isolated timing** (5 interleaved reps, batch 16, 21:44:21-21:44:25 UTC):
  `group64_offsets_large` decode **25.82 -> 6.81 us (-73.6%)**; prefill
  **36.43 -> 10.64 us (-70.8%)**.
- **Package**: `pkg-gfx908-w64off-prefix400k`, md5
  `2bb4e876bc5a2a9ea1eae9410c3e27e5`, rank dirs `ep4w64off-rank0..3`.
- **3k in-situ capture** (`/tmp/route_u4/step9_3k_off.stats.jsonl`, 0
  dropped records, content hashes identical): decode offsets
  **26.60 -> 6.84 us/call (-74.3%; total 2.98 -> 0.77 ms over 4 steps)**;
  full-prefill 53.22 -> 41.14 us/call (-22.7%).
- **Both-orders fixed-idle served A/B** (`recheck_ab_both_orders.sh
  ep4w64off ep4w64tri 240`; control = committed 10-commit package
  `6807816a...`; 21:46:46-22:05:36 UTC; arms: new p1 `ep4w64offb`
  21:47:55-21:50:22, control p2 `ep4w64trib` 21:51:37-21:54:10, 240 s
  idle, control p1 `ep4w64tric` 21:59:22-22:01:48, new p2 `ep4w64offc`
  22:03:02-22:05:35; outputs content-identical across all 4 arms on 8/8
  requests):
  | Arm (position) | 17.5k ms/step | 17.5k tok/s | 17.5k wall s | 17.5k fill ms | 17.5k prompt ms | W5 prompt ms | W5 ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | new (1) `ep4w64offb` | 52.230 | 19.146 | 13.921 | 43,485.9 | 475.320 | 7,100.5 | 48.620 |
  | ctrl (2) `ep4w64trib` | 54.413 | 18.378 | 14.497 | 45,858.9 | 495.587 | 7,540.3 | 50.959 |
  | ctrl (1) `ep4w64tric` | 52.596 | 19.013 | 14.015 | 43,318.2 | 475.309 | 7,050.0 | 48.904 |
  | new (2) `ep4w64offc` | 53.640 | 18.643 | 14.300 | 45,760.1 | 494.320 | 7,529.2 | 50.184 |
  - **New vs control, position 1 / position 2**: 17.5k ms/step
    **-0.70% / -1.42%** (tok/s +0.70% / +1.44%, wall -0.67% / -1.36%);
    W5 ms/step **-0.58% / -1.52%** (tok/s +0.59% / +1.54%); fill
    +0.39% / -0.22%; 17.5k prompt 0.00% / -0.26%; W5 prompt +0.72% /
    -0.15%.
  - Position effect: control p2/p1 +3.45% ms/step (+4.20% W5 ms/step,
    +5.87% fill); new p2/p1 +2.70% (+3.22% W5 ms/step, +5.23% fill).
    Both orders show ~1% decode improvement, matching the expected
    ~0.55 ms/step offset-kernel saving; prefill neutral. Accepted as the
    eleventh committed optimization (ninth universal kernel vs two
    Mistral5-specific ones).

### Remaining gaps

- Upstream scope for the new gfx908 target remains unagreed; all changes stay
  in the `curvedinf` forks until then.
- The four-MI100 XGMI serving path remains experimental in the fork: generic
  collectives/sharding and the four-rank NemoChonk deployment run in the
  working tree, but full 400k-token prompt prefill and upstream review are not
  complete. The historical single-card NemoChonk run above predates this path.
  At the measured 44–51 tok/s prefill rate, a cold 400k-token prompt would take
  roughly 2.2–2.5 hours on this host.
- The current Loom text policy serves greedy requests only (`temperature=0`,
  `top_p=1`, `top_k=0/1`) and the deployed package has `rows=1` with
  `max_sessions=1`, so the int8-vllm recipe-sampling C12 W1–W5 workload and
  speculative-acceptance gate cannot run against this service; the served
  numbers above are labelled greedy C1 diagnostics. The isolated wave64
  expert gain also did not translate proportionally to full-model prefill
  (26 blocks carry the 52 MXFP4 expert tensors; other projection, attention,
  recurrent and collective work dominates prefill).
- The portable profile is wave64-generic for the kernels exercised by
  NemoChonk (Q8_0 and MXFP4 paths); the MXFP4 tag-39 grouped-expert launch
  now has the native wave64 MFMA cooperative provider, while some other
  optimized kernels still carry wave32 assumptions (for example the native
  `ggml_linear_q6k_q8_1_x4` path rejects a 64-lane subgroup, and grouped
  sigmoid routing with `groups>0` is not yet wave64-qualified). The portable
  grouped-expert geometry also requires K/N multiples of 256; NemoChonk's
  768x4096 geometry qualifies, while small diagnostic 576x320 fixtures do
  not.
- SDMA 4.2.2 is not implemented; MI100 exposes an AQL-only queue family.
- The official NemoChonk chat template needs `namespace`/JSON object support
  in loom-port before production serving; the fallback template defaults to
  `low` reasoning effort and omits official tool/image branches. With the
  fixed GDP path validated, the remaining model-level gap is mostly this
  template fidelity plus single-card host-pool capacity; the 105 W power-cap
  recipe performance has not been measured.


## Question and constraint

Can this project support the four MI100s over their XGMI mesh using **only the
project's existing quantization formats and model architectures** so upstream
model and quantization work continues to transfer without a private fork?

Existing formats/architectures means the GGUF/Q8_1/Q4_K/Q5_K/Q6_K/Q8_0 path,
safetensors BF16/F16/F32, INT8 ConvRot, BFP16EBS8, and the models published in
`hrx-loom-library` (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen3-Embedding-0.6B,
Krea-2-Turbo, Pocket TTS, Moonshine Streaming Tiny). It does **not** mean
porting the `int8-vllm`/`int8-aiter` quantization schemes or kernels into HRX.
Expertise from those projects is useful as gfx908/MI100 engineering labor, not
as code to import.

## Verdict

**Feasible, but not functional today and not a small flag flip.** MI100 is
recognized and activatable by `libamdf`, and the 4-way XGMI topology is
visible, but four independent layers stop execution:

| Layer | Current state on MI100 | Required work |
| --- | --- | --- |
| Hardware discovery and memory | **Works** | None |
| XGMI topology/hive discovery | **Works** | Qualify joint peer allocations/host paths |
| `libamdf` native queues | **Missing** (no queue families exposed) | Admit gfx908 in compute qualification; add/verify HDP remap and SDMA 4.2.2 paths |
| IREE AMDGPU HAL | **Hides all 4 devices** | Add GFX908 queue ISA and embedded queue builtins |
| Loom compiler `gfx908` target | **Unsupported** (`target_info.c:162`) | New CDNA1 descriptor set, target row, matrix/ABI/occupancy data, overlays |
| Existing model programs | Not targeted at gfx908 | gfx908 target bindings; Moonshine is the best bootstrap; Qwen3.8-27B CDNA requires one incompatible kernel replaced or given a gfx908 schedule |
| 4-way XGMI as one model's TP group | **Not a runtime model feature** | Would require new multi-device collectives/sharding (outside current project surface) |

This is a hardware-target enablement project, not a quantization or model-format
project. Existing quantization formats can stay untouched; some existing model
kernels are bound to RDNA3/4 (`gfx11-generic`) or CDNA3/4 (`gfx9-4-generic`)
and need gfx908 target bindings (and at least one CDNA1-compatible schedule).
Upstream's `CONTRIBUTING.md` says new target ports rarely merge from external
PRs and experiments belong in forks, so upstream scope is the main program
risk, not feasibility.

## What was observed on this machine

### libamdf discovery and activation

`hrx-loom-0.3.0` `amdf-info` sees all four cards:

- 4 endpoints (`cdna://0..3`), each `AMD Instinct MI100`, target `gfx908`
  (CDNA), 120 compute units, 64 lanes/wave, 40 waves/CU, 32 scratch waves/CU,
  65,536 B LDS/CU, 1 XCC, 8 shader engines/XCC.
- `amdf-info --device=cdna://{0..3} --activate` succeeds on all four:
  `Activation: OK`, `local:0 32.0 GiB device-local memory`
  (34,342,961,152 bytes), live features `host_registration`,
  `device_recreation`, `local_memory`, `host_visible_local_memory`,
  `native_events`.
- **No queues are offered**: the endpoint JSON has `"queue_families": []` and
  activation has `"queue_placements": []`.

Relevant device IP versions from
`/sys/class/drm/card1/device/ip_discovery/die/0`:
`SDMA0/SDMA1 = 4.2.2`, `HDP = 4.2.1`, `NBIF = 7.4.1`, `UMC = 6.1.2`.

### XGMI topology (4-way full mesh)

- KFD node `io_links`: each GPU has three link entries of `type 11` (XGMI) to
  the other three GPUs, `flags 1` (enabled), weight 15, and
  `recommended_sdma_engine_id_mask 252` (six XGMI SDMA engines:
  `num_sdma_xgmi_engines 6`). The CPU link is `type 2` (PCIe), weight 20.
- All four KFD nodes share `hive_id 17976163869379785734`; sysfs
  `xgmi_hive_info/xgmi_hive_id` is the same on all cards, and
  `/sys/module/amdgpu/parameters/use_xgmi_p2p` is `1`.
- `xgmi_num_hops` reports self 00 and one hop to each of the other three GPUs.
- `libamdf` already reads `xgmi_hive_id` and `use_xgmi_p2p`
  (`libamdf/src/gpu/umd/kfd/topology.c:469-503`) and admits multi-consumer
  LOCAL allocations inside an enabled XGMI hive
  (`libamdf/src/gpu/umd/kfd/memory_profile.c:131-181`). The discovery
  predicates are satisfied on this host; live peer allocation still needs a
  runtime/queue-capable device or a small libamdf probe to exercise.

### HAL / runtime probes (published SDK)

- `loom-run --list_drivers` includes `amdgpu`, `rdna`, `cdna`, `task`,
  `vulkan`.
- `loom-run --list_devices` lists only `task://` and the CPU
  `vulkan://GPU-...llvmpipe...` device. `--list_devices=amdgpu` and
  `--list_devices=cdna` are empty.
- `loom-run --device=cdna://0 ...`:
  `driver.c:844: NOT_FOUND; no AMD endpoint matches the selected family and path`.
  The same happens for `loom-serve --device=cdna://0`.
- Addressing the exact endpoint id returns the hidden-endpoint diagnostic:
  `driver.c:835: UNAVAILABLE; AMD endpoint 'AMD Instinct MI100' is not available in scheme 'cdna'`.
  So the endpoint exists in the fabric and is filtered out during HAL view
  construction because it has no usable queue family.
- `loom-compile saxpy.loom --target=amdgpu:gfx908`:
  `loom/src/loom/target/arch/amdgpu/target_info.c:162: INVALID_ARGUMENT; AMDGPU target 'gfx908' is not supported`.
  `gfx90a` compiles a HSACO; `gfx9-generic` is also unsupported.
- Vulkan/SPIR-V is not a usable MI100 fallback on this host: Mesa's RADV ICD
  is present and its `libvulkan_radeon.so` contains gfx908 strings, but
  `vulkaninfo` enumerates only `llvmpipe` (CPU); forcing `VK_ICD_FILENAMES` to
  `radeon_icd.json` fails with `Failed to detect any valid GPUs`; AMDVLK is
  not installed. The model library also only binds one SPIR-V path
  (`spirv.target<vulkan1_3>` in Qwen3.8-27B) and would not make MI100 native
  serving work by itself.

## Layer-by-layer gap analysis

### 1. libamdf (native discovery, memory, queues)

What already works: passive enumeration, PCI/IP identity, device activation,
device-local memory query/placement, topology and XGMI hive discovery.

Why queues are missing:

1. `libamdf/src/gpu/umd/kfd/topology.h:115`
   `amdf_gpu_kfd_topology_supports_gfx9_compute()` admits only gfx90a
   (9.0.10), gfx940-942 (9.4.0-2), gfx950 (9.5.0); gfx908 is 9.0.8 and is
   rejected. This predicate gates AQL queue planning, compute storage, and
   execution resource geometry (`topology.c:202,790`,
   `target/compute_storage.c:24`, `target/aql_queue.c`).
2. `libamdf/src/gpu/umd/kfd/target/compute_storage.c` already knows how to use
   a GFX9 profile. MI100 reports KFD `cwsr_size=73273344` and
   `ctl_stack_size=36864`; the documentation's per-CU table
   (`docs/reference/amd/gpu/context-save.md:152`) gives gfx908 the same
   V/G/L/H values as gfx90a (`0x80000/0x4000/0x10000/0x1000`), so the storage
   formula should be reusable once the gfx908 predicate is admitted, subject
   to hardware validation.
3. `libamdf/src/gpu/umd/kfd/topology.c:674` `supports_hdp_remap()` excludes
   gfx908. MI100's HDP is 4.2.1 and NBIO is 7.4.1; whether KFD exposes the
   remapped flush page on this part must be verified on hardware before
   enabling LOCAL AQL ring placement (otherwise host-local ring storage is the
   fallback).
4. SDMA: `libamdf/src/gpu/umd/kfd/target/sdma_queue.c:21` admits SDMA 4.4.x,
   6.x and 7.x only. MI100 reports SDMA 4.2.2, so no SDMA transfer queue is
   offered. Supporting it means adding the SDMA 4.2 packet rules (the Linux
   `sdma_v4_0` backend family; see `docs/reference/amd/gpu/sdma/page-tables.md`)
   or accepting an AQL-only device and checking how the HAL performs copies.
5. `libamdf/src/gpu/umd/kfd/memory_profile.c:34` `modern_cdna` is false for
   gfx9.0.8, so gfx908 takes the older atomics/system-coherence branch;
   qualification is required for the claimed memory/atomic profiles.
6. `target/user_queue.c:61` cooperative dispatch is enabled only for
   gfx94x/gfx950/gfx11; gfx908's GWS/cooperative support needs its own
   decision and qualification. `target/aql_queue.c` already sets fresh-kernarg
   acquisition for GFX9 and barrier-value only for GC9.4.3+, so gfx908 fits
   the non-barrier-value path, subject to verification.
7. Tests: `libamdf/src/gpu/endpoint_profile_test.cc:71` already classifies
   gfx908 as CDNA at the hardware-profile layer, but there are no queue-plan
   or capability tests expecting gfx908 queues. Add fixtures using the MI100
   properties and native CTS coverage after qualification.

Estimated effort for libamdf: small-to-medium (days), dominated by hardware
qualification of queue creation, context-save sizes, HDP/local-ring
placement, atomic/memory semantics, and SDMA 4.2.2 if SDMA is required.

### 2. IREE AMDGPU HAL runtime

- `runtime/src/iree/hal/driver/amd/gpu/queue/isa.h:18` defines queue ISAs
  `GFX90A`, `GFX94`, `GFX11`, `GFX12`, `GFX125`; `iree_hal_amd_gpu_queue_isa()`
  matches gfx90a as `major=9, minor=0, stepping=0xa` and has no gfx908 case
  (stepping 8) -> `UNKNOWN`. `queue/builtin.c` then returns no builtin set.
- `runtime/src/iree/hal/driver/amd/gpu/device.c:292` computes device support
  only if at least one queue family has a usable compute publication mode.
  With libamdf exposing zero queue families and the HAL having no GFX908
  entry, every MI100 is filtered from the `amdgpu`/`rdna`/`cdna` views.
- `queue/builtin/BUILD.bazel:46` embeds AQL queue kernel images for `gfx90a`
  plus each supported generic code-object target. There is no gfx908 image
  and no compiler target to build one until item 1 (Loom) lands. The GFX908
  queue ISAs need a GFX908 AQL entry (including its placement/scratch and
  completion expectations) and a gfx908 builtin image compiled by Loom.
- Identity plumbing already recognizes the family: `target/identity_test.cc:92`
  maps `amdgpu9.08` -> `gfx908`, and the target map carries ELF machine `0x030`.
  Code-object loading must still be checked to ensure only exact gfx908
  machine `0x030` images are admitted on MI100 (a gfx90a binary is not).
- The runtime's device-group/pool fabric exists and is multi-device-capable,
  but it sits above libamdf; once an AQL queue family is exposed and the HAL
  maps GFX908, endpoints should become visible. Add queue-family and
  code-object acceptance tests for gfx908.

Estimated effort: small (days) once the compiler can emit gfx908.

### 3. Loom compiler target (the main piece)

Already present and useful:

- `build_tools/amdgpu/target_map_data.py:104` has the exact `gfx908` row
  (ELF machine `0x030`, GFX9 exact, 64-lane wave, no generic code-object
  alias); `processor_data.py` and identity flags already know it.
- `loom/py/loom/target/arch/amdgpu/target_info.py:1657` recognizes `gfx908`
  for ABI/feature classification with matrix profile `mfma_gfx908`, but it
  is only in `_RECOGNIZED_PROCESSORS`; there is no `_target(...)` emission
  row and no descriptor set.
- `matrix_contracts.py` already contains the gfx908 MFMA contract subset
  (f16, bf16, f32, i8 shapes such as `mfma.i32.16x16x16.i8`,
  `mfma.i32.32x32x8.i8`, and the gfx908/gfx90a shared feature bits), and
  `contract_test.cc:651` exercises `gfx908` feature lookup.
- The ISA XML archive used by generation
  (`AMD_GPU_MR_ISA_XML_2026_03_05.zip`, checksum
  `1f17587abc9d0d355cf6f65bdba7496838b4e8313922769199689615c434965c`)
  **already contains `amdgpu_isa_cdna1.xml`** (7.75 MB, 1183 instructions,
  35 encodings), even though `loom/build_tools/amdgpu/isa_xml/BUILD.overlay`
  and the generation BUILD select only cdna2/3/4/rdna3/3.5/4.

Missing work:

1. **Descriptor set `amdgpu.cdna1.core`.** Add CDNA1 ISA info to
   `target_info.py` (alongside `AMDGPU_DESCRIPTOR_SET_ISA_CDNA2` at line 523),
   a descriptor-set base/builder in `descriptors/cdna.py`,
   `descriptors/api.py:1440+`, `descriptors/sets.py`, `descriptors/matrix.py`,
   and the generated table inputs; add cdna1 to the ISA XML archive/generator
   BUILD lists. The source XML is available, so no ISA derivation from
   llvm-mc is needed (unlike the gfx900 exploration in upstream issue #3610).
2. **gfx908 target row and ordinal.** Add `_target(...)` with a new stable
   ordinal (existing CDNA2 uses 25, CDNA3 uses 1/10/11, etc.), descriptor set
   `amdgpu.cdna1.core`, HSACO emission flag, matrix profile `mfma_gfx908`,
   kernel descriptor profile, scratch limit, and scheduling bits. Also add
   target_config registries/source library definitions and the generated
   `target_data.bzl` / `identity_catalog.inl` updates.
3. **CDNA1-specific profile data:**
   - Register classes/occupancy: GFX9.0 has 256 registers/SIMD with
     4-register allocation units per the repository's own architecture
     reference (`docs/reference/amd/gpu/architectures.md:150-165`), unlike
     CDNA3/4's 512 unified VGPR/AGPR model in `AMDGPU_OCCUPANCY_CDNA3`.
     Loom has no CDNA1 occupancy profile; add one (and validate against
     LLVM/AMD descriptors and MI100 hardware).
   - Kernel descriptor ABI flags: gfx90a uses
     `AMDGPU_KERNEL_DESCRIPTOR_INFO_CDNA2` while gfx9-4-generic uses
     `CDNA_GFX9`; a trivial kernel compiled with the host ROCm 23 compiler
     already shows different descriptor words for gfx908 vs gfx90a, so gfx908
     needs its own verified flag set rather than copying CDNA2.
   - Matrix wait-state/timing: `planning/matrix_wait_states.c:85` maps the
     `MFMA_GFX908` feature profile to `UNKNOWN`; `_cdna2_matrix_rows()` cannot
     be copied verbatim because gfx908 lacks CDNA2-only MFMA variants
     (`16x16x4/16x16x16 BF16_1K`, `F64 MFMA`, etc.) and uses different
     packed spellings. The existing `mfma_gfx908` contract table supplies the
     operation set; a CDNA1 timing/wait profile still has to be authored and
     validated.
4. **Instruction/descriptor differences and lowering aliases.** Comparing the
   two vendor XML files: CDNA1 has 1183 instructions vs CDNA2's 1133, 1107
   common, 76 CDNA1-only (mostly image instructions and legacy EXP/DS order
   forms) and 26 CDNA2-only (`V_PK_{ADD,FMA,MUL}_F32`,
   `V_ACCVGPR_MOV_B32`, `V_FMAC_F64`, BF16 1K/F64 MFMA, F64 atomics,
   `BUFFER_INVL2/WBL2`, etc.). Core model operations (dot2/dot4/dot8,
   f16/bf16/i8 MFMA shapes present in the gfx908 contract table, V_FMAC_F32,
   V_CVT, VMEM/LDS) are shared. Missing packed F32 ops and `v_accvgpr_mov_b32`
   matter to lowering/descriptor overlays and codegen choices. The lowering
   alias table (`loom/py/loom/target/arch/amdgpu/low_aliases.py`) currently
   validates replacements against every authored target; the #3610 report
   documents that adding a non-CDNA2 target can hit these shared-alias
   assumptions (e.g. spelling differences) and needs target-scoped
   replacements.
5. **Tests and end-to-end proof.** Add target-info preservation test, descriptor
   generation/table tests, source-low assembly tests, matrix contract tests
   for gfx908, and native execution tests on MI100. Start with a target-free
   program (Moonshine or a synthetic kernel) before touching model bindings.

Related upstream context: issue `#3568` ("[Loom] Support gfx908 as a native
AMDGPU target", open, 0 comments, unassigned) asks for exactly this and says
the gfx90a/gfx908 delta is small. Issue `#3610` has a detailed public record of
a contributor bringing up a gfx900 descriptor set and the lowering/alias and
registry issues involved; that is useful prior art for a gfx908 bring-up.

Estimated effort: the largest component; on the order of multiple weeks of
focused compiler work plus hardware validation for a maintainer familiar with
the generator/descriptor system (not a one-day patch). The vendor XML,
matrix-contract profile, target-map row, and existing CDNA2/CDNA3 code paths
substantially reduce risk.

### 4. Existing quantization formats and model architectures

Current library formats (no new format required):

- GGUF: Q4_K, Q5_K, Q6_K, Q8_0 weights; Q8_1 x4 transient activations.
- Safetensors: BF16/F16/F32, including BF16 vision projectors and F32 audio.
- Krea-2-Turbo: original BF16 or INT8 ConvRot DiT.
- Qwen3-Embedding-0.6B: BF16 checkpoint converted to BFP16EBS8 on XDNA NPU.
- Moonshine Streaming Tiny: original F32 checkpoint.

Current model target bindings in `hrx-loom-library`:

- Krea-2-Turbo: 35 `amdgpu.target<gfx11-generic>` bindings (RDNA3 wave32).
- Pocket TTS: 13 `gfx11-generic` bindings.
- Qwen3.8-27B: 21 `gfx11-generic` bindings plus 2
  `amdgpu.target<gfx9-4-generic>` bindings (CDNA3/4) and 1
  `spirv.target<vulkan1_3>`; `cdna-text` is the text-only CDNA3/4 preset.
- Qwen3.8-Flash-Next: 36 `gfx11-generic` bindings; card lists 77-80 GiB
  resident target memory, so it does not fit one 32 GiB MI100 without
  streaming or multi-device execution.
- Qwen3-Embedding-0.6B: XDNA NPU only; no AMDGPU bindings.
- Moonshine Streaming Tiny: **no target-bound kernel files**; target-free
  scalar/vector F32 Loom kernels specialized at runtime.

Consequences under the "existing quants/arches" constraint:

- **Moonshine is the bootstrap candidate.** Its kernels have no
  `amdgpu.target<...>` bindings and use ordinary Loom vector/scalar views and
  `buffer.alloca<global>` rather than RDNA WMMA or CDNA MFMA. Once the gfx908
  compiler/runtime target exists, it should be the first E2E test without any
  model-library quant/architecture change.
- **Qwen3.8-27B CDNA path is the realistic LLM candidate**: UD-Q5_K_XL weights
  are 20,218,178,624 bytes (20.2 GB) per the pinned Hugging Face file, fitting
  one 32 GiB MI100 in principle. However its current `cdna-text` implementation
  binds `gfx9-4-generic` (CDNA3/4), and its tuned wide-FFN Q5_K×Q8_1 integer
  matrix kernel (`motif/linear/ggml/q5_k_q8_1_x4_matrix_cdna.loom`) uses a
  native signed I8 `16x16x32` MFMA contract (`mfma_gfx940_i8`, four i32
  accumulators per lane). llvm-mc confirms `v_mfma_i32_16x16x32_i8` is not
  available on gfx908 (or gfx90a); gfx908 has the `mfma_gfx908` contracts
  (`16x16x16.i8`, `32x32x8.i8`, etc.) instead. So the existing CDNA3 kernel
  cannot simply be re-tagged for MI100. Options that preserve the existing
  Q5_K/Q8_1 quantization are:
  - dispatch gfx908 to the existing wave64 scalar/vector GGUF dot/panel
    motifs already in the library (`q5_k_q8_1_x4`, `q6_k_q8_1_x4`,
    `q6_k_f32_panel`, `q8_0_q8_1_x4`, etc.), which need a small
    model-library `gfx908` target binding and fallback selection; or
  - add a gfx908 matrix schedule for the same Q5_K/Q8_1 format using the
    supported gfx908 I8 MFMA shapes (keeping the format and numerical
    contract; this is new kernel code, but not a new quantization).
  Neither is a pure compiler/runtime change; it is a model-library change and
  needs upstream coordination if "future upstream work transfers" is to hold.
- **Krea-2-Turbo, Pocket TTS, Qwen3.8-Flash-Next** are wave32/RDNA3-targeted
  (and use RDNA WMMA and/or wave32 subgroup assumptions). MI100 is wave64 CDNA
  and lacks RDNA WMMA, so these implementations are not usable on MI100
  without CDNA1 kernel ports; that would be new architecture kernel work and
  violates the stated constraint. Qwen3-Embedding is NPU-only. They are out of
  scope for the first MI100 enablement.

### 5. 4-way XGMI: what the project supports and what it does not

Working/designed infrastructure:

- Hardware is a full XGMI mesh (3 XGMI links per card, one hop, same hive),
  with `use_xgmi_p2p=1`; libamdf reads this topology and admits multi-consumer
  local allocations within the enabled hive. The HAL/runtime has device
  groups, heterogeneous pools, shared backing scopes, and peer mapping
  contracts (`docs/reference/amd/gpu/memory-placement.md`,
  `libamdf/docs/memory.md`), so multi-GPU shared memory is a first-class
  design goal rather than an accident.
- `loom-serve --devices=...` supports multiple named execution devices and
  pools. A pool can list several devices; the HAL qualifies storage access for
  the complete consumer set. Four independent deployments/models can run on
  four MI100s (one per device), with independent queues and pools. Multiple
  models can also share a pool's admitted backing.

Not present:

- A deployment/model executes on **one selected device**; model programs do
  not shard a single model across devices, and there is no cross-GPU
  all-reduce/collective runtime in Loom or the serving stack. The docs are
  explicit: device-group membership alone does not distribute a model or share
  its memory; application-level communication between separately loaded models
  is owned outside the server, and model programs do not currently express
  multi-device collectives.
- Therefore a TP4-style 4×MI100 single-model setup (as in `int8-vllm`) is
  **not** an existing HRX feature. It would require upstream multi-device
  program/communication design, not just gfx908 target support, and is outside
  the "existing quants/arches" constraint.
- Practical near-term 4×XGMI use is therefore four independent model
  instances/deployments or pooled peer-accessible storage; the XGMI memory
  fabric itself looks ready to qualify once a queue-capable gfx908 device can
  be created.

## Transferable expertise from int8-vllm / int8-aiter

What transfers cleanly (as engineering knowledge, not code):

- gfx908 ISA/MFMA familiarity: valid MI100 MFMA shapes and operand/fragment
  layouts, wave64 constraints, 64 KiB LDS, 120 CU / 4 SIMD topology, no FP8,
  no CDNA2-only BF16_1K/F64 MFMA, no CDNA3 16x16x32 I8 MFMA, no packed F32
  `v_pk_*_f32`. This directly informs the CDNA1 descriptor overlays, matrix
  contract/wait-state rows, and any gfx908 schedule for existing Q5_Q8 quant
  kernels.
- Experience with exact-int arithmetic and GGML-style quantized contractions
  on MI100 (what GPU work is feasible at 105 W, how many registers/LDS are
  realistic, how occupancy/power throttling behaves) helps qualify compiler
  codegen and avoid designing kernels that work but do not fit the 105 W/
  32 GiB envelope.
- Existing MI100 platform operational experience (KFD topology/XGMI, custom
  all-reduce, driver/firmware quirks, validation methods) helps build the
  hardware CTS/qualification plan and verify HDP/SDMA/peer mapping on this
  exact host.
- Knowledge of model-level performance bottlenecks on MI100 is useful for
  setting expectations and regression thresholds once the first gfx908
  kernels run.

What should **not** be transferred under the constraint: int8-vllm's GPTQ
quantization, int8 KV cache, custom int8 W8A8 GEMM/all-reduce kernels, or
model-specific adaptations. Those would violate "only existing quants/arches"
and prevent future upstream work from transferring. The fork should keep
changes limited to target/runtime/library-target enablement.

## Recommended staged plan

1. **Decide upstream scope first.** Check maintainer appetite in `#3568` (for
   example, comment with the MI100 hardware facts from this evaluation and the
   proposed target/runtime split; per `CONTRIBUTING.md`, new target ports
   usually start as a fork experiment and should not be opened as a large
   upstream PR without coordination). Keep this work in the fork until the
   design is agreed.
2. **libamdf queue bring-up (independent, fastest feedback loop).** Add gfx908
   to the qualified CDNA compute predicate, add MI100 fixtures/tests, verify
   queue creation, CWSR/sizes, HDP remap or host-local ring fallback, memory
   profiles and atomics, and peer allocation across all four XGMI GPUs. Add
   SDMA 4.2.2 support or explicitly document/qualify AQL-only transfers.
3. **Loom CDNA1 target.** Implement `amdgpu.cdna1.core` descriptor set and
   gfx908 target row using the existing `amdgpu_isa_cdna1.xml`, `mfma_gfx908`
   contracts, and CDNA2 code paths; derive and validate ABI/kernel descriptor
   fields, occupancy, matrix timing, lowering aliases, and descriptor tests.
   Validate assembly against llvm-mc and run `loom-test` kernels on one MI100.
4. **HAL GFX908 queue ISA.** Add GFX908 queue ISA mapping and builtin image
   generation using the new compiler target; prove `loom-run --list_devices`
   shows the four cards and a simple kernel executes on each. Then verify
   four-device group/pool creation and XGMI peer-backed allocations.
5. **Model enablement, target-only.** Use Moonshine (target-free) as the first
   E2E `loom-serve` validation. For Qwen3.8-27B `cdna-text`, add only a gfx908
   target binding/dispatch for the existing GGUF Q5_K/Q8_1 formats (start
   with existing wave64 scalar/vector motifs as fallback; a gfx908 I8 MFMA
   schedule can follow if performance warrants). Do not add new quant formats
   or port unrelated RDNA/NPU models without a separate upstream decision.
6. **Performance and validation at the owner's power cap.** Measure on this
   4×MI100 host with the 105 W socket limit, using the loaded model's existing
   corpus/checks and exact numerical oracle; record compile reports and
   acceptance gates. No throughput claim before E2E correctness and power-cap
   measurements.

## Bottom line

Supporting MI100 is technically tractable with the existing HRX quantization
formats and model architectures. The missing pieces are real: a CDNA1 compiler
descriptor set and target (largest item), gfx908 queue admission in libamdf,
and a GFX908 HAL queue ISA/builtin image, followed by gfx908 target bindings
for existing model kernels. The four-way XGMI memory/topology layer is already
present and appears compatible with this host's full-mesh XGMI hive, but
today's HRX serving model is single-device per deployment; there is no
tensor-parallel single-model support to build on. The fork is ready at
`curvedinf/hrx-system` for this work.
