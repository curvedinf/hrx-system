# int8-aiter coverage inventory

Part 0's first item: every region of the production command graph against
the kernel set of the [int8-aiter](../../int8-aiter) fork, with the
candidate kernel, its contract against the model's formats, the shape
classes where it should win, the adapters it needs, and the verdict.

Updated 2026-12-31: the grouped MXFP4 experts entry is no longer blocked
on a kernel; a new W4A16 FlyDSL kernel qualifies the grouped large path
(see the MoE verdict below). Dense Q8 exact prefill and decode GEMV
FlyDSL kernels also qualify, with a single-pass strict-gate A/B matching
every digest bitwise and passing all five metrics (ratios 1.0310,
1.0314, 1.0258, 1.0347, 1.0302; see the dense Q8 verdict below). The rest
is the 2026-12-29 inventory.

Recorded 2026-12-29 from four sources, none of them new measurements:

- **The graph.** `tools/mi100/results/2026-12-28-shapes.csv`, decode and
  prefill, with the convention of the README's hotspot table: the recorded
  totals of both captures are summed and divided by the four ranks, so a
  decode row is per step and a prefill row per 512-token chunk, and the
  numbers agree with that table. Kernels are grouped into regions by name
  family; the fused products `__launch_fusion_kernel_*` are Loom's own
  launch-fusion outputs and form a region of their own.
- **The fork** at `c196c597f7`: `csrc/kernels/*gfx908*`, `aiter/ops/`, and
  the gfx908 op tests. A revision of this inventory on the same day
  added the FlyDSL directory `aiter/ops/flydsl/kernels/gfx908_*.py`,
  eighteen files that are the fork's model-specific MI100 kernels and
  that the first pass had not read; where the two disagree the FlyDSL
  files below are the later word.
- **The companion [int8-vllm](../../int8-vllm)** fork, which serves the
  same model family — a hybrid of gated-delta recurrence, attention and
  MXFP4 experts — through the fork's kernels, and tests the unified
  attention in `scripts/`.
- **This project's own records** of the fork's kernels:
  `results/2026-12-28-aiter.csv` (INT8 contractions),
  `results/2026-12-28-attention-source.csv` and `-max.csv` (paged int8
  attention) and `results/2026-12-28-moe.csv` (experts), with their
  sections in `tools/mi100/README.md`.

## The regions

Times in ms; decode per step, prefill per 512-token chunk.

| Region | Decode | Prefill | Loom kernels today | int8-aiter candidate |
|---:|---:|---:|---|---|
| TP4 all-reduce | 1.421 | 55.60 | `collective.allreduce`, `allreduce_large` | Custom all-reduce, with fused all-reduce, RMSNorm and INT8 quant |
| Dense Q8 projections | 3.346 | 55.57 | `gemv_q8_0_*` (decode); `mma.macro64*` with `projection.stage_f32_f16` (prefill) | Exact FlyDSL `aiter_q8_gemm_gfx908` + `aiter_q8_reduce_gfx908` (prefill) and `aiter_q8_k384_gfx908` + `aiter_q8_tiled_gfx908` (decode); older `gemm_packed_g128_gfx908.hip` (GS128) and `gemm_a8w8_m16_gfx908.hip` remain unused |
| MoE experts, MXFP4 | 2.205 | 75.84 | `experts.grouped_mxfp4_gemv_wave64`, `grouped_mxfp4_mma_wave64_rows16`, with `prepare_*`, `group64_*` and `latent_grouped_weighted_topk` | `gfx908_moe_smallm` (fused route), `gfx908_moe_gemm` (grouped 64-row), `gfx908_act_quant`, `gfx908_g128_swiglu`, `gfx908_moe_combine` — all W4A8 affine; the packed-expert path (route tiles, expert cache, resident prefill, combine); and the new `gfx908_mxfp4_experts` W4A16 grouped kernel for gfx908. `moe_mxfp4_aux` and the other MXFP4 GEMMs are gfx950-only at runtime |
| Gated-delta recurrence | 1.153 | 43.17 | `mistral5.gdp.*` | `chunk_gated_delta_rule_fwd_h`, `fused_split_gdr_update`, `gdr_decode_packed_bf16.cu` |
| Routing and top-k | 0.781 | 18.79 | `routing.*_singleton_logits`, `probability_topk_wide_batch6` | `topk` (`top_k_per_row_decode`), `moe_sorting`, `moe_routing`, the packed-expert route tiles and combine |
| Indexed sparse attention | 0.514 | 16.79 | `mistral5.sparse_qk4`, `attend_selected*`, `index_*`, `normalize_sparse_qk4`, `publish_bf16` | The QSA pipeline `gfx908_qsa_indexer_score` → `gfx908_qsa_union_plan` → `gfx908_qsa_union_attn` (FlyDSL; `qsa_union_gfx908.cu` is the attention in HIP C++); the unified 2D/3D attention |
| Norms and activation glue | 1.365 | 9.43 | `wide_row*`, `rms_rows`, `index_layernorm`, `add_rows`, `relu2_bf16_rows` | `rmsnorm_g128` (norm with GS128 quant), `gfx908_g128_dual_rms` (two strided inputs normalized into the next W8A8 projection), `fused_qk_rmsnorm_group_quant`, `gated_rmsnorm_*_quant`, `fused_clamp_act_mul`, `activation` |
| Loom fused products | 0.896 | 5.61 | `__launch_fusion_kernel_*` | None; the glue fusion keeps by policy |
| LM head | 0.289 | 0.09 | `head_logits_rows_q8` | The projection GEMMs at M of 1 to 16 |
| Embedding, sampling, launch counts | 0.01 | 0.03 | `embedding`, `output_sample_logits_rows_f32`, `__command_launch_counts_*` | None |

The regions account for about 12 ms of the 15.16 ms decode step and
about 284 ms of the prefill chunk. Every region above 0.5 ms in either
graph has a kernel in the fork except the fused products — though for the
experts it is a kernel for another weight format; whether that kernel is
verified on MI100, and whether its contract matches the model, differs
region by region.

## Verdicts

**Adopted by default.** Owner decision; their calibrated accuracy
trade-offs are the workload's accepted numerics, recorded in Part 0.

- **The custom all-reduce.** Verified on four MI100s and hardened for graph
  capture; all-reduce is the largest measured decode cost and the second
  largest prefill cost. Contract: the collective's buffers, registered with
  the IPC pools before capture. Adapters: none for the plain collective.
  The fused norm-and-quant variant additionally needs the norm's weights and
  the quantization scale layout, and absorbs part of the norms region. The
  work is runtime integration — registered pools, graph-capture-safe
  buffers, rank-local peer input — which the Phase 19 runtime items own. The
  baseline to beat is Loom's opt-in peer placement, not its host-coherent
  path.
- **The unified attention.** Qualified by the int8-vllm scripts over int8
  per-token-head and g128 KV caches, on production shapes with the
  speculative verify window. Contract: the KV cache layout and quantization
  — paged, int8, token-head or g128 scales — must be the model's. The
  inventory now knows the gap: Loom's cache is BF16 today, so the
  adoption includes quantizing it to int8, which is the accuracy
  trade-off the default adoption accepted. Adapters: a KV cache written
  in another layout would need a repacking pass, which would cost more
  than the kernel saves; the cache is written once and read many times,
  so the right adapter is to write it in the kernel's layout to begin
  with.

**Adopt where the contract matches; measure at the crossover.**

- **The dense Q8 projections.** Qualified exact path: the fork now carries
  gfx908 FlyDSL kernels whose dequantized Q8_0 arithmetic and reduction
  order reproduce Loom's `gemv_q8_0_*` and dense staged Q8 path bitwise.
  The [dense provider](mi100-compiler-remaining-work.md#bitwise-qualified-dense-q8-and-decode-gemv-providers)
  covers prefill rows 256..512 with a 128x128 MFMA tile, shared stage
  kernel and split-K reduction; two priority-75 decode providers cover the
  K=384 fallback (32 calls per step) and the K={768,1024,4096,12288}
  tiled/long-staged shapes (68 calls per step). Against `ep4mxfp4`, the
  rebuilt `ep4q8` package matched every output digest bitwise and passed
  the unchanged strict gate on all five metrics (see the report above).
  The remaining fork GS128 packed kernels described below were not adopted:
  their 0.25% to 0.52% relative L2 loss is unnecessary for this model now
  that exact kernels exist. Their scale-contract analysis is retained for
  reference:
  that Part 0 raised: the fork's packed kernel consumes the model's native
  Q8_0 blocks — 34 bytes, an f16 scale per 32 signed weights — with no
  re-quantization on disk. Inside the kernel each 128 weights take the
  largest of their four scales, the GS128 arithmetic; the measured relative
  L2 against the original Q8 dot is 0.25% to 0.49% for FP32 output and
  0.30% to 0.52% for BF16. That calibrated loss is what the default policy
  accepts. The crossover is also already measured, at K = 3,072 and
  N = 4,096 with rotating weights: at M = 1 the fork's best variant takes
  51.2 µs where **Loom's Q8 path takes 42.9 µs**, at M = 16 the fork takes
  60.9 µs, and at M = 512 921 µs. So at decode's M of 1 Loom keeps the
  projections on this shape; at M of 16 and above, and in prefill, the
  fork's kernels are the candidates, to be measured against
  `mma.macro64*` on the production shapes. The preshuffled variant needs
  activations in MFMA fragment order, which `projection.stage_f32_f16`
  already stages for Loom's own matrix kernels; the order differs and the
  staging must produce the kernel's.
- **The indexed sparse attention.** The fork has the model's whole
  algorithm on MI100, as three FlyDSL kernels: an indexer scorer
  (`gfx908_qsa_indexer_score`, query against compressed keys for sixteen
  query rows in MFMA registers), a union planner
  (`gfx908_qsa_union_plan`, the union of sixteen query rows' selected
  four-token blocks with a bit per query and token, built in a shared
  hash table and compacted to per-group lists) and the union attention
  (`gfx908_qsa_union_attn`, sixty-four query rows — sixteen tokens by
  four heads, head dimension 256, FP16 — over the int8 blocks, two
  32-key tiles per iteration; `qsa_union_gfx908.cu` is the same
  attention in HIP C++). The geometry is Loom's: `sparse_qk4` is four
  local heads of 256 under TP4, `attend_selected4` is four-token
  blocks, and the indexer keeps 2,048 selected slots per row. The one
  difference in contract is the cache: Loom stores BF16 K/V today —
  `decode_bf16_packet` shifts sixteen-bit packets into BF16 — and the
  fork reads int8 G128 blocks. That quantization is the unified
  attention's adoption above, already an owner decision, so the two are
  one item: the cache moves to int8 G128 once, and both the unified and
  the union kernel read it. None of the three has a gfx908 op test and
  this project has not measured them. Verdict: adopt once the pipeline
  passes the int8-vllm differential tests on the node, which the unified
  attention qualifies through; until then it is the oracle for Loom's
  `sparse_qk4`, `index_*` and `attend_selected*`.
- **Routing and top-k.** The packed route tiles and the combine are
  verified on gfx908, and the combine preserves the FP32 route order of the
  reference. Contract: logits dtype and the route plan layout. These are
  small regions; adopt with the packed experts, since the route tiles are
  their front end.
- **Norms and activation glue.** `rmsnorm_g128` is verified. Contract: the
  GS128 scale layout, which is also the fused all-reduce's output and the
  packed GEMM's input, so the three compose into one path: collective,
  norm, quant, GEMM. This region is also where Loom's own fusion already
  competes — its fused products sit here — so the record of each adopted
  kernel against Loom's fused candidate is the measurement that decides.

**Blocked on a format or a qualification.**

- **The MoE experts.** The fork's original MXFP4 GEMMs and
  `moe_mxfp4_aux` target gfx942, gfx950 and gfx1250, and the
  sort-and-quant kernel says so itself — its FP4 convert-scale
  instructions are gfx950-only, and on any other target it traps. What ran
  on MI100 was the HY4 expert path, W4A8 affine: INT8 activations with a
  per-token FP32 scale, INT4 nibbles with an FP16 scale and zero point per
  128 columns, and a G128 INT8 re-quantization of the hidden values
  between the gate|up and down projections. This project's measurements
  are on that path, at width 2,048: the fused route (`gfx908_moe_smallm`)
  wins at one and sixteen tokens, the grouped 64-row path
  (`gfx908_moe_gemm`) at 64 and above, even with the route plan computed
  on each replay. The model's experts are a different contract twice
  over: MXFP4 weights — E2M1 with a power-of-two scale per 32 — against
  scaled-F16 activations, dotted in F32-accumulating MFMA, with no
  activation quantization at all. The fork has now added a W4A16 MXFP4
  FlyDSL kernel for gfx908 (`aiter_mxfp4_experts_gfx908`, fork revision
  `fa4ad3960a`): it decodes E2M1 in registers and replays out-of-window
  E8M0 blocks in exact F32 order. The provider is the selected
  implementation of the grouped large path in `ep4mxfp4`; a single-pass
  strict-gate A/B against `ep4exact` matched every output digest bitwise
  and passed all five metrics (ratios 1.0069, 1.0496, 1.0042, 1.0837,
  1.0020; [report](../tools/mi100/results/2026-12-31-mxfp4-ab.json)). The
  decode GEMV path (`grouped_mxfp4_gemv_wave64`) remains Loom's; the
  W4A8 conversion is no longer required for the grouped large path.
- **The gated-delta recurrence.** The fork carries the chunked
  gated-delta-rule prefill, a split update and a packed BF16 decode, and
  int8-vllm names a GDN attention backend; none has a gfx908 op test, and
  the fork's own README suspects its GDN modules are unused by the serving
  stack, which runs the recurrence through FLA Triton kernels. The
  recurrence is the third largest prefill cost. A new FlyDSL gfx908 decode
  recurrence kernel (`gfx908_gdp_recurrent.py`, fork `8249e07316`) is
  integrated as a bitwise-matching provider (`aiter_gdp_recurrent.loom`)
  and is faster in an isolated 32-launch graph (4.541 against 4.829 µs per
  call), but the unchanged strict served gate rejects it on all three
  decode metrics (0.9903, 0.9928, 0.9848) while prefill is neutral and all
  digests match. It is therefore not a qualified default. The fork's BF16/f16
  chunk path still changes numerics and has not replaced Loom's exact path.
  An exact f32 split of Loom's `recurrent_chunk` (`chunk-split`/`exact` at
  `1f5fcb6`) computes chunk-parallel T/inverse tiles in a prep kernel and
  runs the state-dependent apply kernel with a chunk workspace. Its first
  split-only gate (`b4f7370`) matched every digest and improved prefill by
  1.3%/1.2% but regressed decode; reading the epoch span count inside fixed
  GDP grids and looping active spans per workgroup removed 32 decode
  launch-count dispatches (1,130 to 1,098). The combined `ep4loop` strict
  gate then matched every digest and passed all five metrics
  (1.0329/1.0155/1.0315/1.0131/1.0360;
  `results/2026-12-31-exact-gdn-split-loop-ab.json`), so the exact split
  and fixed-grid span loop are adopted on the exact source branch. Verdict:
  decode provider rejected on served performance; exact chunk replacement
  and count-dispatch reduction qualified and adopted.
  Separately, the new int8 G128 KV-cache writer (`gfx908_kv_cache_g128.py`,
  fork `598f5584da`) matches the Triton G128 writer byte for byte, is checked
  in as provider `tools/mi100/aiter_kv_cache_g128.loom` with gfx908 code
  object `aiter_kv_cache_g128_gfx908.co`, ABI/fixture tests and record
  (`results/2026-12-31-kv-cache-g128-provider.json`), and the int8-vllm
  unified/QSA G128 differential tests pass 4/4 on the node
  (`results/2026-12-31-attention-g128-qualification.json`). The opt-in
  Mistral5 model-source branch `int8-kv` at `64c5209` now wires the writer
  with a matched packed int8 G128 K/V read path into both sparse-attention
  commands; the repacked 9 sparse and 13 TP GPU witnesses pass, but the
  strict `ep4loop` vs `ep4kv` AB gate rejected it because cold/warmed decode
  digests changed and all five metrics regressed
  (`results/2027-01-01-int8-kv-ep4loop.json`). The default remains the exact
  BF16 cache. The three QSA FlyDSL targets
  (`aiter_qsa_indexer_score_gfx908`, `aiter_qsa_union_plan_gfx908`,
  `aiter_qsa_union_attn_gfx908`) are now checked in with code-object records,
  provider families and a selection fixture, and their provider source is
  linked automatically into Qwen4Exp products (`lib/kernels/attention/qsa`);
  the NemoChonk served graph is unaffected because it uses Mistral5 sparse
  attention.
  The fork's Q8_0->GS128 packed projection is integrated as an opt-in
  provider (`aiter_packed_projection.loom`) with checked-in MT=1/MT=2 code
  objects and selection fixtures; the int8 G128 activation consumer
  (`aiter_g128_projection.loom`) and prep kernels (fork `ca05fd1dc4`,
  formatted at `cd656082a8`) are checked in with bitwise helper tests and a
  four-dispatch composition
  fixture with `aiter_fused_ar_norm_int8_g128_f32_w4`. Both paths change
  numerics relative to the bitwise-qualified defaults, and the default
  NemoChonk graph has no int8-G128 consumer sites, so neither is defaulted.
  The earlier `int8-fused` branch (`bfa45d6`) wired the 3,072-wide residual
  provider through a `wide_residual` mode-2 adapter and `fused_input_prepare`
  bridge; `ep4int8` executed 32 fused/scale/cast calls per submission but
  all five metrics regressed (0.5422--0.6714) and all output digests changed,
  so the strict gate rejected it. The improved opt-in `fused-latent` branch
  (`5ac34cd`) wires a 768-wide `@collective.allreduce_rms_int8_g128`
  provider directly at the Mistral5 routed-expert latent all-reduce site and
  feeds its INT8 G128 codes/scales into the latent-to-hidden
  `@llm.projection.matrix_int8_g128` consumer. Its GPU accuracy witness
  passes (zero code difference, 4.50e-4 max scale error, KLD 3.82e-6/4.70e-6;
  `results/2027-01-01-aiter-fused-h768-qualification.json`); `ep4fl` boots
  and executes 28 fused and 28 packed calls per submission, replacing the 28
  latent all-reduces. The strict `ep4loop` AB gate still rejected it with
  changed digests; absolute throughput fell from 72.2569 to 62.7027 tok/s
  `w5_decode_tok_s`, 1703.5834 to 1624.9542 tok/s `w5_prefill_tok_s`,
  68.3426 to 59.9643 tok/s `w1_warmed_decode_tok_s`, 1550.7781 to 1484.1764
  tok/s `shared_prefix_prefill_tok_s`, and 68.1475 to 59.3161 tok/s
  `shared_prefix_decode_tok_s`
  (`results/2027-01-01-fused-latent-aiter-ep4loop.json`), so it remains
  opt-in/non-default.
  A second opt-in branch (`packed-q8` at `856eb6a`) links the packed
  Q8_0->GS128 provider into the dense composition; its `ep4pack` package
  executed 120 `packed_all<2,1>` and 32 `packed_all<1,1>` calls per
  submission in the long-prefill graph, but four of five metrics regressed
  (0.9720--1.0024) and the w5/w1 digests changed, so the strict gate rejects
  it as a default too.

**Stays with Loom.** The fused products — the glue around every adopted
kernel — and the LM head at decode's M, where the projection crossover
applies with N the vocabulary.

## What the inventory changes

- Part 0's scale-contract item is answered for the projections: the fork
  consumes Q8_0 natively and pays the GS128 requantization inside, at the
  measured cost above. What remains of that item is the KV and expert
  formats.
- The decode-small-M exception is not hypothetical: on the one measured
  shape Loom's GEMV beats the fork's best variant at M = 1 by 16%.
- The fork's older paged decode kernel, `paged_attn_decode_int8_pthead_gfx908.hip`,
  which this project measured, produced nonfinite values in 50 of 168
  configurations at the recorded revision — a segment whose live rows were
  all masked overflowed on the mask sentinel — and a median relative L2 of
  1.12% with the diagnostic fix. It is not the unified attention, whose
  latest commit fixes that class of masked row, and it should not be
  adopted.
- Four regions are adopted by default or pending one qualification; two
  are now qualified (MXFP4 experts `aiter_mxfp4_experts_gfx908` and dense
  Q8 prefill/decode `aiter_q8_*`), while the recurrence remains blocked on
  qualification and the decode expert GEMV remains Loom's.
- The experts decision was made by commissioning a W4A16 MXFP4 kernel on
  gfx908 instead of converting the model's weights to W4A8 affine. It is
  selected for the grouped large path; decode's `grouped_mxfp4_gemv_wave64`
  and the other Loom kernels remain the fallback for shapes the provider
  does not cover.
- The fork also carries `gfx908_q4_gs32_attn` and `gfx908_q4_gs32_prefill`,
  a port of int8-vllm's dense paged attention for a four-bit, group-of-32
  K/V cache. That is a third cache format, neither Loom's BF16 nor the
  int8 G128 the unified attention reads, so it is not a candidate for
  this model unless the serving stack's cache format is adopted as well.
