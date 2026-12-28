// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pure resource-planning primitives for register allocation, scheduling,
// memory hierarchy, matrix contraction, quantized GEMV, sparse/MoE execution,
// and recurrent/attention transformations.
//
// These planners turn measured or static resource facts into deterministic
// implementation decisions. They own no IR and perform no compilation; target
// lowering and transform passes consume the decisions. Outputs are caller-arena
// owned.

#ifndef LOOM_ANALYSIS_RESOURCE_PLAN_H_
#define LOOM_ANALYSIS_RESOURCE_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Register allocation and occupancy
// ---------------------------------------------------------------------------

typedef struct loom_resource_live_interval_t {
  uint32_t value_id;
  // Inclusive begin and exclusive end instruction ordinals.
  uint32_t begin;
  uint32_t end;
  // Estimated registers live for this interval.
  uint32_t registers;
  // Cost of one spill/reload at a split point.
  uint32_t spill_cost;
} loom_resource_live_interval_t;

typedef struct loom_resource_split_t {
  uint32_t value_id;
  // Instruction ordinal at which to split the live range.
  uint32_t split_at;
} loom_resource_split_t;

typedef struct loom_resource_split_plan_t {
  loom_resource_split_t* splits;
  iree_host_size_t split_count;
  // Estimated peak register pressure after splitting.
  uint32_t peak_registers;
} loom_resource_split_plan_t;

// Chooses profitable split points for intervals that cross a pressure peak.
// A split is retained when it reduces the estimated peak by at least one
// register and the spill cost is below |max_split_cost|.
iree_status_t loom_resource_plan_live_range_splits(
    const loom_resource_live_interval_t* intervals, iree_host_size_t count,
    uint32_t max_pressure, uint32_t max_split_cost, iree_arena_allocator_t* arena,
    loom_resource_split_plan_t* out_plan);

// Balances a joint VGPR/SGPR/AGPR budget. The returned budgets preserve the
// requested total while respecting per-class ceilings and the occupancy floor.
bool loom_resource_plan_register_budget(uint32_t vgpr, uint32_t sgpr,
                                        uint32_t agpr, uint32_t occupancy_floor,
                                        uint32_t out_vgpr[1],
                                        uint32_t out_sgpr[1],
                                        uint32_t out_agpr[1]);

typedef struct loom_resource_pressure_task_t {
  uint32_t id;
  uint32_t pressure;
  uint32_t latency_ns;
} loom_resource_pressure_task_t;

// Orders independent tasks so the peak simultaneous pressure is minimized,
// breaking ties by latency then task ID.
iree_status_t loom_resource_plan_pressure_schedule(
    const loom_resource_pressure_task_t* tasks, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order);

typedef enum loom_resource_rematerialization_e {
  LOOM_RESOURCE_REMATERIALIZATION_KEEP = 0,
  LOOM_RESOURCE_REMATERIALIZATION_REMATERIALIZE = 1,
  LOOM_RESOURCE_REMATERIALIZATION_SPILL = 2,
} loom_resource_rematerialization_t;

typedef struct loom_resource_value_cost_t {
  uint32_t value_id;
  uint32_t rematerialize_cost_ns;
  uint32_t spill_cost_ns;
} loom_resource_value_cost_t;

// Chooses rematerialization when it is cheaper than a spill/reload.
iree_status_t loom_resource_plan_rematerialization(
    const loom_resource_value_cost_t* values, iree_host_size_t count,
    iree_arena_allocator_t* arena, loom_resource_rematerialization_t** out_choices);

typedef struct loom_resource_candidate_t {
  uint32_t id;
  uint32_t spill_count;
  uint32_t latency_ns;
} loom_resource_candidate_t;

// Selects the candidate with the fewest spills, then the lowest latency.
bool loom_resource_plan_transformation(
    const loom_resource_candidate_t* candidates, iree_host_size_t count,
    uint32_t max_spills, uint32_t* out_candidate);

// Derives an occupancy target from measured throughput and a reference
// throughput at 100% occupancy. The target is clamped to [floor, 100].
uint32_t loom_resource_plan_occupancy_target(double measured_throughput,
                                             double reference_throughput,
                                             uint32_t floor_percent);

// ---------------------------------------------------------------------------
// Instruction scheduling and latency hiding
// ---------------------------------------------------------------------------

typedef struct loom_resource_schedule_node_t {
  uint32_t id;
  uint32_t latency_ns;
  uint32_t depth;
} loom_resource_schedule_node_t;

// Assigns nodes to software-pipeline stages, preserving depth order and
// respecting |stage_count|. Returns the stage ordinal of each input node.
iree_status_t loom_resource_plan_pipeline_stages(
    const loom_resource_schedule_node_t* nodes, iree_host_size_t count,
    uint32_t stage_count, iree_arena_allocator_t* arena, uint32_t** out_stages);

// Chooses a prefetch distance from trip count, memory latency and issue rate.
uint32_t loom_resource_plan_prefetch_distance(uint32_t trip_count,
                                              uint32_t latency_ns,
                                              uint32_t issue_rate_ns);

// Splits a reduction of |value_count| values into |chain_count| independent
// accumulator chains, distributing values as evenly as possible.
iree_status_t loom_resource_plan_accumulator_chains(
    uint32_t value_count, uint32_t chain_count, iree_arena_allocator_t* arena,
    uint32_t** out_chain_counts);

// Orders nodes by descending latency so long-latency work issues first.
iree_status_t loom_resource_plan_latency_order(
    const loom_resource_schedule_node_t* nodes, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order);

// Removes redundant wait entries that are covered by a later wait.
iree_status_t loom_resource_plan_wait_minimization(
    const uint32_t* waits, iree_host_size_t count, iree_arena_allocator_t* arena,
    uint32_t** out_kept);

// Schedules loads at least |minimum_distance| instructions before their use.
iree_status_t loom_resource_plan_load_distance(
    const uint32_t* use_ordinals, iree_host_size_t count,
    uint32_t minimum_distance, iree_arena_allocator_t* arena,
    uint32_t** out_load_ordinals);

// Chooses a loop peel count so the peeled iterations cover at least
// |minimum_peel| iterations without exceeding |trip_count|.
uint32_t loom_resource_plan_loop_peel(uint32_t trip_count,
                                      uint32_t minimum_peel);

// Chooses a pipeline depth from trip count and vector pressure.
uint32_t loom_resource_plan_pipeline_depth(uint32_t trip_count,
                                           uint32_t vector_pressure);

// Chooses the number of buffers needed to hide |stage_count| stages.
uint32_t loom_resource_plan_buffering(uint32_t stage_count);

// ---------------------------------------------------------------------------
// Memory hierarchy
// ---------------------------------------------------------------------------

typedef struct loom_resource_layout_t {
  uint32_t bytes;
  uint32_t stride;
  uint8_t rank;
} loom_resource_layout_t;

// Propagates a source layout across a chain of reshapes, preserving byte
// order and validating that total byte counts match.
iree_status_t loom_resource_plan_layout_propagation(
    const loom_resource_layout_t* layouts, iree_host_size_t count,
    iree_arena_allocator_t* arena, loom_resource_layout_t** out_layouts);

// Selects values to keep register-resident under a register budget.
iree_status_t loom_resource_plan_register_reuse(
    const uint32_t* live_registers, iree_host_size_t count,
    uint32_t register_budget, iree_arena_allocator_t* arena, uint8_t** out_keep);

// Chooses workgroup-LDS staging when reuse and byte count justify it.
bool loom_resource_plan_lds_staging(uint32_t bytes, uint32_t reuse_count,
                                   uint32_t lds_capacity);

// Computes bank-conflict-free padding for a workgroup row.
uint32_t loom_resource_plan_padding(uint32_t bytes, uint32_t bank_count,
                                    uint32_t bank_bytes);

typedef enum loom_resource_cache_policy_e {
  LOOM_RESOURCE_CACHE_DEFAULT = 0,
  LOOM_RESOURCE_CACHE_STREAMING = 1,
  LOOM_RESOURCE_CACHE_NON_TEMPORAL = 2,
} loom_resource_cache_policy_t;

// Selects a cache policy from reuse distance and access width.
loom_resource_cache_policy_t loom_resource_plan_cache_policy(
    uint32_t reuse_distance, uint32_t access_bytes);

typedef struct loom_resource_transient_t {
  uint32_t id;
  uint32_t first_level;
  uint32_t last_level;
  uint32_t bytes;
  uint32_t alignment;
} loom_resource_transient_t;

typedef struct loom_resource_transient_offset_t {
  uint32_t id;
  uint64_t offset;
} loom_resource_transient_offset_t;

// Reuses transient slots whose level lifetimes do not overlap.
iree_status_t loom_resource_plan_transient_reuse(
    const loom_resource_transient_t* transients, iree_host_size_t count,
    iree_arena_allocator_t* arena,
    loom_resource_transient_offset_t** out_offsets, uint64_t* out_extent);

typedef struct loom_resource_traffic_t {
  uint64_t compulsory_bytes;
  uint64_t avoidable_bytes;
} loom_resource_traffic_t;

// Splits measured traffic into compulsory and avoidable bytes using a
// compulsory floor derived from the logical input/output footprint.
loom_resource_traffic_t loom_resource_plan_traffic(uint64_t logical_bytes,
                                                   uint64_t measured_bytes);

// ---------------------------------------------------------------------------
// Matrix and contraction planning
// ---------------------------------------------------------------------------

typedef enum loom_resource_matrix_layout_e {
  LOOM_RESOURCE_MATRIX_LAYOUT_ROW_MAJOR = 0,
  LOOM_RESOURCE_MATRIX_LAYOUT_COL_MAJOR = 1,
  LOOM_RESOURCE_MATRIX_LAYOUT_BLOCKED = 2,
} loom_resource_matrix_layout_t;

// Chooses a fragment layout from operand shape and reuse.
loom_resource_matrix_layout_t loom_resource_plan_matrix_layout(
    uint32_t m, uint32_t n, uint32_t k, uint32_t reuse_count);

// Selects operands to stage in workgroup memory under an LDS budget.
iree_status_t loom_resource_plan_operand_staging(
    const uint32_t* operand_bytes, iree_host_size_t count,
    uint64_t lds_capacity, iree_arena_allocator_t* arena, uint8_t** out_staged);

// Splits a K dimension into |stage_count| roughly equal MFMA stages.
iree_status_t loom_resource_plan_matrix_pipeline(
    uint32_t k, uint32_t stage_count, iree_arena_allocator_t* arena,
    uint32_t** out_stage_k);

// Orders matrix tiles by descending estimated arithmetic intensity.
iree_status_t loom_resource_plan_matrix_tile_order(
    const uint32_t* tile_intensities, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order);

// Fuses adjacent epilogues when their combined register cost fits the budget.
iree_status_t loom_resource_plan_matrix_epilogue(
    const uint32_t* epilogue_registers, iree_host_size_t count,
    uint32_t register_budget, iree_arena_allocator_t* arena, uint8_t** out_fused);

// Plans multiple matrix outputs sharing a reduction.
iree_status_t loom_resource_plan_matrix_outputs(
    uint32_t output_count, uint32_t reduction_count, iree_arena_allocator_t* arena,
    uint32_t** out_reductions);

// Computes a specialized tail tile for an irregular matrix edge.
void loom_resource_plan_matrix_tail(uint32_t m, uint32_t n, uint32_t tile_m,
                                   uint32_t tile_n, uint32_t out_tail[2]);

// Selects a small-batch matrix implementation.
const char* loom_resource_plan_matrix_small_batch(uint32_t m, uint32_t n,
                                                  uint32_t k);

// Builds a deterministic selection table from measured candidates.
iree_status_t loom_resource_plan_matrix_selection(
    const loom_resource_candidate_t* candidates, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_table);

// ---------------------------------------------------------------------------
// Quantized GEMV planning
// ---------------------------------------------------------------------------

typedef struct loom_resource_gemv_plan_t {
  uint32_t rows_per_workgroup;
  uint32_t k_specialization;
  uint32_t vector_width;
  bool fuse_decode;
  bool fuse_scale;
  bool narrow_output;
} loom_resource_gemv_plan_t;

// Plans activation reuse, weight streaming, decode/scale fusion, reduction
// selection, multi-row workgroups, K specialization and narrow-output handling.
loom_resource_gemv_plan_t loom_resource_plan_gemv(uint32_t rows, uint32_t k,
                                                  uint32_t threads,
                                                  uint32_t vector_width);

// ---------------------------------------------------------------------------
// Sparse/MoE planning
// ---------------------------------------------------------------------------

typedef struct loom_resource_sparse_task_t {
  uint32_t id;
  uint32_t live_rows;
  uint32_t padded_rows;
  uint32_t weight_bytes;
} loom_resource_sparse_task_t;

typedef struct loom_resource_sparse_plan_t {
  uint32_t* task_ids;
  iree_host_size_t task_count;
  // Rows removed by compaction and empty-work elimination.
  uint32_t compacted_rows;
  uint32_t eliminated_rows;
  // Expert groups after live-row compaction.
  uint32_t expert_groups;
} loom_resource_sparse_plan_t;

// Compacts live rows, eliminates empty work and groups experts.
iree_status_t loom_resource_plan_sparse(
    const loom_resource_sparse_task_t* tasks, iree_host_size_t count,
    uint32_t group_bytes, iree_arena_allocator_t* arena,
    loom_resource_sparse_plan_t* out_plan);

// Distributes expert work across ranks proportional to live rows.
iree_status_t loom_resource_plan_expert_distribution(
    const uint32_t* expert_rows, iree_host_size_t count, uint32_t rank_count,
    iree_arena_allocator_t* arena, uint32_t** out_rows_per_rank);

// Plans padding-aware grouped matrix execution.
uint32_t loom_resource_plan_padding_group(uint32_t rows, uint32_t alignment);

// ---------------------------------------------------------------------------
// Recurrent and attention planning
// ---------------------------------------------------------------------------

typedef struct loom_resource_chunk_t {
  uint32_t first;
  uint32_t count;
} loom_resource_chunk_t;

// Chunks a token sequence while preserving state traffic boundaries.
iree_status_t loom_resource_plan_chunks(uint32_t tokens, uint32_t chunk_size,
                                       iree_arena_allocator_t* arena,
                                       loom_resource_chunk_t** out_chunks,
                                       iree_host_size_t* out_count);

// Chooses recurrent state residency (registers, workgroup or global).
const char* loom_resource_plan_state_residency(uint32_t state_bytes,
                                               uint32_t threads);

// Recognizes an associative scan from a combine kind and value count.
bool loom_resource_plan_scan_recognition(const char* combine_kind,
                                         uint32_t value_count);

// Chooses attention split/merge geometry and KV layout.
typedef struct loom_resource_attention_plan_t {
  uint32_t query_tile;
  uint32_t key_tile;
  uint32_t split_count;
  bool fuse_score;
  bool online_softmax;
  bool kv_transposed;
} loom_resource_attention_plan_t;

loom_resource_attention_plan_t loom_resource_plan_attention(
    uint32_t query_len, uint32_t key_len, uint32_t head_dim,
    uint32_t threads);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_RESOURCE_PLAN_H_
