// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pure distributed-collective and tensor-parallel planning.
//
// These planners turn normalized region tasks and tensor shapes into rank
// shard layouts, collective classifications, communication schedules and
// placement decisions. They perform no runtime work; the distributed runtime
// and code generation consume the resulting plans.

#ifndef LOOM_ANALYSIS_DISTRIBUTED_PLAN_H_
#define LOOM_ANALYSIS_DISTRIBUTED_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/execution_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_DISTRIBUTED_MAX_RANKS 16
#define LOOM_DISTRIBUTED_MAX_TENSOR_RANK 4

typedef struct loom_distributed_tensor_t {
  // Logical tensor extents, outermost axis first.
  uint64_t dims[LOOM_DISTRIBUTED_MAX_TENSOR_RANK];
  uint8_t rank;
  // Bytes per element.
  uint32_t element_bytes;
} loom_distributed_tensor_t;

typedef enum loom_distributed_collective_kind_e {
  LOOM_DISTRIBUTED_COLLECTIVE_NONE = 0,
  LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE = 1,
  LOOM_DISTRIBUTED_COLLECTIVE_REDUCE_SCATTER = 2,
  LOOM_DISTRIBUTED_COLLECTIVE_ALLGATHER = 3,
  LOOM_DISTRIBUTED_COLLECTIVE_POINT_TO_POINT = 4,
} loom_distributed_collective_kind_t;

typedef struct loom_distributed_shard_t {
  // Participating rank.
  uint32_t rank;
  // Byte offset of this shard in the unsharded tensor.
  uint64_t byte_offset;
  // Byte extent of this shard.
  uint64_t byte_extent;
  // Element offset along the split axis.
  uint64_t element_offset;
  // Element extent along the split axis.
  uint64_t element_extent;
} loom_distributed_shard_t;

typedef struct loom_distributed_shard_plan_t {
  // Axis selected for sharding.
  uint8_t split_axis;
  // Number of nonempty shards.
  iree_host_size_t shard_count;
  loom_distributed_shard_t* shards;
  // True when every rank received an equal element extent.
  bool balanced;
} loom_distributed_shard_plan_t;

typedef struct loom_distributed_collective_t {
  // Producing and consuming task ordinals in the normalized region.
  uint32_t producer;
  uint32_t consumer;
  loom_distributed_collective_kind_t kind;
  uint32_t rank_mask;
  uint64_t bytes;
} loom_distributed_collective_t;

typedef struct loom_distributed_collective_plan_t {
  loom_distributed_collective_t* collectives;
  iree_host_size_t collective_count;
} loom_distributed_collective_plan_t;

typedef struct loom_distributed_phase_t {
  uint32_t* collective_indices;
  iree_host_size_t collective_count;
} loom_distributed_phase_t;

typedef struct loom_distributed_schedule_t {
  loom_distributed_phase_t* phases;
  iree_host_size_t phase_count;
  // Number of collectives fused into earlier equivalents.
  iree_host_size_t fused_count;
} loom_distributed_schedule_t;

typedef struct loom_distributed_overlap_t {
  // Indices into the compute and collective input arrays.
  int32_t compute_index;
  int32_t collective_index;
} loom_distributed_overlap_t;

typedef struct loom_distributed_overlap_plan_t {
  loom_distributed_overlap_t* pairs;
  iree_host_size_t pair_count;
} loom_distributed_overlap_plan_t;

typedef struct loom_distributed_sync_t {
  uint32_t rank_mask;
  // Monotonic source order ordinal.
  uint32_t ordinal;
} loom_distributed_sync_t;

typedef enum loom_distributed_placement_e {
  LOOM_DISTRIBUTED_PLACEMENT_COHERENT = 0,
  LOOM_DISTRIBUTED_PLACEMENT_PEER = 1,
} loom_distributed_placement_t;

typedef struct loom_distributed_placement_plan_t {
  loom_distributed_placement_t placement;
  // Physical device index for each logical rank.
  uint32_t device_for_rank[LOOM_DISTRIBUTED_MAX_RANKS];
  uint32_t rank_count;
  // Estimated aggregate link weight of the selected mapping.
  uint64_t link_weight;
} loom_distributed_placement_plan_t;

// Shards |tensor| along |split_axis| into |rank_count| contiguous pieces.
// The final shard absorbs any remainder. Returns INVALID_ARGUMENT when the
// axis is out of range or there are no elements to distribute.
iree_status_t loom_distributed_plan_shard(
    const loom_distributed_tensor_t* tensor, uint32_t rank_count,
    uint8_t split_axis, iree_arena_allocator_t* arena,
    loom_distributed_shard_plan_t* out_plan);

// Chooses the axis that maximizes the smallest shard while remaining exactly
// divisible by |rank_count|. If no axis is divisible, the largest axis is
// split with a remainder shard. Also selects all-reduce for reductions and
// all-gather for pure distribution.
iree_status_t loom_distributed_plan_tensor_parallel(
    const loom_distributed_tensor_t* tensor, uint32_t rank_count,
    iree_arena_allocator_t* arena,
    loom_distributed_shard_plan_t* out_plan,
    loom_distributed_collective_kind_t* out_collective);

// Classifies every collective task in |region|. Multiple producers with one
// consumer are reduce-scatter; one producer with multiple consumers is
// all-gather; mixed fan-in/fan-out is all-reduce; a single producer and
// consumer is point-to-point.
iree_status_t loom_distributed_plan_recognize_collectives(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_distributed_collective_plan_t* out_plan);

// Fuses consecutive collectives with the same kind and rank mask. The first
// collective keeps its endpoints and absorbs the bytes of later equivalents.
iree_status_t loom_distributed_plan_fuse_collectives(
    const loom_distributed_collective_t* collectives,
    iree_host_size_t count, iree_arena_allocator_t* arena,
    loom_distributed_collective_plan_t* out_plan);

// Orders collectives by producing task, then consuming task, then kind, and
// groups them into dependency phases. Every input collective appears once.
iree_status_t loom_distributed_plan_schedule(
    const loom_distributed_collective_t* collectives,
    iree_host_size_t count, iree_arena_allocator_t* arena,
    loom_distributed_schedule_t* out_schedule);

// Pairs independent compute tasks with collectives for overlap. |independent|
// is a row-major compute_count x collective_count byte matrix. Each compute
// task and collective is used at most once.
iree_status_t loom_distributed_plan_overlap(
    iree_host_size_t compute_count, iree_host_size_t collective_count,
    const uint8_t* independent, iree_arena_allocator_t* arena,
    loom_distributed_overlap_plan_t* out_plan);

// Removes consecutive synchronizations with the same rank mask, retaining the
// first in each run. Returns the retained source ordinals.
iree_status_t loom_distributed_plan_eliminate_sync(
    const loom_distributed_sync_t* syncs, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_retained,
    iree_host_size_t* out_count);

// Chooses the reduction rank with the largest local payload, minimizing the
// bytes moved off-rank. Ties select the lowest rank. Returns UINT32_MAX when
// all local payloads are zero.
uint32_t loom_distributed_plan_reduction_placement(
    const uint64_t* local_bytes, uint32_t rank_count);

// Assigns logical ranks to physical devices greedily by descending link
// weight. |link_weight| is a row-major rank_count x rank_count matrix; the
// diagonal is ignored. The mapping is deterministic and bandwidth-first.
iree_status_t loom_distributed_plan_topology_placement(
    uint32_t rank_count, const uint64_t* link_weight,
    iree_arena_allocator_t* arena,
    loom_distributed_placement_plan_t* out_plan);

// Splits collectives into |stage_count| pipelined stages round-robin and
// returns the stage index of each input collective.
iree_status_t loom_distributed_plan_pipeline(
    iree_host_size_t collective_count, uint32_t stage_count,
    iree_arena_allocator_t* arena, uint32_t** out_stages);

// Computes max-min rank work skew and the mean work per rank.
void loom_distributed_plan_rank_skew(const uint64_t* rank_work_ns,
                                     uint32_t rank_count,
                                     uint64_t* out_max_skew_ns,
                                     uint64_t* out_mean_ns);

// Selects peer placement only when the measured peer gain reaches |min_gain|,
// no rank reported an error, and the control/peer runs used the same workload.
bool loom_distributed_plan_safe_peer_adoption(
    double control_rate, double peer_rate, double min_gain,
    uint32_t peer_error_count, bool same_workload);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_DISTRIBUTED_PLAN_H_
