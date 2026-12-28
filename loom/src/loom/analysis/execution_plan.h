// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pure whole-region execution planning primitives.
//
// The planner consumes a normalized task/dependency region and produces
// deterministic scheduling, lifetime, placement, fusion, overlap and
// synchronization decisions. It owns no IR and performs no hardware work;
// targets and command planners translate these decisions into executable
// schedules. All output storage is caller-arena owned.

#ifndef LOOM_ANALYSIS_EXECUTION_PLAN_H_
#define LOOM_ANALYSIS_EXECUTION_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_execution_task_kind_e {
  LOOM_EXECUTION_TASK_COMPUTE = 0,
  LOOM_EXECUTION_TASK_COLLECTIVE = 1,
  LOOM_EXECUTION_TASK_TRANSFER = 2,
  LOOM_EXECUTION_TASK_BARRIER = 3,
} loom_execution_task_kind_t;

typedef enum loom_execution_dependency_kind_e {
  LOOM_EXECUTION_DEPENDENCY_DATA = 0,
  LOOM_EXECUTION_DEPENDENCY_ORDER = 1,
  LOOM_EXECUTION_DEPENDENCY_COLLECTIVE = 2,
} loom_execution_dependency_kind_t;

// One scheduled operation in a normalized region.
typedef struct loom_execution_task_t {
  // Dense task ordinal. IDs must be unique and less than task_count.
  uint32_t id;
  loom_execution_task_kind_t kind;
  // Estimated device cost of one execution.
  uint32_t cost_ns;
  // Relative execution frequency used to weight repeated regions.
  uint32_t execution_frequency;
  // Launch geometry and resource footprint.
  uint32_t workgroups;
  uint32_t threads;
  uint32_t registers;
  uint32_t storage_bytes;
  // Interconnect bytes moved by a collective/transfer task.
  uint32_t communication_bytes;
  // Bitmask of participating ranks. Zero means rank-local work.
  uint32_t rank_mask;
  // Number of implementation alternatives available for this task.
  uint32_t implementation_count;
} loom_execution_task_t;

typedef struct loom_execution_dependency_t {
  // Producing task ordinal.
  uint32_t producer;
  // Consuming task ordinal.
  uint32_t consumer;
  loom_execution_dependency_kind_t kind;
  // Logical bytes crossing the edge.
  uint64_t bytes;
} loom_execution_dependency_t;

typedef struct loom_execution_region_t {
  const loom_execution_task_t* tasks;
  iree_host_size_t task_count;
  const loom_execution_dependency_t* dependencies;
  iree_host_size_t dependency_count;
  // Number of participating ranks. Zero is treated as one rank.
  uint32_t rank_count;
} loom_execution_region_t;

// One implementation alternative for a task.
typedef struct loom_execution_implementation_t {
  uint32_t task_id;
  // Stable alternative ordinal within the task.
  uint32_t ordinal;
  uint32_t cost_ns;
  uint32_t registers;
  uint32_t storage_bytes;
} loom_execution_implementation_t;

typedef struct loom_execution_order_t {
  // Task IDs in a deterministic topological order.
  uint32_t* task_ids;
  iree_host_size_t task_count;
} loom_execution_order_t;

typedef struct loom_execution_lifetime_t {
  uint32_t task_id;
  // Topological levels at which this task's intermediate becomes live and
  // retires. A task with no consumers retires at its own level.
  uint32_t first_level;
  uint32_t last_level;
  // Assigned placement offset, or UINT64_MAX when the task has no storage.
  uint64_t storage_offset;
  uint64_t storage_bytes;
} loom_execution_lifetime_t;

typedef struct loom_execution_lifetime_plan_t {
  loom_execution_lifetime_t* tasks;
  iree_host_size_t task_count;
  // Maximum simultaneous intermediate bytes.
  uint64_t peak_storage_bytes;
  // End of the compact placement slab.
  uint64_t placement_extent_bytes;
} loom_execution_lifetime_plan_t;

typedef struct loom_execution_level_t {
  uint32_t* task_ids;
  iree_host_size_t task_count;
} loom_execution_level_t;

typedef struct loom_execution_parallelism_t {
  loom_execution_level_t* levels;
  iree_host_size_t level_count;
  // Width of the widest level.
  iree_host_size_t maximum_width;
} loom_execution_parallelism_t;

typedef struct loom_execution_fusion_group_t {
  uint32_t* task_ids;
  iree_host_size_t task_count;
  // Combined estimated resource footprint of the group.
  uint32_t registers;
  uint32_t storage_bytes;
} loom_execution_fusion_group_t;

typedef struct loom_execution_fusion_plan_t {
  loom_execution_fusion_group_t* groups;
  iree_host_size_t group_count;
} loom_execution_fusion_plan_t;

typedef enum loom_execution_materialization_e {
  LOOM_EXECUTION_MATERIALIZATION_UNKNOWN = 0,
  LOOM_EXECUTION_MATERIALIZATION_MATERIALIZE = 1,
  LOOM_EXECUTION_MATERIALIZATION_RECOMPUTE = 2,
} loom_execution_materialization_t;

typedef struct loom_execution_materialization_decision_t {
  uint32_t producer;
  uint32_t consumer;
  loom_execution_materialization_t decision;
} loom_execution_materialization_decision_t;

typedef struct loom_execution_overlap_wave_t {
  uint32_t* task_ids;
  iree_host_size_t task_count;
} loom_execution_overlap_wave_t;

typedef struct loom_execution_overlap_plan_t {
  loom_execution_overlap_wave_t* waves;
  iree_host_size_t wave_count;
} loom_execution_overlap_plan_t;

typedef struct loom_execution_workgroup_mapping_t {
  // Workgroups assigned to each task, indexed by task ID.
  uint32_t* workgroups;
  iree_host_size_t task_count;
  // Total assigned workgroups.
  uint64_t total_workgroups;
} loom_execution_workgroup_mapping_t;

typedef struct loom_execution_comm_boundary_t {
  // Task before which communication must complete or begin.
  uint32_t task_id;
  // True when the boundary is a collective rather than a rank-mask change.
  bool collective;
  // Participating ranks at the boundary.
  uint32_t rank_mask;
} loom_execution_comm_boundary_t;

typedef struct loom_execution_comm_plan_t {
  loom_execution_comm_boundary_t* boundaries;
  iree_host_size_t boundary_count;
} loom_execution_comm_plan_t;

typedef enum loom_execution_sync_scope_e {
  LOOM_EXECUTION_SYNC_NONE = 0,
  LOOM_EXECUTION_SYNC_SUBGROUP = 1,
  LOOM_EXECUTION_SYNC_WORKGROUP = 2,
  LOOM_EXECUTION_SYNC_RANK = 3,
} loom_execution_sync_scope_t;

typedef struct loom_execution_sync_t {
  uint32_t task_id;
  loom_execution_sync_scope_t scope;
  // True when an equivalent immediately preceding synchronization makes this
  // one redundant.
  bool redundant;
} loom_execution_sync_t;

typedef struct loom_execution_sync_plan_t {
  loom_execution_sync_t* syncs;
  iree_host_size_t sync_count;
  // Number of redundant synchronizations that can be removed.
  iree_host_size_t redundant_count;
} loom_execution_sync_plan_t;

typedef struct loom_execution_schedule_t {
  // Consolidated submission batches in dependency order.
  loom_execution_overlap_plan_t batches;
  // Stable key over the region's task/dependency structure and alternatives.
  uint64_t reuse_key;
  // Number of dispatches removed by consolidation.
  uint32_t eliminated_dispatches;
  // Number of independent groups that can execute concurrently.
  uint32_t concurrent_groups;
  // True when the region is eligible for persistent execution.
  bool persistent_eligible;
  // Number of device-resident intermediates retained across batches.
  uint32_t device_resident_intermediates;
  // Number of cross-rank coordination points.
  uint32_t cross_rank_points;
  // Number of host-visible submissions after consolidation.
  uint32_t host_submissions;
} loom_execution_schedule_t;

// Validates unique in-range task IDs, valid dependencies and an acyclic
// region. Returns true when the region can be planned.
bool loom_execution_region_validate(const loom_execution_region_t* region);

// Produces a deterministic topological order (smallest task ID first).
iree_status_t loom_execution_region_topological_order(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_order_t* out_order);

// Computes intermediate lifetimes, peak simultaneous storage and a compact
// first-fit placement slab with 16-byte alignment.
iree_status_t loom_execution_region_lifetimes(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_lifetime_plan_t* out_plan);

// Groups tasks by topological level and reports available parallelism.
iree_status_t loom_execution_region_parallelism(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_parallelism_t* out_plan);

// Selects same-level independent compute tasks for multi-operation fusion
// under register and storage budgets. Groups may contain three or more tasks.
iree_status_t loom_execution_region_select_fusion(
    const loom_execution_region_t* region, uint32_t max_registers,
    uint64_t max_storage_bytes, iree_arena_allocator_t* arena,
    loom_execution_fusion_plan_t* out_plan);

// Chooses recomputation when it is cheaper than materializing an intermediate
// and the producer is a pure compute task.
iree_status_t loom_execution_region_materialization(
    const loom_execution_region_t* region, uint32_t recompute_cost_ns,
    uint32_t materialize_cost_ns, iree_arena_allocator_t* arena,
    loom_execution_materialization_decision_t** out_decisions,
    iree_host_size_t* out_count);

// Packs independent same-level tasks into bounded overlap waves.
iree_status_t loom_execution_region_overlap(
    const loom_execution_region_t* region, uint32_t max_concurrency,
    iree_arena_allocator_t* arena, loom_execution_overlap_plan_t* out_plan);

// Distributes workgroups across compute tasks, weighted by cost and frequency.
iree_status_t loom_execution_region_workgroup_map(
    const loom_execution_region_t* region, uint32_t compute_units,
    iree_arena_allocator_t* arena,
    loom_execution_workgroup_mapping_t* out_map);

// Emits communication boundaries where rank participation or collective kind
// changes.
iree_status_t loom_execution_region_communication_boundaries(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_comm_plan_t* out_plan);

// Chooses the cheapest implementation alternative for every task under the
// supplied resource budgets. Tasks with no feasible alternative keep ordinal 0.
iree_status_t loom_execution_region_select_implementations(
    const loom_execution_region_t* region,
    const loom_execution_implementation_t* implementations,
    iree_host_size_t implementation_count, uint32_t max_registers,
    uint64_t max_storage_bytes, iree_arena_allocator_t* arena,
    uint32_t** out_selection);

// Emits synchronization entries for barrier/collective tasks and marks
// immediately redundant same-scope synchronizations.
iree_status_t loom_execution_region_synchronization(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_sync_plan_t* out_plan);

// Builds a consolidated reusable schedule with persistent-execution,
// device-resident, cross-rank and host-submission summaries.
iree_status_t loom_execution_region_schedule(
    const loom_execution_region_t* region, uint32_t max_concurrency,
    iree_arena_allocator_t* arena, loom_execution_schedule_t* out_schedule);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_EXECUTION_PLAN_H_
