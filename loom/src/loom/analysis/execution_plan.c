// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/execution_plan.h"

#include <string.h>

#include "iree/base/internal/math.h"

#define LOOM_EXECUTION_PLAN_ALIGNMENT 16u

static uint64_t loom_execution_plan_align(uint64_t value) {
  return (value + LOOM_EXECUTION_PLAN_ALIGNMENT - 1) &
         ~(uint64_t)(LOOM_EXECUTION_PLAN_ALIGNMENT - 1);
}

static uint64_t loom_execution_plan_mix(uint64_t hash, uint64_t value) {
  hash ^= value;
  return hash * UINT64_C(1099511628211);
}

static iree_status_t loom_execution_plan_levels(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    uint32_t** out_levels, uint32_t* out_level_count,
    loom_execution_order_t* out_order) {
  IREE_RETURN_IF_ERROR(loom_execution_region_topological_order(
      region, arena, out_order));
  uint32_t* levels = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*levels), (void**)&levels));
  memset(levels, 0, region->task_count * sizeof(*levels));
  uint32_t level_count = 1;
  for (iree_host_size_t i = 0; i < out_order->task_count; ++i) {
    const uint32_t task = out_order->task_ids[i];
    uint32_t level = 0;
    for (iree_host_size_t j = 0; j < region->dependency_count; ++j) {
      const loom_execution_dependency_t* dependency =
          &region->dependencies[j];
      if (dependency->consumer == task) {
        level = iree_max(level, levels[dependency->producer] + 1);
      }
    }
    levels[task] = level;
    level_count = iree_max(level_count, level + 1);
  }
  *out_levels = levels;
  *out_level_count = level_count;
  return iree_ok_status();
}

bool loom_execution_region_validate(const loom_execution_region_t* region) {
  if (!region || region->task_count == 0 || !region->tasks) {
    return false;
  }
  for (iree_host_size_t i = 0; i < region->task_count; ++i) {
    if (region->tasks[i].id != i) {
      return false;
    }
  }
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    const loom_execution_dependency_t* dependency = &region->dependencies[i];
    if (!region->dependencies || dependency->producer >= region->task_count ||
        dependency->consumer >= region->task_count ||
        dependency->producer == dependency->consumer) {
      return false;
    }
  }
  // Kahn's algorithm with a system-allocated scratch array. Validation is not
  // on the hot planning path; planners call it once per region.
  uint32_t* indegree = NULL;
  uint32_t* queue = NULL;
  iree_allocator_t allocator = iree_allocator_system();
  iree_status_t status = iree_allocator_malloc_array(
      allocator, region->task_count, sizeof(*indegree), (void**)&indegree);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, region->task_count, sizeof(*queue), (void**)&queue);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, indegree);
    iree_allocator_free(allocator, queue);
    return false;
  }
  memset(indegree, 0, region->task_count * sizeof(*indegree));
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    ++indegree[region->dependencies[i].consumer];
  }
  iree_host_size_t head = 0;
  iree_host_size_t tail = 0;
  for (uint32_t i = 0; i < region->task_count; ++i) {
    if (indegree[i] == 0) {
      queue[tail++] = i;
    }
  }
  while (head < tail) {
    const uint32_t task = queue[head++];
    for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
      const loom_execution_dependency_t* dependency =
          &region->dependencies[i];
      if (dependency->producer == task && --indegree[dependency->consumer] ==
                                             0) {
        queue[tail++] = dependency->consumer;
      }
    }
  }
  const bool acyclic = tail == region->task_count;
  iree_allocator_free(allocator, indegree);
  iree_allocator_free(allocator, queue);
  return acyclic;
}

iree_status_t loom_execution_region_topological_order(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_order_t* out_order) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_order);
  *out_order = (loom_execution_order_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  uint32_t* indegree = NULL;
  uint32_t* queue = NULL;
  uint32_t* order = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*indegree), (void**)&indegree));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*queue), (void**)&queue));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*order), (void**)&order));
  memset(indegree, 0, region->task_count * sizeof(*indegree));
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    ++indegree[region->dependencies[i].consumer];
  }
  // Seed the ready set in ascending task order and keep it sorted. This makes
  // the order deterministic even when several tasks become ready together.
  iree_host_size_t ready_count = 0;
  for (uint32_t i = 0; i < region->task_count; ++i) {
    if (indegree[i] == 0) {
      queue[ready_count++] = i;
    }
  }
  for (iree_host_size_t i = 1; i < ready_count; ++i) {
    const uint32_t key = queue[i];
    iree_host_size_t j = i;
    while (j > 0 && queue[j - 1] > key) {
      queue[j] = queue[j - 1];
      --j;
    }
    queue[j] = key;
  }
  iree_host_size_t head = 0;
  iree_host_size_t produced = 0;
  while (head < ready_count) {
    const uint32_t task = queue[head++];
    order[produced++] = task;
    for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
      const loom_execution_dependency_t* dependency =
          &region->dependencies[i];
      if (dependency->producer == task &&
          --indegree[dependency->consumer] == 0) {
        // Insert the newly ready task into the sorted pending set.
        iree_host_size_t position = ready_count++;
        while (position > head && queue[position - 1] > dependency->consumer) {
          queue[position] = queue[position - 1];
          --position;
        }
        queue[position] = dependency->consumer;
      }
    }
  }
  *out_order = (loom_execution_order_t){
      .task_ids = order,
      .task_count = region->task_count,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_lifetimes(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_lifetime_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_lifetime_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_order_t order = {0};
  uint32_t* levels = NULL;
  uint32_t level_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_execution_plan_levels(region, arena, &levels, &level_count, &order));
  uint32_t* first = NULL;
  uint32_t* last = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*first), (void**)&first));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*last), (void**)&last));
  for (uint32_t i = 0; i < region->task_count; ++i) {
    first[i] = levels[i];
    last[i] = levels[i];
  }
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    const loom_execution_dependency_t* dependency = &region->dependencies[i];
    last[dependency->producer] =
        iree_max(last[dependency->producer], levels[dependency->consumer]);
  }
  uint64_t peak = 0;
  for (uint32_t level = 0; level < level_count; ++level) {
    uint64_t live = 0;
    for (uint32_t task = 0; task < region->task_count; ++task) {
      if (first[task] <= level && level <= last[task]) {
        if (!iree_checked_add_u64(live, region->tasks[task].storage_bytes,
                                  &live)) {
          return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "execution storage overflow");
        }
      }
    }
    peak = iree_max(peak, live);
  }
  uint64_t* offsets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*offsets), (void**)&offsets));
  for (uint32_t i = 0; i < region->task_count; ++i) {
    offsets[i] = UINT64_MAX;
  }
  // Place storage-bearing tasks in order of first use, then task ID.
  uint32_t* placement = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*placement), (void**)&placement));
  iree_host_size_t placement_count = 0;
  for (uint32_t i = 0; i < region->task_count; ++i) {
    if (region->tasks[i].storage_bytes != 0) {
      placement[placement_count++] = i;
    }
  }
  for (iree_host_size_t i = 1; i < placement_count; ++i) {
    const uint32_t key = placement[i];
    iree_host_size_t j = i;
    while (j > 0 &&
           (first[placement[j - 1]] > first[key] ||
            (first[placement[j - 1]] == first[key] &&
             placement[j - 1] > key))) {
      placement[j] = placement[j - 1];
      --j;
    }
    placement[j] = key;
  }
  uint64_t extent = 0;
  for (iree_host_size_t i = 0; i < placement_count; ++i) {
    const uint32_t task = placement[i];
    uint64_t offset = 0;
    bool restarted = true;
    while (restarted) {
      restarted = false;
      for (iree_host_size_t j = 0; j < i; ++j) {
        const uint32_t other = placement[j];
        if (first[other] <= last[task] && last[other] >= first[task]) {
          const uint64_t other_end = offsets[other] == UINT64_MAX
                                         ? 0
                                         : offsets[other] +
                                               region->tasks[other].storage_bytes;
          if (offset < other_end) {
            offset = loom_execution_plan_align(other_end);
            restarted = true;
          }
        }
      }
    }
    offsets[task] = offset;
    extent = iree_max(extent, offset + region->tasks[task].storage_bytes);
  }
  loom_execution_lifetime_t* lifetimes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*lifetimes), (void**)&lifetimes));
  for (uint32_t i = 0; i < region->task_count; ++i) {
    lifetimes[i] = (loom_execution_lifetime_t){
        .task_id = i,
        .first_level = first[i],
        .last_level = last[i],
        .storage_offset = offsets[i],
        .storage_bytes = region->tasks[i].storage_bytes,
    };
  }
  *out_plan = (loom_execution_lifetime_plan_t){
      .tasks = lifetimes,
      .task_count = region->task_count,
      .peak_storage_bytes = peak,
      .placement_extent_bytes = extent,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_parallelism(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_parallelism_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_parallelism_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_order_t order = {0};
  uint32_t* levels = NULL;
  uint32_t level_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_execution_plan_levels(region, arena, &levels, &level_count, &order));
  uint32_t* widths = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, level_count, sizeof(*widths), (void**)&widths));
  memset(widths, 0, level_count * sizeof(*widths));
  for (uint32_t i = 0; i < region->task_count; ++i) {
    ++widths[levels[i]];
  }
  loom_execution_level_t* levels_out = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, level_count, sizeof(*levels_out), (void**)&levels_out));
  memset(levels_out, 0, level_count * sizeof(*levels_out));
  iree_host_size_t maximum = 0;
  for (uint32_t level = 0; level < level_count; ++level) {
    uint32_t* ids = NULL;
    if (widths[level] != 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, widths[level], sizeof(*ids), (void**)&ids));
    }
    levels_out[level].task_ids = ids;
    levels_out[level].task_count = 0;
    maximum = iree_max(maximum, (iree_host_size_t)widths[level]);
  }
  for (iree_host_size_t i = 0; i < order.task_count; ++i) {
    const uint32_t task = order.task_ids[i];
    loom_execution_level_t* level = &levels_out[levels[task]];
    level->task_ids[level->task_count++] = task;
  }
  *out_plan = (loom_execution_parallelism_t){
      .levels = levels_out,
      .level_count = level_count,
      .maximum_width = maximum,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_select_fusion(
    const loom_execution_region_t* region, uint32_t max_registers,
    uint64_t max_storage_bytes, iree_arena_allocator_t* arena,
    loom_execution_fusion_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_fusion_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_parallelism_t parallelism = {0};
  IREE_RETURN_IF_ERROR(
      loom_execution_region_parallelism(region, arena, &parallelism));
  if (max_registers == 0) {
    max_registers = UINT32_MAX;
  }
  loom_execution_fusion_group_t* groups = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, parallelism.level_count, sizeof(*groups), (void**)&groups));
  memset(groups, 0, parallelism.level_count * sizeof(*groups));
  iree_host_size_t group_count = 0;
  for (iree_host_size_t level = 0; level < parallelism.level_count; ++level) {
    const loom_execution_level_t* tasks = &parallelism.levels[level];
    iree_host_size_t begin = 0;
    while (begin < tasks->task_count) {
      if (region->tasks[tasks->task_ids[begin]].kind !=
          LOOM_EXECUTION_TASK_COMPUTE) {
        ++begin;
        continue;
      }
      uint32_t registers = 0;
      uint64_t storage = 0;
      iree_host_size_t end = begin;
      while (end < tasks->task_count) {
        const loom_execution_task_t* task = &region->tasks[tasks->task_ids[end]];
        if (task->kind != LOOM_EXECUTION_TASK_COMPUTE ||
            task->rank_mask != region->tasks[tasks->task_ids[begin]].rank_mask ||
            task->registers > max_registers - registers ||
            task->storage_bytes > max_storage_bytes - storage) {
          break;
        }
        registers += task->registers;
        storage += task->storage_bytes;
        ++end;
      }
      if (end - begin >= 2) {
        uint32_t* ids = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, end - begin, sizeof(*ids), (void**)&ids));
        for (iree_host_size_t i = 0; i < end - begin; ++i) {
          ids[i] = tasks->task_ids[begin + i];
        }
        groups[group_count++] = (loom_execution_fusion_group_t){
            .task_ids = ids,
            .task_count = end - begin,
            .registers = registers,
            .storage_bytes = (uint32_t)iree_min(storage, UINT32_MAX),
        };
      }
      begin = end > begin ? end : begin + 1;
    }
  }
  *out_plan = (loom_execution_fusion_plan_t){
      .groups = groups,
      .group_count = group_count,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_materialization(
    const loom_execution_region_t* region, uint32_t recompute_cost_ns,
    uint32_t materialize_cost_ns, iree_arena_allocator_t* arena,
    loom_execution_materialization_decision_t** out_decisions,
    iree_host_size_t* out_count) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_decisions);
  IREE_ASSERT_ARGUMENT(out_count);
  *out_decisions = NULL;
  *out_count = 0;
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_materialization_decision_t* decisions = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->dependency_count, sizeof(*decisions),
      (void**)&decisions));
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    const loom_execution_dependency_t* dependency = &region->dependencies[i];
    const bool recompute =
        region->tasks[dependency->producer].kind ==
            LOOM_EXECUTION_TASK_COMPUTE &&
        recompute_cost_ns > 0 && recompute_cost_ns < materialize_cost_ns;
    decisions[i] = (loom_execution_materialization_decision_t){
        .producer = dependency->producer,
        .consumer = dependency->consumer,
        .decision = recompute ? LOOM_EXECUTION_MATERIALIZATION_RECOMPUTE
                              : LOOM_EXECUTION_MATERIALIZATION_MATERIALIZE,
    };
  }
  *out_decisions = decisions;
  *out_count = region->dependency_count;
  return iree_ok_status();
}

iree_status_t loom_execution_region_overlap(
    const loom_execution_region_t* region, uint32_t max_concurrency,
    iree_arena_allocator_t* arena, loom_execution_overlap_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_overlap_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  if (max_concurrency == 0) {
    max_concurrency = 1;
  }
  loom_execution_parallelism_t parallelism = {0};
  IREE_RETURN_IF_ERROR(
      loom_execution_region_parallelism(region, arena, &parallelism));
  iree_host_size_t wave_capacity = 0;
  for (iree_host_size_t level = 0; level < parallelism.level_count; ++level) {
    const iree_host_size_t count = parallelism.levels[level].task_count;
    wave_capacity += count == 0 ? 0 : (count + max_concurrency - 1) / max_concurrency;
  }
  loom_execution_overlap_wave_t* waves = NULL;
  if (wave_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, wave_capacity, sizeof(*waves), (void**)&waves));
    memset(waves, 0, wave_capacity * sizeof(*waves));
  }
  iree_host_size_t wave_count = 0;
  for (iree_host_size_t level = 0; level < parallelism.level_count; ++level) {
    const loom_execution_level_t* tasks = &parallelism.levels[level];
    for (iree_host_size_t begin = 0; begin < tasks->task_count;
         begin += max_concurrency) {
      const iree_host_size_t count =
          iree_min((iree_host_size_t)max_concurrency, tasks->task_count - begin);
      uint32_t* ids = NULL;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(arena, count, sizeof(*ids), (void**)&ids));
      memcpy(ids, tasks->task_ids + begin, count * sizeof(*ids));
      waves[wave_count++] =
          (loom_execution_overlap_wave_t){.task_ids = ids, .task_count = count};
    }
  }
  *out_plan = (loom_execution_overlap_plan_t){
      .waves = waves,
      .wave_count = wave_count,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_workgroup_map(
    const loom_execution_region_t* region, uint32_t compute_units,
    iree_arena_allocator_t* arena,
    loom_execution_workgroup_mapping_t* out_map) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_map);
  *out_map = (loom_execution_workgroup_mapping_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  if (compute_units == 0) {
    compute_units = 1;
  }
  uint32_t* workgroups = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*workgroups), (void**)&workgroups));
  memset(workgroups, 0, region->task_count * sizeof(*workgroups));
  uint64_t total_weight = 0;
  for (iree_host_size_t i = 0; i < region->task_count; ++i) {
    const loom_execution_task_t* task = &region->tasks[i];
    if (task->kind == LOOM_EXECUTION_TASK_COMPUTE) {
      const uint64_t weight =
          (uint64_t)task->cost_ns * task->execution_frequency + 1;
      if (!iree_checked_add_u64(total_weight, weight, &total_weight)) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "execution workgroup weight overflow");
      }
    }
  }
  uint64_t assigned = 0;
  for (iree_host_size_t i = 0; i < region->task_count; ++i) {
    const loom_execution_task_t* task = &region->tasks[i];
    if (task->kind != LOOM_EXECUTION_TASK_COMPUTE || total_weight == 0) {
      continue;
    }
    const uint64_t weight =
        (uint64_t)task->cost_ns * task->execution_frequency + 1;
    uint64_t weighted = 0;
    if (!iree_checked_mul_u64(weight, compute_units, &weighted)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "execution workgroup weight overflow");
    }
    uint64_t units = weighted / total_weight;
    units = iree_max(units, UINT64_C(1));
    if (units > UINT32_MAX) {
      units = UINT32_MAX;
    }
    workgroups[i] = (uint32_t)units;
    assigned += units;
  }
  *out_map = (loom_execution_workgroup_mapping_t){
      .workgroups = workgroups,
      .task_count = region->task_count,
      .total_workgroups = assigned,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_communication_boundaries(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_comm_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_comm_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_order_t order = {0};
  IREE_RETURN_IF_ERROR(
      loom_execution_region_topological_order(region, arena, &order));
  loom_execution_comm_boundary_t* boundaries = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*boundaries), (void**)&boundaries));
  iree_host_size_t count = 0;
  uint32_t previous_mask = 0;
  for (iree_host_size_t i = 0; i < order.task_count; ++i) {
    const uint32_t task_id = order.task_ids[i];
    const loom_execution_task_t* task = &region->tasks[task_id];
    if (task->kind == LOOM_EXECUTION_TASK_COLLECTIVE) {
      boundaries[count++] = (loom_execution_comm_boundary_t){
          .task_id = task_id,
          .collective = true,
          .rank_mask = task->rank_mask,
      };
    } else if (task->rank_mask != previous_mask) {
      boundaries[count++] = (loom_execution_comm_boundary_t){
          .task_id = task_id,
          .collective = false,
          .rank_mask = task->rank_mask,
      };
    }
    previous_mask = task->rank_mask;
  }
  *out_plan = (loom_execution_comm_plan_t){
      .boundaries = boundaries,
      .boundary_count = count,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_select_implementations(
    const loom_execution_region_t* region,
    const loom_execution_implementation_t* implementations,
    iree_host_size_t implementation_count, uint32_t max_registers,
    uint64_t max_storage_bytes, iree_arena_allocator_t* arena,
    uint32_t** out_selection) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_selection);
  *out_selection = NULL;
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  if (max_registers == 0) {
    max_registers = UINT32_MAX;
  }
  uint32_t* selection = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*selection), (void**)&selection));
  memset(selection, 0, region->task_count * sizeof(*selection));
  for (uint32_t task = 0; task < region->task_count; ++task) {
    const loom_execution_implementation_t* best = NULL;
    for (iree_host_size_t i = 0; i < implementation_count; ++i) {
      const loom_execution_implementation_t* candidate = &implementations[i];
      if (candidate->task_id != task ||
          candidate->registers > max_registers ||
          candidate->storage_bytes > max_storage_bytes) {
        continue;
      }
      if (best == NULL || candidate->cost_ns < best->cost_ns ||
          (candidate->cost_ns == best->cost_ns &&
           candidate->ordinal < best->ordinal)) {
        best = candidate;
      }
    }
    selection[task] = best ? best->ordinal : 0;
  }
  *out_selection = selection;
  return iree_ok_status();
}

iree_status_t loom_execution_region_synchronization(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_execution_sync_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_execution_sync_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_order_t order = {0};
  IREE_RETURN_IF_ERROR(
      loom_execution_region_topological_order(region, arena, &order));
  loom_execution_sync_t* syncs = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*syncs), (void**)&syncs));
  iree_host_size_t count = 0;
  iree_host_size_t redundant = 0;
  uint32_t previous_task = UINT32_MAX;
  loom_execution_sync_scope_t previous_scope = LOOM_EXECUTION_SYNC_NONE;
  for (iree_host_size_t i = 0; i < order.task_count; ++i) {
    const uint32_t task_id = order.task_ids[i];
    const loom_execution_task_t* task = &region->tasks[task_id];
    if (task->kind != LOOM_EXECUTION_TASK_BARRIER &&
        task->kind != LOOM_EXECUTION_TASK_COLLECTIVE) {
      previous_task = UINT32_MAX;
      previous_scope = LOOM_EXECUTION_SYNC_NONE;
      continue;
    }
    loom_execution_sync_scope_t scope = LOOM_EXECUTION_SYNC_WORKGROUP;
    if (task->rank_mask != 0) {
      scope = LOOM_EXECUTION_SYNC_RANK;
    } else if (task->threads > 1) {
      scope = LOOM_EXECUTION_SYNC_WORKGROUP;
    } else {
      scope = LOOM_EXECUTION_SYNC_SUBGROUP;
    }
    const bool is_redundant =
        previous_task != UINT32_MAX && previous_scope == scope;
    syncs[count++] = (loom_execution_sync_t){
        .task_id = task_id,
        .scope = scope,
        .redundant = is_redundant,
    };
    redundant += is_redundant;
    previous_task = task_id;
    previous_scope = scope;
  }
  *out_plan = (loom_execution_sync_plan_t){
      .syncs = syncs,
      .sync_count = count,
      .redundant_count = redundant,
  };
  return iree_ok_status();
}

iree_status_t loom_execution_region_schedule(
    const loom_execution_region_t* region, uint32_t max_concurrency,
    iree_arena_allocator_t* arena, loom_execution_schedule_t* out_schedule) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_schedule);
  *out_schedule = (loom_execution_schedule_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_execution_overlap_plan_t overlap = {0};
  IREE_RETURN_IF_ERROR(
      loom_execution_region_overlap(region, max_concurrency, arena, &overlap));
  uint64_t reuse_key = UINT64_C(1469598103934665603);
  for (iree_host_size_t i = 0; i < region->task_count; ++i) {
    const loom_execution_task_t* task = &region->tasks[i];
    const uint64_t values[] = {
        task->id,  task->kind,  task->cost_ns, task->execution_frequency,
        task->workgroups, task->threads, task->registers,
        task->storage_bytes, task->communication_bytes, task->rank_mask,
        task->implementation_count};
    for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(values); ++j) {
      reuse_key = loom_execution_plan_mix(reuse_key, values[j]);
    }
  }
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    const loom_execution_dependency_t* dependency = &region->dependencies[i];
    reuse_key = loom_execution_plan_mix(reuse_key, dependency->producer);
    reuse_key = loom_execution_plan_mix(reuse_key, dependency->consumer);
    reuse_key = loom_execution_plan_mix(reuse_key, dependency->kind);
    reuse_key = loom_execution_plan_mix(reuse_key, dependency->bytes);
  }
  uint32_t concurrent_groups = 0;
  uint32_t eliminated = 0;
  for (iree_host_size_t i = 0; i < overlap.wave_count; ++i) {
    if (overlap.waves[i].task_count > 1) {
      ++concurrent_groups;
    }
    eliminated += (uint32_t)(overlap.waves[i].task_count > 0
                                 ? overlap.waves[i].task_count - 1
                                 : 0);
  }
  uint32_t device_resident = 0;
  uint32_t cross_rank = 0;
  bool has_cross_rank_collective = false;
  for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
    if (region->dependencies[i].kind ==
            LOOM_EXECUTION_DEPENDENCY_COLLECTIVE ||
        region->dependencies[i].bytes != 0) {
      ++device_resident;
    }
  }
  for (iree_host_size_t i = 0; i < region->task_count; ++i) {
    const loom_execution_task_t* task = &region->tasks[i];
    if (task->kind == LOOM_EXECUTION_TASK_COLLECTIVE) {
      ++cross_rank;
      has_cross_rank_collective |= task->rank_mask != 0;
    }
  }
  *out_schedule = (loom_execution_schedule_t){
      .batches = overlap,
      .reuse_key = reuse_key,
      .eliminated_dispatches = eliminated,
      .concurrent_groups = concurrent_groups,
      .persistent_eligible = concurrent_groups != 0 &&
                             !has_cross_rank_collective,
      .device_resident_intermediates = device_resident,
      .cross_rank_points = cross_rank,
      .host_submissions = (uint32_t)overlap.wave_count,
  };
  return iree_ok_status();
}
