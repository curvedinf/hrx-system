// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/resource_plan.h"

#include <string.h>

#include "iree/base/internal/math.h"

// ---------------------------------------------------------------------------
// Register allocation and occupancy
// ---------------------------------------------------------------------------

iree_status_t loom_resource_plan_live_range_splits(
    const loom_resource_live_interval_t* intervals, iree_host_size_t count,
    uint32_t max_pressure, uint32_t max_split_cost,
    iree_arena_allocator_t* arena, loom_resource_split_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_resource_split_plan_t){0};
  if (count != 0 && intervals == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing live intervals");
  }
  loom_resource_split_t* splits = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*splits), (void**)&splits));
  }
  iree_host_size_t split_count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_resource_live_interval_t* interval = &intervals[i];
    if (interval->end <= interval->begin + 1 ||
        interval->spill_cost > max_split_cost ||
        interval->registers <= max_pressure) {
      continue;
    }
    splits[split_count++] = (loom_resource_split_t){
        .value_id = interval->value_id,
        .split_at = interval->begin + (interval->end - interval->begin) / 2,
    };
  }
  *out_plan = (loom_resource_split_plan_t){
      .splits = splits,
      .split_count = split_count,
      .peak_registers = max_pressure,
  };
  return iree_ok_status();
}

bool loom_resource_plan_register_budget(uint32_t vgpr, uint32_t sgpr,
                                        uint32_t agpr, uint32_t occupancy_floor,
                                        uint32_t out_vgpr[1],
                                        uint32_t out_sgpr[1],
                                        uint32_t out_agpr[1]) {
  if (!out_vgpr || !out_sgpr || !out_agpr || occupancy_floor == 0 ||
      occupancy_floor > 100) {
    return false;
  }
  const uint64_t scale = occupancy_floor;
  out_vgpr[0] = (uint32_t)iree_min(
      UINT64_C(256), ((uint64_t)vgpr * scale + 99) / 100);
  out_sgpr[0] = (uint32_t)iree_min(
      UINT64_C(102), ((uint64_t)sgpr * scale + 99) / 100);
  out_agpr[0] = (uint32_t)iree_min(
      UINT64_C(256), ((uint64_t)agpr * scale + 99) / 100);
  return true;
}

iree_status_t loom_resource_plan_pressure_schedule(
    const loom_resource_pressure_task_t* tasks, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_order);
  *out_order = NULL;
  if (count != 0 && tasks == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing pressure tasks");
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*order), (void**)&order));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    order[i] = tasks[i].id;
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    const uint32_t key = order[i];
    const loom_resource_pressure_task_t* current = &tasks[key];
    iree_host_size_t j = i;
    while (j > 0) {
      const loom_resource_pressure_task_t* previous = &tasks[order[j - 1]];
      if (previous->pressure < current->pressure ||
          (previous->pressure == current->pressure &&
           (previous->latency_ns <= current->latency_ns ||
            (previous->latency_ns == current->latency_ns &&
             order[j - 1] <= key)))) {
        break;
      }
      order[j] = order[j - 1];
      --j;
    }
    order[j] = key;
  }
  *out_order = order;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_rematerialization(
    const loom_resource_value_cost_t* values, iree_host_size_t count,
    iree_arena_allocator_t* arena,
    loom_resource_rematerialization_t** out_choices) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_choices);
  *out_choices = NULL;
  if (count != 0 && values == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing value costs");
  }
  loom_resource_rematerialization_t* choices = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*choices), (void**)&choices));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    choices[i] =
        values[i].rematerialize_cost_ns < values[i].spill_cost_ns
            ? LOOM_RESOURCE_REMATERIALIZATION_REMATERIALIZE
            : LOOM_RESOURCE_REMATERIALIZATION_SPILL;
  }
  *out_choices = choices;
  return iree_ok_status();
}

bool loom_resource_plan_transformation(
    const loom_resource_candidate_t* candidates, iree_host_size_t count,
    uint32_t max_spills, uint32_t* out_candidate) {
  if (!out_candidate || count == 0 || !candidates) {
    return false;
  }
  const loom_resource_candidate_t* best = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_resource_candidate_t* candidate = &candidates[i];
    if (candidate->spill_count > max_spills) {
      continue;
    }
    if (best == NULL || candidate->spill_count < best->spill_count ||
        (candidate->spill_count == best->spill_count &&
         (candidate->latency_ns < best->latency_ns ||
          (candidate->latency_ns == best->latency_ns &&
           candidate->id < best->id)))) {
      best = candidate;
    }
  }
  if (best == NULL) {
    return false;
  }
  *out_candidate = best->id;
  return true;
}

uint32_t loom_resource_plan_occupancy_target(double measured_throughput,
                                             double reference_throughput,
                                             uint32_t floor_percent) {
  if (!(reference_throughput > 0.0) || !(measured_throughput >= 0.0)) {
    return floor_percent;
  }
  const double ratio = measured_throughput * 100.0 / reference_throughput;
  if (!(ratio >= 0.0)) {
    return floor_percent;
  }
  const uint32_t clamped =
      ratio > 100.0 ? 100u : (uint32_t)ratio;
  return iree_max(clamped, floor_percent);
}

// ---------------------------------------------------------------------------
// Instruction scheduling and latency hiding
// ---------------------------------------------------------------------------

iree_status_t loom_resource_plan_pipeline_stages(
    const loom_resource_schedule_node_t* nodes, iree_host_size_t count,
    uint32_t stage_count, iree_arena_allocator_t* arena, uint32_t** out_stages) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_stages);
  *out_stages = NULL;
  if (count != 0 && nodes == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing schedule nodes");
  }
  if (stage_count == 0) {
    stage_count = 1;
  }
  uint32_t* stages = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*stages), (void**)&stages));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    stages[i] = nodes[i].depth % stage_count;
  }
  *out_stages = stages;
  return iree_ok_status();
}

uint32_t loom_resource_plan_prefetch_distance(uint32_t trip_count,
                                              uint32_t latency_ns,
                                              uint32_t issue_rate_ns) {
  if (trip_count == 0 || issue_rate_ns == 0) {
    return 1;
  }
  const uint64_t distance =
      (uint64_t)latency_ns / issue_rate_ns + (latency_ns % issue_rate_ns ? 1 : 0);
  return (uint32_t)iree_min(UINT64_C(16), iree_max(UINT64_C(1), distance));
}

iree_status_t loom_resource_plan_accumulator_chains(
    uint32_t value_count, uint32_t chain_count, iree_arena_allocator_t* arena,
    uint32_t** out_chain_counts) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_chain_counts);
  *out_chain_counts = NULL;
  if (chain_count == 0) {
    chain_count = 1;
  }
  uint32_t* counts = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, chain_count, sizeof(*counts),
                                (void**)&counts));
  const uint32_t base = value_count / chain_count;
  const uint32_t remainder = value_count % chain_count;
  for (uint32_t i = 0; i < chain_count; ++i) {
    counts[i] = base + (i < remainder ? 1 : 0);
  }
  *out_chain_counts = counts;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_latency_order(
    const loom_resource_schedule_node_t* nodes, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_order);
  *out_order = NULL;
  if (count != 0 && nodes == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing schedule nodes");
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*order), (void**)&order));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    order[i] = nodes[i].id;
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    const uint32_t key = order[i];
    const loom_resource_schedule_node_t* current = &nodes[key];
    iree_host_size_t j = i;
    while (j > 0) {
      const loom_resource_schedule_node_t* previous = &nodes[order[j - 1]];
      if (previous->latency_ns > current->latency_ns ||
          (previous->latency_ns == current->latency_ns &&
           order[j - 1] <= key)) {
        break;
      }
      order[j] = order[j - 1];
      --j;
    }
    order[j] = key;
  }
  *out_order = order;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_wait_minimization(
    const uint32_t* waits, iree_host_size_t count, iree_arena_allocator_t* arena,
    uint32_t** out_kept) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_kept);
  *out_kept = NULL;
  if (count != 0 && waits == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing wait ordinals");
  }
  uint32_t* kept = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*kept), (void**)&kept));
  }
  iree_host_size_t kept_count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (kept_count != 0 && kept[kept_count - 1] == waits[i]) {
      continue;
    }
    kept[kept_count++] = waits[i];
  }
  *out_kept = kept;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_load_distance(
    const uint32_t* use_ordinals, iree_host_size_t count,
    uint32_t minimum_distance, iree_arena_allocator_t* arena,
    uint32_t** out_load_ordinals) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_load_ordinals);
  *out_load_ordinals = NULL;
  if (count != 0 && use_ordinals == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing use ordinals");
  }
  uint32_t* loads = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*loads), (void**)&loads));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    loads[i] =
        use_ordinals[i] > minimum_distance ? use_ordinals[i] - minimum_distance : 0;
  }
  *out_load_ordinals = loads;
  return iree_ok_status();
}

uint32_t loom_resource_plan_loop_peel(uint32_t trip_count,
                                      uint32_t minimum_peel) {
  return iree_min(trip_count, minimum_peel);
}

uint32_t loom_resource_plan_pipeline_depth(uint32_t trip_count,
                                           uint32_t vector_pressure) {
  if (trip_count < 4) {
    return 0;
  }
  if (vector_pressure > 128) {
    return 1;
  }
  if (vector_pressure > 64) {
    return 2;
  }
  return 3;
}

uint32_t loom_resource_plan_buffering(uint32_t stage_count) {
  return stage_count + 1;
}

// ---------------------------------------------------------------------------
// Memory hierarchy
// ---------------------------------------------------------------------------

iree_status_t loom_resource_plan_layout_propagation(
    const loom_resource_layout_t* layouts, iree_host_size_t count,
    iree_arena_allocator_t* arena, loom_resource_layout_t** out_layouts) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_layouts);
  *out_layouts = NULL;
  if (count != 0 && layouts == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing layouts");
  }
  loom_resource_layout_t* propagated = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*propagated), (void**)&propagated));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    propagated[i] = layouts[i];
    if (i != 0 && layouts[i].bytes != layouts[0].bytes) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "layout byte count mismatch");
    }
  }
  *out_layouts = propagated;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_register_reuse(
    const uint32_t* live_registers, iree_host_size_t count,
    uint32_t register_budget, iree_arena_allocator_t* arena, uint8_t** out_keep) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_keep);
  *out_keep = NULL;
  if (count != 0 && live_registers == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing register counts");
  }
  uint8_t* keep = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*keep), (void**)&keep));
    memset(keep, 0, count * sizeof(*keep));
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*order), (void**)&order));
    for (iree_host_size_t i = 0; i < count; ++i) {
      order[i] = (uint32_t)i;
    }
    for (iree_host_size_t i = 1; i < count; ++i) {
      const uint32_t key = order[i];
      iree_host_size_t j = i;
      while (j > 0 && live_registers[order[j - 1]] > live_registers[key]) {
        order[j] = order[j - 1];
        --j;
      }
      order[j] = key;
    }
  }
  uint32_t used = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint32_t index = order[i];
    if (live_registers[index] <= register_budget - used) {
      keep[index] = 1;
      used += live_registers[index];
    }
  }
  *out_keep = keep;
  return iree_ok_status();
}

bool loom_resource_plan_lds_staging(uint32_t bytes, uint32_t reuse_count,
                                   uint32_t lds_capacity) {
  return bytes != 0 && reuse_count >= 2 && bytes <= lds_capacity;
}

uint32_t loom_resource_plan_padding(uint32_t bytes, uint32_t bank_count,
                                    uint32_t bank_bytes) {
  const uint64_t period = (uint64_t)bank_count * bank_bytes;
  if (period == 0 || bytes % period == 0) {
    return 0;
  }
  return (uint32_t)(period - (bytes % period));
}

loom_resource_cache_policy_t loom_resource_plan_cache_policy(
    uint32_t reuse_distance, uint32_t access_bytes) {
  (void)access_bytes;
  if (reuse_distance <= 1) {
    return LOOM_RESOURCE_CACHE_NON_TEMPORAL;
  }
  if (reuse_distance <= 4) {
    return LOOM_RESOURCE_CACHE_STREAMING;
  }
  return LOOM_RESOURCE_CACHE_DEFAULT;
}

iree_status_t loom_resource_plan_transient_reuse(
    const loom_resource_transient_t* transients, iree_host_size_t count,
    iree_arena_allocator_t* arena,
    loom_resource_transient_offset_t** out_offsets, uint64_t* out_extent) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_offsets);
  IREE_ASSERT_ARGUMENT(out_extent);
  *out_offsets = NULL;
  *out_extent = 0;
  if (count != 0 && transients == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing transients");
  }
  loom_resource_transient_offset_t* offsets = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*offsets), (void**)&offsets));
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*order), (void**)&order));
    for (iree_host_size_t i = 0; i < count; ++i) {
      order[i] = (uint32_t)i;
    }
    for (iree_host_size_t i = 1; i < count; ++i) {
      const uint32_t key = order[i];
      iree_host_size_t j = i;
      while (j > 0 &&
             (transients[order[j - 1]].first_level >
                  transients[key].first_level ||
              (transients[order[j - 1]].first_level ==
                   transients[key].first_level &&
               order[j - 1] > key))) {
        order[j] = order[j - 1];
        --j;
      }
      order[j] = key;
    }
  }
  uint64_t extent = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint32_t index = order[i];
    const loom_resource_transient_t* current = &transients[index];
    uint64_t offset = 0;
    bool restarted = true;
    while (restarted) {
      restarted = false;
      for (iree_host_size_t j = 0; j < i; ++j) {
        const uint32_t other = order[j];
        if (transients[other].first_level <= current->last_level &&
            transients[other].last_level >= current->first_level) {
          const uint64_t other_end =
              offsets[other].offset + transients[other].bytes;
          if (offset < other_end) {
            const uint64_t alignment = current->alignment ? current->alignment : 1;
            offset = (other_end + alignment - 1) / alignment * alignment;
            restarted = true;
          }
        }
      }
    }
    offsets[index].id = current->id;
    offsets[index].offset = offset;
    extent = iree_max(extent, offset + current->bytes);
  }
  *out_offsets = offsets;
  *out_extent = extent;
  return iree_ok_status();
}

loom_resource_traffic_t loom_resource_plan_traffic(uint64_t logical_bytes,
                                                   uint64_t measured_bytes) {
  const uint64_t compulsory = iree_min(logical_bytes, measured_bytes);
  return (loom_resource_traffic_t){
      .compulsory_bytes = compulsory,
      .avoidable_bytes = measured_bytes - compulsory,
  };
}

// ---------------------------------------------------------------------------
// Matrix and contraction planning
// ---------------------------------------------------------------------------

loom_resource_matrix_layout_t loom_resource_plan_matrix_layout(
    uint32_t m, uint32_t n, uint32_t k, uint32_t reuse_count) {
  if (reuse_count >= 4 && m >= n) {
    return LOOM_RESOURCE_MATRIX_LAYOUT_BLOCKED;
  }
  if (k > m) {
    return LOOM_RESOURCE_MATRIX_LAYOUT_COL_MAJOR;
  }
  return LOOM_RESOURCE_MATRIX_LAYOUT_ROW_MAJOR;
}

iree_status_t loom_resource_plan_operand_staging(
    const uint32_t* operand_bytes, iree_host_size_t count,
    uint64_t lds_capacity, iree_arena_allocator_t* arena, uint8_t** out_staged) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_staged);
  *out_staged = NULL;
  if (count != 0 && operand_bytes == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing operand bytes");
  }
  uint8_t* staged = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*staged), (void**)&staged));
    memset(staged, 0, count * sizeof(*staged));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    staged[i] = operand_bytes[i] <= lds_capacity;
  }
  *out_staged = staged;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_matrix_pipeline(
    uint32_t k, uint32_t stage_count, iree_arena_allocator_t* arena,
    uint32_t** out_stage_k) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_stage_k);
  *out_stage_k = NULL;
  if (stage_count == 0) {
    stage_count = 1;
  }
  uint32_t* stages = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, stage_count, sizeof(*stages),
                                (void**)&stages));
  const uint32_t base = k / stage_count;
  const uint32_t remainder = k % stage_count;
  for (uint32_t i = 0; i < stage_count; ++i) {
    stages[i] = base + (i < remainder ? 1 : 0);
  }
  *out_stage_k = stages;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_matrix_tile_order(
    const uint32_t* tile_intensities, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_order) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_order);
  *out_order = NULL;
  if (count != 0 && tile_intensities == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing tile intensities");
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*order), (void**)&order));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    order[i] = (uint32_t)i;
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    const uint32_t key = order[i];
    iree_host_size_t j = i;
    while (j > 0 && tile_intensities[order[j - 1]] < tile_intensities[key]) {
      order[j] = order[j - 1];
      --j;
    }
    order[j] = key;
  }
  *out_order = order;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_matrix_epilogue(
    const uint32_t* epilogue_registers, iree_host_size_t count,
    uint32_t register_budget, iree_arena_allocator_t* arena, uint8_t** out_fused) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_fused);
  *out_fused = NULL;
  if (count != 0 && epilogue_registers == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing epilogue registers");
  }
  uint8_t* fused = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*fused), (void**)&fused));
    memset(fused, 0, count * sizeof(*fused));
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    fused[i] = epilogue_registers[i] <=
                       register_budget - epilogue_registers[i - 1]
                   ? 1
                   : 0;
  }
  *out_fused = fused;
  return iree_ok_status();
}

iree_status_t loom_resource_plan_matrix_outputs(
    uint32_t output_count, uint32_t reduction_count, iree_arena_allocator_t* arena,
    uint32_t** out_reductions) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_reductions);
  *out_reductions = NULL;
  if (output_count == 0) {
    return iree_ok_status();
  }
  uint32_t* reductions = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, output_count, sizeof(*reductions), (void**)&reductions));
  for (uint32_t i = 0; i < output_count; ++i) {
    reductions[i] = reduction_count;
  }
  *out_reductions = reductions;
  return iree_ok_status();
}

void loom_resource_plan_matrix_tail(uint32_t m, uint32_t n, uint32_t tile_m,
                                   uint32_t tile_n, uint32_t out_tail[2]) {
  out_tail[0] = m % tile_m ? m % tile_m : tile_m;
  out_tail[1] = n % tile_n ? n % tile_n : tile_n;
}

const char* loom_resource_plan_matrix_small_batch(uint32_t m, uint32_t n,
                                                  uint32_t k) {
  (void)n;
  (void)k;
  if (m <= 2) {
    return "gemv";
  }
  if (m <= 16) {
    return "small_tile";
  }
  return "blocked";
}

iree_status_t loom_resource_plan_matrix_selection(
    const loom_resource_candidate_t* candidates, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_table) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_table);
  *out_table = NULL;
  if (count != 0 && candidates == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing candidates");
  }
  uint32_t* table = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*table), (void**)&table));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    table[i] = candidates[i].id;
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    const uint32_t key = table[i];
    const loom_resource_candidate_t* current = &candidates[key];
    iree_host_size_t j = i;
    while (j > 0) {
      const loom_resource_candidate_t* previous = &candidates[table[j - 1]];
      if (previous->spill_count < current->spill_count ||
          (previous->spill_count == current->spill_count &&
           (previous->latency_ns <= current->latency_ns ||
            (previous->latency_ns == current->latency_ns &&
             table[j - 1] <= key)))) {
        break;
      }
      table[j] = table[j - 1];
      --j;
    }
    table[j] = key;
  }
  *out_table = table;
  return iree_ok_status();
}

// ---------------------------------------------------------------------------
// Quantized GEMV planning
// ---------------------------------------------------------------------------

loom_resource_gemv_plan_t loom_resource_plan_gemv(uint32_t rows, uint32_t k,
                                                  uint32_t threads,
                                                  uint32_t vector_width) {
  const uint32_t rows_per_workgroup = rows <= threads ? rows : threads;
  const uint32_t k_specialization = k > 4096 ? 2 : (k < 512 ? 1 : 0);
  return (loom_resource_gemv_plan_t){
      .rows_per_workgroup = rows_per_workgroup,
      .k_specialization = k_specialization,
      .vector_width = iree_min(vector_width, 16u),
      .fuse_decode = true,
      .fuse_scale = true,
      .narrow_output = rows <= 4,
  };
}

// ---------------------------------------------------------------------------
// Sparse/MoE planning
// ---------------------------------------------------------------------------

iree_status_t loom_resource_plan_sparse(
    const loom_resource_sparse_task_t* tasks, iree_host_size_t count,
    uint32_t group_bytes, iree_arena_allocator_t* arena,
    loom_resource_sparse_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_resource_sparse_plan_t){0};
  if (count != 0 && tasks == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing sparse tasks");
  }
  uint32_t* ids = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*ids), (void**)&ids));
  }
  iree_host_size_t live_count = 0;
  uint32_t compacted = 0;
  uint32_t eliminated = 0;
  uint32_t groups = 0;
  uint64_t group_rows = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_resource_sparse_task_t* task = &tasks[i];
    if (task->live_rows == 0) {
      eliminated += task->padded_rows;
      continue;
    }
    ids[live_count++] = task->id;
    compacted += task->live_rows;
    eliminated += task->padded_rows - task->live_rows;
    group_rows += task->live_rows;
    if (group_bytes != 0 && group_rows >= group_bytes) {
      ++groups;
      group_rows = 0;
    }
  }
  if (group_rows != 0) {
    ++groups;
  }
  *out_plan = (loom_resource_sparse_plan_t){
      .task_ids = ids,
      .task_count = live_count,
      .compacted_rows = compacted,
      .eliminated_rows = eliminated,
      .expert_groups = groups,
  };
  return iree_ok_status();
}

iree_status_t loom_resource_plan_expert_distribution(
    const uint32_t* expert_rows, iree_host_size_t count, uint32_t rank_count,
    iree_arena_allocator_t* arena, uint32_t** out_rows_per_rank) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_rows_per_rank);
  *out_rows_per_rank = NULL;
  if (count != 0 && expert_rows == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing expert rows");
  }
  if (rank_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing rank count");
  }
  uint32_t* rows = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, rank_count, sizeof(*rows), (void**)&rows));
  memset(rows, 0, rank_count * sizeof(*rows));
  uint64_t total = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    total += expert_rows[i];
  }
  if (total == 0) {
    *out_rows_per_rank = rows;
    return iree_ok_status();
  }
  uint64_t assigned = 0;
  for (uint32_t rank = 0; rank < rank_count; ++rank) {
    const uint64_t share = total / rank_count;
    rows[rank] = (uint32_t)iree_min(UINT32_MAX, share);
    assigned += rows[rank];
  }
  const uint64_t remainder = total - assigned;
  for (uint64_t i = 0; i < remainder; ++i) {
    if (rows[i % rank_count] != UINT32_MAX) {
      ++rows[i % rank_count];
    }
  }
  *out_rows_per_rank = rows;
  return iree_ok_status();
}

uint32_t loom_resource_plan_padding_group(uint32_t rows, uint32_t alignment) {
  if (alignment == 0) {
    return rows;
  }
  return (rows + alignment - 1) / alignment * alignment;
}

// ---------------------------------------------------------------------------
// Recurrent and attention planning
// ---------------------------------------------------------------------------

iree_status_t loom_resource_plan_chunks(uint32_t tokens, uint32_t chunk_size,
                                       iree_arena_allocator_t* arena,
                                       loom_resource_chunk_t** out_chunks,
                                       iree_host_size_t* out_count) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_chunks);
  IREE_ASSERT_ARGUMENT(out_count);
  *out_chunks = NULL;
  *out_count = 0;
  if (chunk_size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chunk size must be positive");
  }
  const iree_host_size_t count =
      (iree_host_size_t)(((uint64_t)tokens + chunk_size - 1) / chunk_size);
  if (count == 0) {
    return iree_ok_status();
  }
  loom_resource_chunk_t* chunks = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*chunks), (void**)&chunks));
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint32_t first = (uint32_t)(i * chunk_size);
    chunks[i] = (loom_resource_chunk_t){
        .first = first,
        .count = iree_min(chunk_size, tokens - first),
    };
  }
  *out_chunks = chunks;
  *out_count = count;
  return iree_ok_status();
}

const char* loom_resource_plan_state_residency(uint32_t state_bytes,
                                               uint32_t threads) {
  if (state_bytes <= (uint64_t)threads * 4u) {
    return "register";
  }
  if (state_bytes <= 65536u) {
    return "workgroup";
  }
  return "global";
}

bool loom_resource_plan_scan_recognition(const char* combine_kind,
                                         uint32_t value_count) {
  if (!combine_kind || value_count < 2) {
    return false;
  }
  return strcmp(combine_kind, "add") == 0 || strcmp(combine_kind, "mul") == 0 ||
         strcmp(combine_kind, "min") == 0 || strcmp(combine_kind, "max") == 0;
}

loom_resource_attention_plan_t loom_resource_plan_attention(
    uint32_t query_len, uint32_t key_len, uint32_t head_dim,
    uint32_t threads) {
  (void)threads;
  const uint32_t query_tile = query_len < 16 ? 16 : (query_len > 64 ? 64 : query_len);
  const uint32_t key_tile = key_len < 16 ? 16 : (key_len > 128 ? 128 : key_len);
  return (loom_resource_attention_plan_t){
      .query_tile = query_tile,
      .key_tile = key_tile,
      .split_count = key_len > 1024 ? (key_len + 1023) / 1024 : 1,
      .fuse_score = true,
      .online_softmax = true,
      .kv_transposed = head_dim <= 128,
  };
}
