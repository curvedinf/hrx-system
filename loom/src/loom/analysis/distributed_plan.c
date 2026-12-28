// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/distributed_plan.h"

#include <math.h>
#include <string.h>

#include "iree/base/internal/math.h"

static uint64_t loom_distributed_inner_stride(
    const loom_distributed_tensor_t* tensor, uint8_t split_axis) {
  uint64_t stride = 1;
  for (uint8_t axis = (uint8_t)(split_axis + 1); axis < tensor->rank; ++axis) {
    if (!iree_checked_mul_u64(stride, tensor->dims[axis], &stride)) {
      return 0;
    }
  }
  return stride;
}

iree_status_t loom_distributed_plan_shard(
    const loom_distributed_tensor_t* tensor, uint32_t rank_count,
    uint8_t split_axis, iree_arena_allocator_t* arena,
    loom_distributed_shard_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(tensor);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_distributed_shard_plan_t){0};
  if (tensor->rank == 0 || tensor->rank > LOOM_DISTRIBUTED_MAX_TENSOR_RANK ||
      split_axis >= tensor->rank || tensor->element_bytes == 0 ||
      rank_count == 0 || rank_count > LOOM_DISTRIBUTED_MAX_RANKS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid distributed shard geometry");
  }
  const uint64_t total = tensor->dims[split_axis];
  if (total == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cannot shard an empty tensor axis");
  }
  const uint64_t stride = loom_distributed_inner_stride(tensor, split_axis);
  if (stride == 0) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "distributed shard stride overflow");
  }
  loom_distributed_shard_t* shards = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, rank_count, sizeof(*shards), (void**)&shards));
  const uint64_t base = total / rank_count;
  const uint64_t remainder = total % rank_count;
  uint64_t element_offset = 0;
  for (uint32_t rank = 0; rank < rank_count; ++rank) {
    const uint64_t extent = base + (rank < remainder ? 1 : 0);
    uint64_t byte_offset = 0;
    uint64_t byte_extent = 0;
    if (!iree_checked_mul_u64(element_offset, stride, &byte_offset) ||
        !iree_checked_mul_u64(byte_offset, tensor->element_bytes,
                              &byte_offset) ||
        !iree_checked_mul_u64(extent, stride, &byte_extent) ||
        !iree_checked_mul_u64(byte_extent, tensor->element_bytes,
                              &byte_extent)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "distributed shard byte range overflow");
    }
    shards[rank] = (loom_distributed_shard_t){
        .rank = rank,
        .byte_offset = byte_offset,
        .byte_extent = byte_extent,
        .element_offset = element_offset,
        .element_extent = extent,
    };
    element_offset += extent;
  }
  *out_plan = (loom_distributed_shard_plan_t){
      .split_axis = split_axis,
      .shard_count = rank_count,
      .shards = shards,
      .balanced = remainder == 0,
  };
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_tensor_parallel(
    const loom_distributed_tensor_t* tensor, uint32_t rank_count,
    iree_arena_allocator_t* arena, loom_distributed_shard_plan_t* out_plan,
    loom_distributed_collective_kind_t* out_collective) {
  IREE_ASSERT_ARGUMENT(tensor);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  IREE_ASSERT_ARGUMENT(out_collective);
  *out_collective = LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE;
  if (!tensor || rank_count == 0 || rank_count > LOOM_DISTRIBUTED_MAX_RANKS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid tensor-parallel geometry");
  }
  uint8_t best_axis = 0;
  uint64_t best_extent = 0;
  bool found = false;
  for (uint8_t axis = 0; axis < tensor->rank; ++axis) {
    const uint64_t extent = tensor->dims[axis];
    if (extent == 0 || extent % rank_count != 0) {
      continue;
    }
    const uint64_t shard = extent / rank_count;
    if (!found || shard > best_extent ||
        (shard == best_extent && axis < best_axis)) {
      best_axis = axis;
      best_extent = shard;
      found = true;
    }
  }
  if (!found) {
    // No exactly divisible axis. Use the largest axis so the remainder stays
    // as small as possible relative to the shard size.
    for (uint8_t axis = 0; axis < tensor->rank; ++axis) {
      if (tensor->dims[axis] > best_extent ||
          (tensor->dims[axis] == best_extent && axis < best_axis)) {
        best_axis = axis;
        best_extent = tensor->dims[axis];
      }
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_distributed_plan_shard(tensor, rank_count, best_axis, arena, out_plan));
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_recognize_collectives(
    const loom_execution_region_t* region, iree_arena_allocator_t* arena,
    loom_distributed_collective_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(region);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_distributed_collective_plan_t){0};
  if (!loom_execution_region_validate(region)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid execution region");
  }
  loom_distributed_collective_t* collectives = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, region->task_count, sizeof(*collectives), (void**)&collectives));
  iree_host_size_t count = 0;
  for (uint32_t task = 0; task < region->task_count; ++task) {
    const loom_execution_task_t* task_ptr = &region->tasks[task];
    if (task_ptr->kind != LOOM_EXECUTION_TASK_COLLECTIVE) {
      continue;
    }
    uint32_t producers = 0;
    uint32_t consumers = 0;
    uint32_t producer = task;
    uint32_t consumer = task;
    for (iree_host_size_t i = 0; i < region->dependency_count; ++i) {
      const loom_execution_dependency_t* dependency =
          &region->dependencies[i];
      if (dependency->consumer == task) {
        ++producers;
        producer = dependency->producer;
      }
      if (dependency->producer == task) {
        ++consumers;
        consumer = dependency->consumer;
      }
    }
    loom_distributed_collective_kind_t kind =
        LOOM_DISTRIBUTED_COLLECTIVE_POINT_TO_POINT;
    if (producers > 1 && consumers <= 1) {
      kind = LOOM_DISTRIBUTED_COLLECTIVE_REDUCE_SCATTER;
    } else if (consumers > 1 && producers <= 1) {
      kind = LOOM_DISTRIBUTED_COLLECTIVE_ALLGATHER;
    } else if (producers > 1 && consumers > 1) {
      kind = LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE;
    }
    collectives[count++] = (loom_distributed_collective_t){
        .producer = producer,
        .consumer = consumer,
        .kind = kind,
        .rank_mask = task_ptr->rank_mask,
        .bytes = task_ptr->communication_bytes,
    };
  }
  *out_plan = (loom_distributed_collective_plan_t){
      .collectives = collectives,
      .collective_count = count,
  };
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_fuse_collectives(
    const loom_distributed_collective_t* collectives,
    iree_host_size_t count, iree_arena_allocator_t* arena,
    loom_distributed_collective_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_distributed_collective_plan_t){0};
  if (count != 0 && collectives == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing collective array");
  }
  loom_distributed_collective_t* fused = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*fused), (void**)&fused));
  }
  iree_host_size_t fused_count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (fused_count != 0) {
      loom_distributed_collective_t* previous = &fused[fused_count - 1];
      if (previous->kind == collectives[i].kind &&
          previous->rank_mask == collectives[i].rank_mask) {
        if (!iree_checked_add_u64(previous->bytes, collectives[i].bytes,
                                  &previous->bytes)) {
          return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "collective byte count overflow");
        }
        continue;
      }
    }
    fused[fused_count++] = collectives[i];
  }
  *out_plan = (loom_distributed_collective_plan_t){
      .collectives = fused,
      .collective_count = fused_count,
  };
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_schedule(
    const loom_distributed_collective_t* collectives,
    iree_host_size_t count, iree_arena_allocator_t* arena,
    loom_distributed_schedule_t* out_schedule) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_schedule);
  *out_schedule = (loom_distributed_schedule_t){0};
  if (count != 0 && collectives == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing collective array");
  }
  uint32_t* order = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*order), (void**)&order));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    order[i] = (uint32_t)i;
  }
  for (iree_host_size_t i = 1; i < count; ++i) {
    const uint32_t key = order[i];
    const loom_distributed_collective_t* current = &collectives[key];
    iree_host_size_t j = i;
    while (j > 0) {
      const loom_distributed_collective_t* previous =
          &collectives[order[j - 1]];
      if (previous->producer < current->producer ||
          (previous->producer == current->producer &&
           (previous->consumer < current->consumer ||
            (previous->consumer == current->consumer &&
             previous->kind <= current->kind)))) {
        break;
      }
      order[j] = order[j - 1];
      --j;
    }
    order[j] = key;
  }
  loom_distributed_phase_t* phases = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*phases), (void**)&phases));
    memset(phases, 0, count * sizeof(*phases));
  }
  iree_host_size_t phase_count = 0;
  for (iree_host_size_t begin = 0; begin < count;) {
    const uint32_t producer = collectives[order[begin]].producer;
    iree_host_size_t end = begin + 1;
    while (end < count && collectives[order[end]].producer == producer) {
      ++end;
    }
    uint32_t* indices = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, end - begin, sizeof(*indices), (void**)&indices));
    memcpy(indices, order + begin, (end - begin) * sizeof(*indices));
    phases[phase_count++] = (loom_distributed_phase_t){
        .collective_indices = indices,
        .collective_count = end - begin,
    };
    begin = end;
  }
  *out_schedule = (loom_distributed_schedule_t){
      .phases = phases,
      .phase_count = phase_count,
      .fused_count = 0,
  };
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_overlap(
    iree_host_size_t compute_count, iree_host_size_t collective_count,
    const uint8_t* independent, iree_arena_allocator_t* arena,
    loom_distributed_overlap_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_distributed_overlap_plan_t){0};
  const iree_host_size_t pair_capacity =
      iree_min(compute_count, collective_count);
  if (pair_capacity != 0 && independent == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing independence matrix");
  }
  uint8_t* used_compute = NULL;
  uint8_t* used_collective = NULL;
  loom_distributed_overlap_t* pairs = NULL;
  if (compute_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, compute_count, sizeof(*used_compute), (void**)&used_compute));
    memset(used_compute, 0, compute_count * sizeof(*used_compute));
  }
  if (collective_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, collective_count, sizeof(*used_collective),
        (void**)&used_collective));
    memset(used_collective, 0, collective_count * sizeof(*used_collective));
  }
  if (pair_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, pair_capacity, sizeof(*pairs), (void**)&pairs));
  }
  iree_host_size_t pair_count = 0;
  for (iree_host_size_t compute = 0; compute < compute_count; ++compute) {
    for (iree_host_size_t collective = 0; collective < collective_count;
         ++collective) {
      if (used_compute[compute] || used_collective[collective]) {
        continue;
      }
      if (!independent[compute * collective_count + collective]) {
        continue;
      }
      pairs[pair_count++] = (loom_distributed_overlap_t){
          .compute_index = (int32_t)compute,
          .collective_index = (int32_t)collective,
      };
      used_compute[compute] = 1;
      used_collective[collective] = 1;
      break;
    }
  }
  *out_plan = (loom_distributed_overlap_plan_t){
      .pairs = pairs,
      .pair_count = pair_count,
  };
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_eliminate_sync(
    const loom_distributed_sync_t* syncs, iree_host_size_t count,
    iree_arena_allocator_t* arena, uint32_t** out_retained,
    iree_host_size_t* out_count) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_retained);
  IREE_ASSERT_ARGUMENT(out_count);
  *out_retained = NULL;
  *out_count = 0;
  if (count != 0 && syncs == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing synchronization array");
  }
  uint32_t* retained = NULL;
  if (count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, count, sizeof(*retained), (void**)&retained));
  }
  iree_host_size_t retained_count = 0;
  uint32_t previous_mask = 0;
  bool have_previous = false;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (have_previous && syncs[i].rank_mask == previous_mask) {
      continue;
    }
    retained[retained_count++] = syncs[i].ordinal;
    previous_mask = syncs[i].rank_mask;
    have_previous = true;
  }
  *out_retained = retained;
  *out_count = retained_count;
  return iree_ok_status();
}

uint32_t loom_distributed_plan_reduction_placement(const uint64_t* local_bytes,
                                                   uint32_t rank_count) {
  if (!local_bytes || rank_count == 0) {
    return UINT32_MAX;
  }
  uint32_t best = UINT32_MAX;
  uint64_t best_bytes = 0;
  for (uint32_t rank = 0; rank < rank_count; ++rank) {
    if (local_bytes[rank] > best_bytes ||
        (local_bytes[rank] == best_bytes && best == UINT32_MAX)) {
      best = rank;
      best_bytes = local_bytes[rank];
    }
  }
  return best_bytes == 0 ? UINT32_MAX : best;
}

iree_status_t loom_distributed_plan_topology_placement(
    uint32_t rank_count, const uint64_t* link_weight,
    iree_arena_allocator_t* arena,
    loom_distributed_placement_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_plan = (loom_distributed_placement_plan_t){
      .placement = rank_count > 1 ? LOOM_DISTRIBUTED_PLACEMENT_PEER
                                  : LOOM_DISTRIBUTED_PLACEMENT_COHERENT,
      .rank_count = rank_count,
  };
  if (rank_count == 0 || rank_count > LOOM_DISTRIBUTED_MAX_RANKS ||
      link_weight == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid distributed topology");
  }
  for (uint32_t rank = 0; rank < LOOM_DISTRIBUTED_MAX_RANKS; ++rank) {
    out_plan->device_for_rank[rank] = UINT32_MAX;
  }
  typedef struct {
    uint32_t left;
    uint32_t right;
    uint64_t weight;
  } link_t;
  link_t* links = NULL;
  const iree_host_size_t link_count =
      (iree_host_size_t)rank_count * (rank_count - 1) / 2;
  if (link_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, link_count, sizeof(*links), (void**)&links));
  }
  iree_host_size_t added = 0;
  uint64_t total_weight = 0;
  for (uint32_t left = 0; left < rank_count; ++left) {
    for (uint32_t right = (uint32_t)(left + 1); right < rank_count; ++right) {
      const uint64_t weight = link_weight[left * rank_count + right];
      links[added++] = (link_t){left, right, weight};
      total_weight += weight;
    }
  }
  for (iree_host_size_t i = 1; i < added; ++i) {
    const link_t key = links[i];
    iree_host_size_t j = i;
    while (j > 0 &&
           (links[j - 1].weight < key.weight ||
            (links[j - 1].weight == key.weight &&
             (links[j - 1].left > key.left ||
              (links[j - 1].left == key.left &&
               links[j - 1].right > key.right))))) {
      links[j] = links[j - 1];
      --j;
    }
    links[j] = key;
  }
  uint32_t next_device = 0;
  for (iree_host_size_t i = 0; i < added; ++i) {
    const link_t* link = &links[i];
    if (out_plan->device_for_rank[link->left] == UINT32_MAX &&
        out_plan->device_for_rank[link->right] == UINT32_MAX) {
      out_plan->device_for_rank[link->left] = next_device++;
      out_plan->device_for_rank[link->right] = next_device++;
    } else if (out_plan->device_for_rank[link->left] == UINT32_MAX) {
      out_plan->device_for_rank[link->left] = next_device++;
    } else if (out_plan->device_for_rank[link->right] == UINT32_MAX) {
      out_plan->device_for_rank[link->right] = next_device++;
    }
  }
  for (uint32_t rank = 0; rank < rank_count; ++rank) {
    if (out_plan->device_for_rank[rank] == UINT32_MAX) {
      out_plan->device_for_rank[rank] = next_device++;
    }
  }
  out_plan->link_weight = total_weight;
  return iree_ok_status();
}

iree_status_t loom_distributed_plan_pipeline(
    iree_host_size_t collective_count, uint32_t stage_count,
    iree_arena_allocator_t* arena, uint32_t** out_stages) {
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_stages);
  *out_stages = NULL;
  if (stage_count == 0) {
    stage_count = 1;
  }
  uint32_t* stages = NULL;
  if (collective_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, collective_count, sizeof(*stages), (void**)&stages));
  }
  for (iree_host_size_t i = 0; i < collective_count; ++i) {
    stages[i] = (uint32_t)(i % stage_count);
  }
  *out_stages = stages;
  return iree_ok_status();
}

void loom_distributed_plan_rank_skew(const uint64_t* rank_work_ns,
                                     uint32_t rank_count,
                                     uint64_t* out_max_skew_ns,
                                     uint64_t* out_mean_ns) {
  if (out_max_skew_ns) {
    *out_max_skew_ns = 0;
  }
  if (out_mean_ns) {
    *out_mean_ns = 0;
  }
  if (!rank_work_ns || rank_count == 0) {
    return;
  }
  uint64_t minimum = UINT64_MAX;
  uint64_t maximum = 0;
  uint64_t total = 0;
  for (uint32_t rank = 0; rank < rank_count; ++rank) {
    minimum = iree_min(minimum, rank_work_ns[rank]);
    maximum = iree_max(maximum, rank_work_ns[rank]);
    total += rank_work_ns[rank];
  }
  if (out_max_skew_ns) {
    *out_max_skew_ns = maximum - minimum;
  }
  if (out_mean_ns) {
    *out_mean_ns = total / rank_count;
  }
}

bool loom_distributed_plan_safe_peer_adoption(
    double control_rate, double peer_rate, double min_gain,
    uint32_t peer_error_count, bool same_workload) {
  return same_workload && peer_error_count == 0 && control_rate > 0.0 &&
         peer_rate > 0.0 && isfinite(control_rate) && isfinite(peer_rate) &&
         isfinite(min_gain) && min_gain >= 0.0 &&
         peer_rate >= control_rate * (1.0 + min_gain);
}
