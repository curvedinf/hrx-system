// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_DEVICE_COLLECTIVE_LAYOUT_H_
#define LOOM_RUNTIME_DEVICE_COLLECTIVE_LAYOUT_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

// One bounded startup transaction. Pool 0 has system atomics, while the
// remaining pools are local to distinct participating devices.
#define LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS 128
typedef struct loom_runtime_collective_range_t {
  iree_host_size_t pool;
  iree_device_size_t offset;
  iree_device_size_t length;
  iree_device_size_t source_offset;
} loom_runtime_collective_range_t;

typedef struct loom_runtime_collective_layout_t {
  iree_device_size_t extent;
  iree_host_size_t count;
  iree_device_size_t sizes[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1];
  loom_runtime_collective_range_t ranges[LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS];
} loom_runtime_collective_layout_t;

// A zero stripe puts every payload page on the first participating device.
// Round the end of the control prefix up to protect any partially used page.
static inline iree_status_t loom_runtime_collective_layout_plan(
    iree_device_size_t bytes, iree_device_size_t control,
    iree_device_size_t unit, iree_host_size_t devices,
    iree_device_size_t stripe, uint32_t slots,
    loom_runtime_collective_layout_t* layout) {
  memset(layout, 0, sizeof(*layout));
  if (!control || control >= bytes || !unit ||
      !iree_device_size_is_power_of_two(unit) || stripe % unit || !devices ||
      devices > IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT ||
      bytes > IREE_DEVICE_SIZE_MAX - (unit - 1)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid collective page geometry");
  }
  layout->extent = iree_device_align(bytes, unit);
  // A ring can reuse the same coherent prefix in each slot. Keep both
  // partially covered pages coherent, without changing the logical stride.
  if (!slots) {
    slots = 1;
  }
  const iree_device_size_t stride = bytes / slots;
  if (slots > LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS / 2 || control >= stride ||
      (slots > 1 && (stride - control) / unit < 2)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid collective slot geometry");
  }
  iree_host_size_t owner = 0;
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const iree_device_size_t begin = stride * slot;
    const iree_device_size_t end =
        slot + 1 == slots ? layout->extent : (begin + stride) & ~(unit - 1);
    iree_device_size_t offset = begin & ~(unit - 1);
    const iree_device_size_t payload = iree_device_align(begin + control, unit);
    while (offset < end) {
      if (layout->count == LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "too many collective mappings");
      }
      iree_host_size_t pool = 0;
      iree_device_size_t length = end - offset;
      if (offset < payload) {
        length = payload - offset;
      } else {
        pool = 1;
        if (stripe) {
          length = iree_min(length, stripe);
          pool += owner++ % devices;
        }
      }
      const loom_runtime_collective_range_t range = {pool, offset, length,
                                                     layout->sizes[pool]};
      layout->ranges[layout->count++] = range;
      layout->sizes[pool] += length;
      offset += length;
    }
  }
  return iree_ok_status();
}

// Collective algorithm selection for one bounded message.
typedef enum loom_runtime_collective_algorithm_e {
  // Direct pairwise exchange; lowest latency for small messages.
  LOOM_RUNTIME_COLLECTIVE_ONE_STAGE = 0,
  // Reduce-scatter followed by all-gather; lower traffic for larger messages.
  LOOM_RUNTIME_COLLECTIVE_TWO_STAGE = 1,
  // Ring exchange when the payload spans many cache-line units.
  LOOM_RUNTIME_COLLECTIVE_RING = 2,
} loom_runtime_collective_algorithm_t;

typedef struct loom_runtime_collective_plan_t {
  loom_runtime_collective_algorithm_t algorithm;
  // Number of equal payload chunks exchanged per participating rank.
  uint32_t chunk_count;
  // Bytes in one full chunk; the final chunk may be shorter.
  iree_device_size_t chunk_bytes;
  // Number of synchronization stages in the selected algorithm.
  uint32_t stage_count;
  // Estimated bytes moved across the interconnect for one collective.
  iree_device_size_t traffic_bytes;
  // Number of peers each rank exchanges with.
  uint32_t peer_count;
} loom_runtime_collective_plan_t;

// Chooses a deterministic all-reduce algorithm and chunking for |bytes| of
// payload across |world_size| ranks. |unit| is the page/cache-line transfer
// unit. The selection is pure: no topology, device, or clock assumptions are
// hidden in it. Callers may use the result to generate collective kernels or
// to compare against measured hardware crossovers.
static inline iree_status_t loom_runtime_collective_plan(
    iree_device_size_t bytes, iree_device_size_t unit,
    iree_host_size_t world_size, loom_runtime_collective_plan_t* out_plan) {
  if (!out_plan || !unit || !iree_device_size_is_power_of_two(unit) ||
      world_size < 2 || world_size > IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT ||
      bytes > IREE_DEVICE_SIZE_MAX - (unit - 1)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid collective message geometry");
  }
  const iree_device_size_t payload = iree_device_align(bytes, unit);
  const uint32_t chunks =
      payload / unit > UINT32_MAX ? UINT32_MAX : (uint32_t)(payload / unit);
  const iree_device_size_t per_rank = payload / world_size;
  // One stage minimizes latency for tiny messages. Ring is profitable once a
  // rank has enough independent units to pipeline; two-stage reduces traffic
  // in between. The thresholds are deterministic units of the transfer unit.
  loom_runtime_collective_algorithm_t algorithm =
      LOOM_RUNTIME_COLLECTIVE_ONE_STAGE;
  uint32_t stages = 1;
  if (chunks >= 8 && world_size >= 4) {
    algorithm = LOOM_RUNTIME_COLLECTIVE_RING;
    stages = 2;
  } else if (chunks >= 2 && world_size > 2) {
    algorithm = LOOM_RUNTIME_COLLECTIVE_TWO_STAGE;
    stages = 2;
  }
  iree_device_size_t traffic = payload * (world_size - 1);
  if (algorithm == LOOM_RUNTIME_COLLECTIVE_TWO_STAGE ||
      algorithm == LOOM_RUNTIME_COLLECTIVE_RING) {
    traffic = 2 * per_rank * (world_size - 1);
  }
  *out_plan = (loom_runtime_collective_plan_t){
      .algorithm = algorithm,
      .chunk_count = chunks,
      .chunk_bytes = unit,
      .stage_count = stages,
      .traffic_bytes = traffic,
      .peer_count = (uint32_t)(world_size - 1),
  };
  return iree_ok_status();
}

#endif  // LOOM_RUNTIME_DEVICE_COLLECTIVE_LAYOUT_H_