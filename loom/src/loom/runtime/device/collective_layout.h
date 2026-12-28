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

#endif  // LOOM_RUNTIME_DEVICE_COLLECTIVE_LAYOUT_H_
