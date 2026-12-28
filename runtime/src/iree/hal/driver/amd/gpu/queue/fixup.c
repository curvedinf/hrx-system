// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/fixup.h"

// The device ABI uses 24 index bits and 6 shift bits. The following bit
// belongs exclusively to the finalized CPU replay plan.
#define IREE_HAL_AMD_GPU_FIXUP_HOST_WIDE (UINT32_C(1) << 30)
// The first entry marks tables with at least one compacted replacement.
#define IREE_HAL_AMD_GPU_FIXUP_HOST_COMPACT (UINT32_C(1) << 31)

uint32_t iree_hal_amd_gpu_fixup_compact_host(iree_hal_amd_gpu_fixup_t* entries,
                                             uint32_t entry_count) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < entry_count; ++i) {
    iree_hal_amd_gpu_fixup_t entry = entries[i];
    if (i + 1 < entry_count && (entry.source >> 24) < 32 &&
        entry.target_offset <= UINT32_MAX - 4 &&
        entries[i + 1].target_offset == entry.target_offset + 4 &&
        entries[i + 1].source == (entry.source | (32u << 24)) &&
        entries[i + 1].addend == entry.addend) {
      entry.source |= IREE_HAL_AMD_GPU_FIXUP_HOST_WIDE;
      ++i;
    }
    entries[count++] = entry;
  }
  if (count < entry_count) {
    entries[0].source |= IREE_HAL_AMD_GPU_FIXUP_HOST_COMPACT;
  }
  return count;
}

void iree_hal_amd_gpu_fixup_apply(const iree_hal_amd_gpu_fixup_t* entries,
                                  uint32_t entry_count, const uint64_t* values,
                                  void* target) {
  for (uint32_t i = 0; i < entry_count; ++i) {
    const iree_hal_amd_gpu_fixup_t entry = entries[i];
    iree_unaligned_store_le_u32(
        (uint8_t*)target + entry.target_offset,
        (uint32_t)((values[entry.source & 0xFFFFFFu] + entry.addend) >>
                   ((entry.source >> 24) & 63)));
  }
}

void iree_hal_amd_gpu_fixup_apply_host(const iree_hal_amd_gpu_fixup_t* entries,
                                       uint32_t entry_count,
                                       const uint64_t* values, void* target) {
  if (!entry_count ||
      !(entries[0].source & IREE_HAL_AMD_GPU_FIXUP_HOST_COMPACT)) {
    iree_hal_amd_gpu_fixup_apply(entries, entry_count, values, target);
    return;
  }
  for (uint32_t i = 0; i < entry_count; ++i) {
    const iree_hal_amd_gpu_fixup_t entry = entries[i];
    const uint64_t value = (values[entry.source & 0xFFFFFFu] + entry.addend) >>
                           ((entry.source >> 24) & 63);
    uint8_t* destination = (uint8_t*)target + entry.target_offset;
    if (entry.source & IREE_HAL_AMD_GPU_FIXUP_HOST_WIDE) {
      iree_unaligned_store_le_u64(destination, value);
    } else {
      iree_unaligned_store_le_u32(destination, (uint32_t)value);
    }
  }
}
