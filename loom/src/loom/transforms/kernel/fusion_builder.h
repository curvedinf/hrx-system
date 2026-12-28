// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared body construction for materialized and same-module launch pairs.
// Both source definitions and the new symbol belong to the destination module.

#ifndef LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_
#define LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_

#include "loom/analysis/kernel_launch_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

iree_status_t loom_kernel_fusion_build(loom_module_t* module,
                                       const loom_kernel_launch_site_t* first,
                                       const loom_kernel_launch_site_t* second,
                                       loom_kernel_launch_fusion_kind_t kind,
                                       loom_kernel_exchange_t exchange,
                                       loom_symbol_ref_t fused_ref,
                                       iree_arena_allocator_t* arena);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_
