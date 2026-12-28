// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Inferred launch-level vertical/horizontal fusion.
//
// The pass consumes the annotation-free launch graph built from existing
// module IR, clones the unchanged kernel bodies into synthetic fused kernel
// definitions, and replaces legal adjacent kernel.launch pairs with one launch.
// Unsupported or rejected candidates remain untouched and are counted in the
// pass statistics.

#ifndef LOOM_TRANSFORMS_KERNEL_LAUNCH_FUSION_H_
#define LOOM_TRANSFORMS_KERNEL_LAUNCH_FUSION_H_

#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_LAUNCH_FUSION_STATISTICS(V, statistics_type)            \
  V(statistics_type, sites_visited, "sites-visited",                 \
    "Number of kernel.launch sites inspected.")                      \
  V(statistics_type, candidates_considered, "candidates-considered", \
    "Number of adjacent launch pairs classified.")                   \
  V(statistics_type, vertical_fused, "vertical-fused",               \
    "Number of producer-consumer launch pairs fused.")               \
  V(statistics_type, horizontal_fused, "horizontal-fused",           \
    "Number of same-geometry independent launch pairs fused.")       \
  V(statistics_type, rejected, "rejected",                           \
    "Number of adjacent launch pairs left untouched.")

LOOM_PASS_STATISTICS_DECLARE(loom_launch_fusion_statistics,
                             loom_launch_fusion_statistics_t,
                             LOOM_LAUNCH_FUSION_STATISTICS)

// Returns immutable metadata for the launch-fusion pass.
const loom_pass_info_t* loom_launch_fusion_pass_info(void);

// Runs inferred launch fusion over one module snapshot.
iree_status_t loom_launch_fusion_run(loom_pass_t* pass, loom_module_t* module);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_KERNEL_LAUNCH_FUSION_H_
