// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Workgroup staging for subgroup-replicated read-only row loads.
//
// A multi-subgroup workgroup often evaluates independent output columns against
// the same input row. When each subgroup re-reads the row from global memory,
// the workgroup issues redundant traffic. This pass stages one bounded row
// slice into padded workgroup storage and rewrites matching vector loads to
// read the staged copy.

#ifndef LOOM_TRANSFORMS_VIEW_WORKGROUP_LOAD_STAGING_H_
#define LOOM_TRANSFORMS_VIEW_WORKGROUP_LOAD_STAGING_H_

#include "iree/base/api.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_workgroup_load_staging_pass_info(void);

iree_status_t loom_workgroup_load_staging_run(loom_pass_t* pass,
                                              loom_module_t* module,
                                              loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VIEW_WORKGROUP_LOAD_STAGING_H_
