// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Hoist address-known loads above independent work in their own block.

#ifndef LOOM_TRANSFORMS_SCF_HOIST_REGION_LOADS_H_
#define LOOM_TRANSFORMS_SCF_HOIST_REGION_LOADS_H_

#include "iree/base/api.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_hoist_region_loads_pass_info(void);

iree_status_t loom_hoist_region_loads_run(loom_pass_t* pass, loom_module_t* module,
                                          loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_SCF_HOIST_REGION_LOADS_H_
