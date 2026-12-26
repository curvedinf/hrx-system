// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fold fragment accumulator loads from zero-initialized workgroup tiles.
//
// Cooperative matrix kernels commonly clear a workgroup accumulator tile with
// zero stores, synchronize, and load the cleared tile as a fragment<init>. When
// the stores provably cover every element of the view on every execution path,
// the fragment load can use a register-splat zero fragment instead. Removing
// the now-dead clear also shortens the workgroup allocation's live range so
// storage packing can reuse it.

#ifndef LOOM_TRANSFORMS_VIEW_WORKGROUP_FRAGMENT_INIT_H_
#define LOOM_TRANSFORMS_VIEW_WORKGROUP_FRAGMENT_INIT_H_

#include "iree/base/api.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_workgroup_fragment_init_pass_info(void);

iree_status_t loom_workgroup_fragment_init_run(loom_pass_t* pass,
                                               loom_module_t* module,
                                               loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VIEW_WORKGROUP_FRAGMENT_INIT_H_
