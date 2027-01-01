// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_EXECUTION_DISPATCH_H_
#define LOOM_RUNTIME_EXECUTION_DISPATCH_H_

#include "loom/runtime/execution/execution.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable native stage. Retains its executable and the source argument to
// HAL binding map, without recording a command buffer or allocating workspace.
typedef struct loom_runtime_dispatch_t loom_runtime_dispatch_t;

// Reusable multi-step native command batch with device-selected schedule
// metadata supplied through one of its rebindable slots.
typedef struct loom_runtime_persistent_dispatch_t
    loom_runtime_persistent_dispatch_t;

// Prepares a buffer-only entry using its compiled launch configuration. Scalar
// invocation parameters are not part of runner.execute_N; specialization and
// device-read input packets carry those model values instead. Reflection is
// checked here before the stage can accept work.
iree_status_t loom_runtime_dispatch_create(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_dispatch_config_t config, iree_allocator_t host_allocator,
    loom_runtime_dispatch_t** out_dispatch);

void loom_runtime_dispatch_retain(loom_runtime_dispatch_t* dispatch);
void loom_runtime_dispatch_release(loom_runtime_dispatch_t* dispatch);

// Whether another owner retains this descriptor. The caller holds a reference
// and serializes new borrows; concurrent releases may delay collection only.
bool loom_runtime_dispatch_is_shared(const loom_runtime_dispatch_t* dispatch);

// Number of logical buffer arguments, in authored launch signature order.
uint16_t loom_runtime_dispatch_binding_count(
    const loom_runtime_dispatch_t* dispatch);

// One direct dispatch entry in an ordered runtime batch.
typedef struct loom_runtime_dispatch_batch_entry_t {
  // Prepared immutable direct stage. Borrowed for the duration of the call.
  const loom_runtime_dispatch_t* dispatch;
  // Logical argument bindings in authored signature order.
  iree_hal_buffer_binding_table_t bindings;
} loom_runtime_dispatch_batch_entry_t;

// Submits on the model's ordinary work timeline. bindings has exactly the
// prepared arity; scratch has that many entries and is private to the current
// invocation. HAL captures scratch and retains resources before returning.
iree_status_t loom_runtime_dispatch_issue(
    const loom_runtime_dispatch_t* dispatch,
    loom_runtime_execution_t* execution,
    iree_hal_buffer_binding_table_t bindings, iree_hal_buffer_ref_t* scratch,
    uint64_t* out_value);

// Submits an ordered batch of prepared direct stages as one command-buffer
// execution on the model work timeline. Each entry's logical bindings map
// through that dispatch's reflected argument-to-binding map; arity mismatches
// reject before submission. |scratch_allocator| supplies temporary binding-ref
// storage that does not survive this call. The batch returns one accepted work
// value representing completion of the complete ordered sequence.
iree_status_t loom_runtime_dispatch_batch_issue(
    const loom_runtime_dispatch_batch_entry_t* entries,
    iree_host_size_t entry_count, loom_runtime_execution_t* execution,
    iree_allocator_t scratch_allocator, uint64_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_EXECUTION_DISPATCH_H_
