// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_
#define LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/runtime/command/program.h"

#ifdef __cplusplus
extern "C" {
#endif

// Implementation of one program-local kernel requirement, resolved at load
// time.
typedef struct loom_cmd_program_hal_entry_t {
  // Borrowed executable loaded for the command buffer's exact queue family.
  iree_hal_executable_t* executable;
  // Executable-local function implementing the requirement.
  iree_hal_executable_function_t function;
} loom_cmd_program_hal_entry_t;

// Materializes a parsed portable program into a reusable HAL command buffer.
// This cold path combines logical command arguments with executable reflection;
// it does not inspect source IR or assign meanings to the program's buffer
// slots. |fixed_bindings| and |entries| are in the program's dense requirement
// order. Fixed binding ranges are the roots against which artifact-relative
// command ranges are resolved. Successful recording retains their buffers and
// the executables. Artifact bytes and input arrays may be released when this
// returns. Rebindable slots,
// including the transient slab, must be supplied at issue time; recording
// allocates none of their backing storage. |out_command_buffer| is untouched on
// failure. |mode| selects HAL recording policy, including retained profiling
// metadata when a caller intends to profile these reusable commands.
// |scratch_allocator| supplies only transient reflection and recording storage;
// no allocation from it survives this call. HAL objects use the queue family's
// allocator. An arena may be reset immediately after recording completes.
// A non-NULL range selects contiguous commands. NULL selects the complete
// program. The caller supplies the original bindings, preserves live
// workspace, and orders successive ranges with semaphores. Each recording
// acquires external writes, including grids, before its first command and
// releases its writes after the last.
// Captures require queue-family command timestamps and transfer-writable
// targets. A rebindable target also requires indirect command timestamps.
iree_status_t loom_cmd_program_hal_command_buffer_create(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, const loom_cmd_program_t* program,
    const loom_cmd_program_command_range_t* range,
    iree_host_size_t fixed_buffer_count,
    const iree_hal_buffer_binding_t* fixed_bindings,
    iree_host_size_t entry_count, const loom_cmd_program_hal_entry_t* entries,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

// One ordered segment of a repeated composite recording. Each segment retains
// its own fixed roots and authored rebindable layout, remapped into the
// composite binding table by |binding_map|. The map has exactly
// program->requirements.rebindable_binding_count entries; NULL is accepted
// only when that count is zero. Fixed bindings are borrowed for the call and
// captured by the HAL where referenced.
typedef struct loom_cmd_program_hal_segment_t {
  // Immutable parsed command program.
  const loom_cmd_program_t* program;
  // Loaded entries in the program's local slot order.
  const loom_cmd_program_hal_entry_t* entries;
  // Number of loaded entries, matching program->requirements.entry_count.
  iree_host_size_t entry_count;
  // Fixed roots in program fixed_buffer_index order.
  const iree_hal_buffer_binding_t* fixed_bindings;
  // Composite binding slot for each local rebindable root.
  const uint32_t* binding_map;
  // Number of entries in binding_map.
  iree_host_size_t binding_map_count;
  // Optional contiguous command selection; NULL selects the full program.
  const loom_cmd_program_command_range_t* range;
} loom_cmd_program_hal_segment_t;

// Records one reusable command buffer containing the complete ordered segment
// sequence repeated |iterations| times. Every transition between segments
// (including between repetitions) records a full dispatch/transfer/indirect
// visibility barrier. The recording has one external acquire before the first
// segment and one release after the last. |rebindable_binding_count| is the
// composite binding-table capacity supplied when executing the command buffer.
// Recording retains referenced executables and fixed buffers.
iree_status_t loom_cmd_program_hal_command_buffer_create_repeated(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, iree_host_size_t segment_count,
    const loom_cmd_program_hal_segment_t* segments,
    iree_host_size_t rebindable_binding_count, uint32_t iterations,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_
