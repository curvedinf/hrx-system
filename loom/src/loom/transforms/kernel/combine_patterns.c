// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/kernel/combine_patterns.h"

#include "loom/ir/module.h"
#include "loom/ops/kernel/ops.h"
#include "loom/rewrite/rewriter.h"

static bool loom_kernel_workgroup_reduce_chain_depends_on_results(
    loom_op_t* first_op, loom_op_t* candidate) {
  for (loom_op_t* prior = first_op; prior && prior != candidate;
       prior = prior->next_op) {
    if (!loom_kernel_workgroup_reduce_isa(prior)) {
      break;
    }
    const loom_value_slice_t results =
        loom_kernel_workgroup_reduce_results(prior);
    const loom_value_slice_t operands =
        loom_kernel_workgroup_reduce_values(candidate);
    for (iree_host_size_t result_index = 0; result_index < results.count;
         ++result_index) {
      for (iree_host_size_t operand_index = 0;
           operand_index < operands.count; ++operand_index) {
        if (results.values[result_index] == operands.values[operand_index]) {
          return true;
        }
      }
    }
  }
  return false;
}

static iree_status_t loom_kernel_workgroup_reduce_merge_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  if (!loom_kernel_workgroup_reduce_isa(op)) {
    return iree_ok_status();
  }
  const loom_combining_kind_t kind = loom_kernel_workgroup_reduce_kind(op);
  const uint8_t math_flags = loom_kernel_workgroup_reduce_math(op);
  iree_host_size_t op_count = 0;
  iree_host_size_t value_count = 0;
  for (loom_op_t* current = op; current != NULL;
       current = current->next_op) {
    if (!loom_kernel_workgroup_reduce_isa(current) ||
        loom_kernel_workgroup_reduce_kind(current) != kind ||
        loom_kernel_workgroup_reduce_math(current) != math_flags) {
      break;
    }
    if (current != op &&
        loom_kernel_workgroup_reduce_chain_depends_on_results(op, current)) {
      break;
    }
    const loom_value_slice_t values =
        loom_kernel_workgroup_reduce_values(current);
    if (!iree_host_size_checked_add(value_count, values.count,
                                    &value_count)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "workgroup reduce merge operand count overflow");
    }
    ++op_count;
  }
  if (op_count < 2) {
    return iree_ok_status();
  }

  loom_op_t** ops = NULL;
  loom_value_id_t* values = NULL;
  loom_type_t* result_types = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, op_count, sizeof(*ops), (void**)&ops));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, value_count, sizeof(*values), (void**)&values));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, value_count, sizeof(*result_types),
      (void**)&result_types));
  loom_op_t* current = op;
  iree_host_size_t value_offset = 0;
  for (iree_host_size_t i = 0; i < op_count; ++i) {
    ops[i] = current;
    const loom_value_slice_t op_values =
        loom_kernel_workgroup_reduce_values(current);
    const loom_value_slice_t op_results =
        loom_kernel_workgroup_reduce_results(current);
    if (op_values.count != op_results.count) {
      return iree_ok_status();
    }
    for (iree_host_size_t j = 0; j < op_values.count; ++j) {
      values[value_offset] = op_values.values[j];
      result_types[value_offset] =
          loom_module_value_type(rewriter->module, op_results.values[j]);
      ++value_offset;
    }
    current = current->next_op;
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* merged_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_workgroup_reduce_build(
      builder, kind, math_flags, values, value_count, result_types,
      value_count, op->location, &merged_op));
  const loom_value_slice_t merged_results =
      loom_kernel_workgroup_reduce_results(merged_op);
  iree_host_size_t old_value_offset = 0;
  for (iree_host_size_t i = 0; i < op_count; ++i) {
    const loom_value_slice_t old_results =
        loom_kernel_workgroup_reduce_results(ops[i]);
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, ops[i], merged_results.values + old_value_offset,
        old_results.count, checkpoint));
    for (iree_host_size_t j = 0; j < old_results.count; ++j) {
      IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
          rewriter, old_results.values[j],
          merged_results.values[old_value_offset + j]));
    }
    old_value_offset += old_results.count;
  }
  for (iree_host_size_t i = 0; i < op_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, ops[i]));
  }
  *out_changed = true;
  return iree_ok_status();
}

static const loom_rewrite_pattern_t kKernelSourceCombinePatterns[] = {
    {
        .root_kind = LOOM_OP_KERNEL_WORKGROUP_REDUCE,
        .match_and_rewrite = loom_kernel_workgroup_reduce_merge_pattern,
    },
};

const loom_rewrite_pattern_provider_t
    loom_kernel_source_combine_pattern_provider = {
        .name = IREE_SVL("kernel"),
        .patterns = kKernelSourceCombinePatterns,
        .pattern_count = IREE_ARRAYSIZE(kKernelSourceCombinePatterns),
};
