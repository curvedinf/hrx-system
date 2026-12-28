// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/kernel/combine_patterns.h"

#include "loom/analysis/kernel_launch_graph.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/view/ops.h"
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

static bool loom_kernel_constant_index(const loom_module_t* module,
                                       loom_value_id_t id, int64_t* result) {
  const loom_value_t* value = loom_module_value(module, id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (!def || !loom_index_constant_isa(def)) {
    return false;
  }
  *result = loom_attr_as_i64(loom_index_constant_value(def));
  return true;
}

// Keep a dense per-workitem state cell in SSA for the whole recurrence.
// Only a nonempty loop can unconditionally issue the initial read and final
// write. Reject any intervening memory effects or synchronization, and keep
// each floating-point update in precisely the same order and storage type.
static iree_status_t loom_kernel_state_recurrence_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  const loom_module_t* module = rewriter->module;
  const loom_op_t* kernel = op->parent_op;
  if (!kernel || !loom_kernel_def_isa(kernel) || op->result_count ||
      loom_scf_for_body(op)->block_count != 1 ||
      loom_scf_for_pipeline_depth_is_present(op) ||
      loom_scf_for_unroll_factor_is_present(op) ||
      loom_scf_for_has_unroll_policy(op) ||
      loom_scf_for_has_unroll_schedule(op)) {
    return iree_ok_status();
  }
  loom_block_t* body = loom_region_entry_block(loom_scf_for_body(op));
  loom_op_t* load = body->first_op;
  loom_op_t* yield = body->last_op;
  if (!load || !loom_view_load_isa(load) || !loom_scf_yield_isa(yield) ||
      !yield->prev_op || !loom_view_store_isa(yield->prev_op)) {
    return iree_ok_status();
  }
  loom_op_t* store = yield->prev_op;
  const loom_value_id_t cell = loom_view_load_view(load);
  const loom_value_slice_t read = loom_view_load_indices(load);
  const loom_value_slice_t write = loom_view_store_indices(store);
  if (cell != loom_view_store_view(store) || read.count != 1 ||
      write.count != 1 || read.values[0] != write.values[0] ||
      loom_view_store_memory_flags(store)) {
    return iree_ok_status();
  }
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(kernel));
  const loom_kernel_lane_access_t access =
      loom_kernel_launch_lane_access(module, entry, load, false);
  if (access.index != LOOM_KERNEL_LANE_INDEX_GLOBAL_X ||
      (access.element != LOOM_SCALAR_TYPE_I32 &&
       access.element != LOOM_SCALAR_TYPE_F32)) {
    return iree_ok_status();
  }
  // The address must be formed outside the loop. A dense global x index
  // is injective only when the other two dispatch dimensions are singletons.
  const loom_value_t* index = loom_module_value(module, read.values[0]);
  const loom_value_t* view = loom_module_value(module, cell);
  if (loom_value_def_op(index)->parent_block != entry ||
      (!loom_value_is_block_arg(view) &&
       loom_value_def_op(view)->parent_block != entry)) {
    return iree_ok_status();
  }
  loom_target_workgroup_size_t size;
  loom_target_dispatch_workgroup_count_t grid;
  if (!loom_kernel_def_static_workgroup_size(module, kernel, &size) ||
      !loom_kernel_def_static_workgroup_count(module, kernel, &grid) ||
      size.y != 1 || size.z != 1 || grid.y != 1 || grid.z != 1 || !size.x ||
      grid.x > INT32_MAX / size.x) {
    return iree_ok_status();
  }
  int64_t lo = 0, hi = 0, step = 0;
  if (!loom_kernel_constant_index(module, loom_scf_for_lower_bound(op), &lo) ||
      !loom_kernel_constant_index(module, loom_scf_for_upper_bound(op), &hi) ||
      !loom_kernel_constant_index(module, loom_scf_for_step(op), &step) ||
      step <= 0 || lo < 0 || hi <= lo || hi - lo <= step) {
    return iree_ok_status();
  }
  for (loom_op_t* it = load->next_op; it != store; it = it->next_op) {
    const loom_trait_flags_t traits = loom_op_effective_traits(module, it);
    if (it->region_count || it->successor_count ||
        !iree_all_bits_set(traits,
                           LOOM_TRAIT_PURE | LOOM_TRAIT_SAFE_TO_SPECULATE) ||
        iree_any_bit_set(
            traits, LOOM_TRAIT_CONVERGENT | LOOM_TRAIT_CONTEXTUAL |
                        LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_MEMORY_FENCE |
                        LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_READS_MEMORY |
                        LOOM_TRAIT_WRITES_MEMORY | LOOM_TRAIT_UNKNOWN_EFFECTS |
                        LOOM_TRAIT_UNIQUE_IDENTITY |
                        LOOM_TRAIT_STORAGE_RELATION)) {
      return iree_ok_status();
    }
  }
  const loom_value_id_t initial = loom_view_load_result(load);
  const loom_type_t type = loom_module_value_type(module, initial);
  if (!loom_type_equal(
          type, loom_module_value_type(module, loom_view_store_value(store)))) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_move_before(rewriter, load, op));
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      builder, 0, loom_scf_for_lower_bound(op), loom_scf_for_upper_bound(op),
      loom_scf_for_step(op), &initial, 1, &type, NULL, 0, LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID, 0, 0, op->location, &loop));
  loom_region_t* region = loom_scf_for_body(loop);
  loom_builder_ip_t parent = loom_builder_enter_region(builder, loop, region);
  loom_block_t* next = loom_region_entry_block(region);
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
      rewriter, loom_block_arg_id(body, 0), loom_block_arg_id(next, 0)));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_except(
      rewriter, initial, loom_block_arg_id(next, 1), loop));
  const loom_value_id_t result = loom_view_store_value(store);
  loom_op_t* next_yield = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, &result, 1, yield->location, &next_yield));
  loom_builder_restore(builder, parent);
  while (body->first_op != store) {
    IREE_RETURN_IF_ERROR(
        loom_rewriter_move_before(rewriter, body->first_op, next_yield));
  }
  IREE_RETURN_IF_ERROR(
      loom_rewriter_set_operand(rewriter, store, 0, loom_op_results(loop)[0]));
  IREE_RETURN_IF_ERROR(loom_rewriter_move_before(rewriter, store, op));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  *out_changed = true;
  return iree_ok_status();
}

static const loom_rewrite_pattern_t kKernelSourceCombinePatterns[] = {
    {
        .root_kind = LOOM_OP_SCF_FOR,
        .match_and_rewrite = loom_kernel_state_recurrence_pattern,
    },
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
