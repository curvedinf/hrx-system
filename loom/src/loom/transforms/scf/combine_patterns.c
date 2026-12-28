// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scf/combine_patterns.h"

#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/elementwise_fold.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/rewriter.h"

static iree_status_t loom_scf_select_combine_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_select_combine_integer_extremum(op, rewriter, out_changed);
}

static bool loom_scf_can_skip_inactive_op(const loom_module_t* module,
                                          loom_op_t* op) {
  if (op->region_count || op->successor_count || !op->result_count) {
    return false;
  }
  if (loom_view_load_isa(op)) {
    const loom_type_t result =
        loom_module_value_type(module, loom_view_load_result(op));
    return !loom_view_load_memory_flags(op) && loom_type_is_scalar(result) &&
           (loom_scalar_type_is_integer(loom_type_element_type(result)) ||
            loom_scalar_type_is_float(loom_type_element_type(result)));
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  return iree_all_bits_set(traits,
                           LOOM_TRAIT_PURE | LOOM_TRAIT_SAFE_TO_SPECULATE) &&
         !iree_any_bit_set(
             traits,
             LOOM_TRAIT_CONVERGENT | LOOM_TRAIT_CONTEXTUAL |
                 LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_MEMORY_FENCE |
                 LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_READS_MEMORY |
                 LOOM_TRAIT_WRITES_MEMORY | LOOM_TRAIT_UNKNOWN_EFFECTS |
                 LOOM_TRAIT_UNIQUE_IDENTITY | LOOM_TRAIT_STORAGE_RELATION);
}

// A causal or live-prefix mask becomes an exclusive upper bound. Index
// comparisons are signed. Unsigned predicates can disagree for negative
// values and offset loops have a different order, so do not fold them here.
static bool loom_scf_value_is_local(const loom_value_t* value,
                                    const loom_block_t* body) {
  return loom_value_is_block_arg(value)
             ? loom_value_def_block(value) == body
             : loom_value_def_op(value)->parent_block == body;
}

static loom_value_id_t loom_scf_prefix_limit(const loom_module_t* module,
                                             const loom_block_t* body,
                                             const loom_value_t* mask,
                                             bool update_on_true) {
  if (loom_value_is_block_arg(mask)) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_op_t* cmp = loom_value_def_op(mask);
  const loom_value_id_t iv = loom_block_arg_id(body, 0);
  if (!loom_index_cmp_isa(cmp) || loom_type_element_type(loom_module_value_type(
                                      module, iv)) != LOOM_SCALAR_TYPE_INDEX) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_index_cmp_predicate_t pred = loom_index_cmp_predicate(cmp);
  const loom_value_id_t lhs = loom_index_cmp_lhs(cmp);
  const loom_value_id_t rhs = loom_index_cmp_rhs(cmp);
  loom_value_id_t limit = LOOM_VALUE_ID_INVALID;
  if (lhs == iv && pred == (update_on_true ? LOOM_INDEX_CMP_PREDICATE_SLT
                                           : LOOM_INDEX_CMP_PREDICATE_SGE)) {
    limit = rhs;
  } else if (rhs == iv &&
             pred == (update_on_true ? LOOM_INDEX_CMP_PREDICATE_SGT
                                     : LOOM_INDEX_CMP_PREDICATE_SLE)) {
    limit = lhs;
  }
  if (limit == LOOM_VALUE_ID_INVALID ||
      loom_scf_value_is_local(loom_module_value(module, limit), body)) {
    return LOOM_VALUE_ID_INVALID;
  }
  return limit;
}

// Predicate a recurrence when a common mask preserves every carried value.
// Inactive rows then have zero iterations. Active rows
// execute the original operations in the original order. In particular this
// does not replace a floating-point reduction with a reassociated tree.
static iree_status_t loom_scf_masked_recurrence_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  loom_region_t* region = loom_scf_for_body(op);
  if (!op->result_count || region->block_count != 1 ||
      loom_scf_for_pipeline_depth_is_present(op) ||
      loom_scf_for_unroll_factor_is_present(op) ||
      loom_scf_for_has_unroll_policy(op) ||
      loom_scf_for_has_unroll_schedule(op)) {
    return iree_ok_status();
  }
  loom_block_t* body = loom_region_entry_block(region);
  loom_op_t* yield = body->last_op;
  if (!yield || !loom_scf_yield_isa(yield) ||
      yield->operand_count != op->result_count ||
      body->arg_count != op->result_count + 1) {
    return iree_ok_status();
  }
  const loom_module_t* module = rewriter->module;
  loom_value_id_t mask = LOOM_VALUE_ID_INVALID;
  bool update_on_true = false;
  loom_value_id_t limit = LOOM_VALUE_ID_INVALID;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t carried = loom_block_arg_id(body, i + 1);
    const loom_value_t* value =
        loom_module_value(module, loom_op_operands(yield)[i]);
    if (loom_value_is_block_arg(value)) {
      return iree_ok_status();
    }
    const loom_op_t* select = loom_value_def_op(value);
    if (!select || select->parent_block != body ||
        !loom_scf_select_isa(select)) {
      return iree_ok_status();
    }
    const bool on_true = loom_scf_select_false_value(select) == carried;
    const bool on_false = loom_scf_select_true_value(select) == carried;
    if (on_true == on_false) {
      return iree_ok_status();
    }
    if (i == 0) {
      mask = loom_scf_select_condition(select);
      update_on_true = on_true;
      const loom_value_t* cond = loom_module_value(module, mask);
      if (!loom_type_is_scalar(loom_module_value_type(module, mask))) {
        return iree_ok_status();
      }
      if (loom_scf_value_is_local(cond, body)) {
        limit = loom_scf_prefix_limit(module, body, cond, update_on_true);
        if (limit == LOOM_VALUE_ID_INVALID) {
          return iree_ok_status();
        }
      }
    } else if (on_true != update_on_true ||
               loom_scf_select_condition(select) != mask) {
      return iree_ok_status();
    }
  }
  for (loom_op_t* it = body->first_op; it != yield; it = it->next_op) {
    if (!loom_scf_can_skip_inactive_op(module, it)) {
      return iree_ok_status();
    }
  }
  loom_type_t types[8];
  if (op->result_count > IREE_ARRAYSIZE(types) || op->tied_result_count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < op->result_count; ++i) {
    types[i] = loom_module_value_type(module, loom_op_results(op)[i]);
    if (!loom_type_is_scalar(types[i]) ||
        !(loom_scalar_type_is_float(loom_type_element_type(types[i])) ||
          loom_scalar_type_is_integer(loom_type_element_type(types[i])))) {
      return iree_ok_status();
    }
  }
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  if (limit != LOOM_VALUE_ID_INVALID) {
    loom_op_t* end = NULL;
    IREE_RETURN_IF_ERROR(loom_index_min_build(
        builder, loom_scf_for_upper_bound(op), limit, op->location, &end));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_set_operand(rewriter, op, 1, loom_index_min_result(end)));
  } else {
    // Branch once outside the loop. Making the trip count lane-dependent
    // instead would force a new EXEC mask on every iteration of dense rows.
    loom_op_t* branch = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_if_build(
        builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION, mask, types,
        op->result_count, NULL, 0, op->location, &branch));
    for (uint16_t i = 0; i < op->result_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
          rewriter, loom_op_results(op)[i], loom_op_results(branch)[i]));
    }
    loom_op_t* active_yield = NULL;
    for (uint16_t arm = 0; arm < 2; ++arm) {
      const bool active = (arm == 0) == update_on_true;
      loom_builder_ip_t parent =
          loom_builder_enter_region(builder, branch,
                                    arm ? loom_scf_if_else_region(branch)
                                        : loom_scf_if_then_region(branch));
      loom_op_t* result = NULL;
      IREE_RETURN_IF_ERROR(loom_scf_yield_build(
          builder,
          active ? loom_op_results(op) : loom_scf_for_iter_args(op).values,
          op->result_count, op->location, &result));
      loom_builder_restore(builder, parent);
      if (active) {
        active_yield = result;
      }
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_move_before(rewriter, op, active_yield));
  }
  // Change only the yield uses. A select may feed other live values too.
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_op_t* select = loom_value_def_op(
        loom_module_value(module, loom_op_operands(yield)[i]));
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        rewriter, yield, i,
        update_on_true ? loom_scf_select_true_value(select)
                       : loom_scf_select_false_value(select)));
  }
  *out_changed = true;
  return iree_ok_status();
}

static const loom_rewrite_pattern_t kScfSourceCombinePatterns[] = {
    {
        .root_kind = LOOM_OP_SCF_FOR,
        .match_and_rewrite = loom_scf_masked_recurrence_pattern,
    },
    {
        .root_kind = LOOM_OP_SCF_SELECT,
        .match_and_rewrite = loom_scf_select_combine_pattern,
    },
};

const loom_rewrite_pattern_provider_t loom_scf_source_combine_pattern_provider =
    {
        .name = IREE_SVL("scf"),
        .patterns = kScfSourceCombinePatterns,
        .pattern_count = IREE_ARRAYSIZE(kScfSourceCombinePatterns),
};
