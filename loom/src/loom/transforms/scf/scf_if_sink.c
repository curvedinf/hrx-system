// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scf/scf_if_sink.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/analysis/availability.h"
#include "loom/ir/attribute.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/type_refs.h"
#include "loom/ir/types.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"

// A wide vector result carried out of an scf.if often feeds a short chain of
// pure shape-preserving vector operations. If an arm already computes part of
// that chain from the value it yields, cloning the chain into both arms exposes
// CSE inside that arm and replaces the wide if result with a narrower derived
// result (for example a predicate mask). We only sink a consumer closure when
// it removes at least one if result, yields a strictly narrower result set, and
// at least one cloned operation matches existing arm-local work.
//
// Consumers whose result changes vector shape (such as reductions) and scalar
// chains stay outside the if. This keeps the transformation limited to
// elementwise/unary/binary vector value flow and preserves the existing result
// category boundary.

#define LOOM_SCF_IF_SINK_MAX_RESULTS 16
#define LOOM_SCF_IF_SINK_MAX_OPS 32

#define LOOM_SCF_IF_SINK_STATISTICS(V, statistics_type)                  \
  V(statistics_type, ifs_rewritten, "ifs-rewritten",                     \
    "Number of scf.if operations rewritten.")                            \
  V(statistics_type, results_dropped, "results-dropped",                 \
    "Number of scf.if results removed.")                                 \
  V(statistics_type, vector_ops_sunk, "vector-ops-sunk",                 \
    "Number of vector operations sunk into both branches.")

LOOM_PASS_STATISTICS_DEFINE(loom_scf_if_sink_statistics,
                            loom_scf_if_sink_statistics_t,
                            LOOM_SCF_IF_SINK_STATISTICS)

static const loom_pass_info_t loom_scf_if_sink_pass_info_storage = {
    .name = IREE_SVL("scf-if-sink"),
    .description = IREE_SVL(
        "Sink pure shape-preserving vector consumers of scf.if results into "
        "both branches."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_scf_if_sink_statistics_layout,
};

const loom_pass_info_t* loom_scf_if_sink_pass_info(void) {
  return &loom_scf_if_sink_pass_info_storage;
}

//===----------------------------------------------------------------------===//
// Region traversal stack
//===----------------------------------------------------------------------===//

typedef struct loom_scf_if_sink_region_stack_t {
  loom_region_t** regions;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_scf_if_sink_region_stack_t;

static iree_status_t loom_scf_if_sink_region_stack_push(
    iree_arena_allocator_t* arena,
    loom_scf_if_sink_region_stack_t* stack, loom_region_t* region) {
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }
  if (stack->count >= stack->capacity) {
    const iree_host_size_t new_capacity =
        stack->capacity == 0 ? 16 : stack->capacity * 2;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, stack->count, new_capacity, sizeof(*stack->regions),
        &stack->capacity, (void**)&stack->regions));
  }
  stack->regions[stack->count++] = region;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Legality predicates
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_if_sink_find_type_ref(loom_value_id_t value_id,
                                                    void* user_data) {
  (void)value_id;
  *(bool*)user_data = true;
  return iree_ok_status();
}

static bool loom_scf_if_sink_type_has_refs(const loom_module_t* module,
                                           loom_type_t type) {
  bool found = false;
  iree_status_t status =
      loom_type_walk_value_refs(module, type, loom_scf_if_sink_find_type_ref,
                                &found);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return true;
  }
  return found;
}

static bool loom_scf_if_sink_op_can_sink(const loom_module_t* module,
                                         loom_op_t* op) {
  if (!op || iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return false;
  }
  if (op->region_count != 0 || op->successor_count != 0 ||
      op->result_count != 1) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  const loom_trait_flags_t rejected =
      LOOM_TRAIT_READS_MEMORY | LOOM_TRAIT_WRITES_MEMORY |
      LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_UNKNOWN_EFFECTS |
      LOOM_TRAIT_UNIQUE_IDENTITY | LOOM_TRAIT_HINT | LOOM_TRAIT_CONVERGENT |
      LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_MEMORY_FENCE |
      LOOM_TRAIT_CONTEXTUAL | LOOM_TRAIT_TERMINATOR | LOOM_TRAIT_MODULE_SCOPE |
      LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_STORAGE_RELATION |
      LOOM_TRAIT_SYMBOL_DEFINE;
  if (iree_any_bit_set(traits, rejected)) {
    return false;
  }
  if (!iree_all_bits_set(traits,
                         LOOM_TRAIT_PURE | LOOM_TRAIT_SAFE_TO_SPECULATE)) {
    return false;
  }
  const loom_value_id_t result = loom_op_results(op)[0];
  const loom_type_t result_type =
      loom_module_value_type(module, result);
  if (!loom_type_is_vector(result_type) ||
      loom_scf_if_sink_type_has_refs(module, result_type)) {
    return false;
  }
  // Keep only operations whose vector operands preserve the result shape.
  // Reductions and broadcasts change the shape/category and stay outside.
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t operand = loom_op_const_operands(op)[i];
    const loom_type_t operand_type =
        loom_module_value_type(module, operand);
    if (!loom_type_is_vector(operand_type) ||
        !loom_type_shape_equals(operand_type, result_type)) {
      return false;
    }
  }
  // Result values moving through branches cannot carry element types that
  // have no register bit width.
  return true;
}

static loom_op_t* loom_scf_if_sink_find_in_ops(loom_op_t* const* ops,
                                               uint16_t count,
                                               const loom_op_t* op) {
  for (uint16_t i = 0; i < count; ++i) {
    if (ops[i] == op) {
      return ops[i];
    }
  }
  return NULL;
}

static bool loom_scf_if_sink_value_is_if_result(
    const loom_value_id_t* results, uint16_t result_count,
    loom_value_id_t value, uint16_t* out_index) {
  for (uint16_t i = 0; i < result_count; ++i) {
    if (results[i] == value) {
      if (out_index) {
        *out_index = i;
      }
      return true;
    }
  }
  return false;
}

static bool loom_scf_if_sink_value_is_op_result(loom_op_t* const* ops,
                                                uint16_t count,
                                                loom_value_id_t value) {
  for (uint16_t i = 0; i < count; ++i) {
    if (loom_op_results(ops[i])[0] == value) {
      return true;
    }
  }
  return false;
}

static uint64_t loom_scf_if_sink_vector_bits(const loom_module_t* module,
                                             loom_type_t type,
                                             bool* out_static) {
  *out_static = false;
  uint64_t element_count = 0;
  if (!loom_type_is_vector(type) ||
      !loom_type_static_element_count(type, &element_count)) {
    return 0;
  }
  const int32_t bitwidth = loom_scalar_type_bitwidth(
      loom_type_element_type(type));
  if (bitwidth <= 0) {
    *out_static = false;
    return 0;
  }
  if (element_count != 0 &&
      element_count > UINT64_MAX / (uint64_t)bitwidth) {
    return 0;
  }
  *out_static = true;
  return element_count * (uint64_t)bitwidth;
}

static bool loom_scf_if_sink_attrs_equal(const loom_op_t* lhs,
                                         const loom_op_t* rhs) {
  if (lhs->attribute_count != rhs->attribute_count ||
      lhs->instance_flags != rhs->instance_flags) {
    return false;
  }
  const loom_attribute_t* lhs_attrs = loom_op_const_attrs(lhs);
  const loom_attribute_t* rhs_attrs = loom_op_const_attrs(rhs);
  for (uint8_t i = 0; i < lhs->attribute_count; ++i) {
    if (!loom_attribute_equal(&lhs_attrs[i], &rhs_attrs[i])) {
      return false;
    }
  }
  return true;
}

// Checks whether |candidate| would CSE with an existing operation in one of
// the arm bodies after mapping if results to that arm's yielded values.
static bool loom_scf_if_sink_has_arm_match(
    const loom_module_t* module, loom_op_t* candidate,
    const loom_value_id_t* old_results, uint16_t old_result_count,
    const loom_value_id_t* then_values, const loom_value_id_t* else_values,
    const loom_block_t* then_block, const loom_block_t* else_block,
    loom_op_t* const* sink_ops, uint16_t sink_op_count) {
  for (uint16_t i = 0; i < candidate->operand_count; ++i) {
    const loom_value_id_t operand = loom_op_const_operands(candidate)[i];
    if (!loom_scf_if_sink_value_is_if_result(old_results, old_result_count,
                                             operand, NULL) &&
        loom_scf_if_sink_value_is_op_result(sink_ops, sink_op_count, operand)) {
      // Depends on an earlier sunk value; that earlier operation is checked
      // independently and the clone will share this chain.
      return false;
    }
  }
  const loom_block_t* blocks[2] = {then_block, else_block};
  const loom_value_id_t* arm_values[2] = {then_values, else_values};
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_results(candidate)[0]);
  for (uint8_t arm = 0; arm < 2; ++arm) {
    loom_op_t* arm_op = NULL;
    loom_block_for_each_op(blocks[arm], arm_op) {
      if (arm_op == blocks[arm]->last_op && loom_scf_yield_isa(arm_op)) {
        continue;
      }
      if (arm_op->kind != candidate->kind ||
          arm_op->operand_count != candidate->operand_count ||
          arm_op->result_count != 1 ||
          !loom_scf_if_sink_attrs_equal(candidate, arm_op)) {
        continue;
      }
      const loom_type_t arm_type =
          loom_module_value_type(module, loom_op_results(arm_op)[0]);
      if (!loom_type_equal(arm_type, result_type)) {
        continue;
      }
      bool operands_match = true;
      for (uint16_t i = 0; i < candidate->operand_count; ++i) {
        const loom_value_id_t operand = loom_op_const_operands(candidate)[i];
        uint16_t if_result_index = 0;
        loom_value_id_t expected = operand;
        if (loom_scf_if_sink_value_is_if_result(
                old_results, old_result_count, operand, &if_result_index)) {
          expected = arm_values[arm][if_result_index];
        }
        if (loom_op_const_operands(arm_op)[i] != expected) {
          operands_match = false;
          break;
        }
      }
      if (operands_match) {
        return true;
      }
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Rewrite
//===----------------------------------------------------------------------===//

typedef struct loom_scf_if_sink_result_plan_t {
  // Old if results in original order.
  loom_value_id_t old_results[LOOM_SCF_IF_SINK_MAX_RESULTS];
  // Yielded values from each arm.
  loom_value_id_t then_values[LOOM_SCF_IF_SINK_MAX_RESULTS];
  loom_value_id_t else_values[LOOM_SCF_IF_SINK_MAX_RESULTS];
  // True when the old result's uses are all sunk and the result is removed.
  bool drop_old[LOOM_SCF_IF_SINK_MAX_RESULTS];
  // Kept old results and their new result positions.
  uint16_t old_to_new[LOOM_SCF_IF_SINK_MAX_RESULTS];
  // Sunk ops in parent-block order.
  loom_op_t* ops[LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t op_count;
  // Boundary outputs that must be yielded from the new if.
  loom_value_id_t boundary_values[LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t boundary_op_index[LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t boundary_count;
  // Final result types of the rebuilt if.
  loom_type_t result_types[LOOM_SCF_IF_SINK_MAX_RESULTS +
                           LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t new_result_count;
  uint16_t kept_count;
} loom_scf_if_sink_result_plan_t;

static bool loom_scf_if_sink_op_less(const loom_op_t* lhs,
                                     const loom_op_t* rhs) {
  if (lhs->parent_block == rhs->parent_block) {
    return lhs->block_ordinal < rhs->block_ordinal;
  }
  return false;
}

static iree_status_t loom_scf_if_sink_collect_sink_set(
    const loom_module_t* module, loom_op_t* if_op,
    const loom_value_id_t* old_results, uint16_t old_result_count,
    loom_op_t** all_sink_ops, uint16_t all_sink_op_count,
    loom_scf_if_sink_result_plan_t* plan, bool* out_possible) {
  *out_possible = false;
  // Keep the closure in parent-block order so each producer precedes all of
  // its same-block consumers.
  for (uint16_t i = 1; i < all_sink_op_count; ++i) {
    loom_op_t* key = all_sink_ops[i];
    uint16_t j = i;
    while (j > 0 && loom_scf_if_sink_op_less(key, all_sink_ops[j - 1])) {
      all_sink_ops[j] = all_sink_ops[j - 1];
      --j;
    }
    all_sink_ops[j] = key;
  }
  uint16_t pruned_indices[LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t pruned_count = 0;
  for (uint16_t i = 0; i < all_sink_op_count; ++i) {
    loom_op_t* op = all_sink_ops[i];
    const loom_value_id_t* operands = loom_op_const_operands(op);
    bool depends_on_dropped = false;
    for (uint16_t j = 0; j < op->operand_count && !depends_on_dropped; ++j) {
      uint16_t old_index = 0;
      if (loom_scf_if_sink_value_is_if_result(
              old_results, old_result_count, operands[j], &old_index) &&
          plan->drop_old[old_index]) {
        depends_on_dropped = true;
        break;
      }
      for (uint16_t k = 0; k < pruned_count; ++k) {
        if (loom_op_results(all_sink_ops[pruned_indices[k]])[0] ==
            operands[j]) {
          depends_on_dropped = true;
          break;
        }
      }
    }
    if (depends_on_dropped) {
      pruned_indices[pruned_count++] = i;
    }
  }
  if (pruned_count == 0) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < pruned_count; ++i) {
    loom_op_t* op = all_sink_ops[pruned_indices[i]];
    if (op->parent_block != if_op->parent_block) {
      return iree_ok_status();
    }
    const loom_value_id_t result = loom_op_results(op)[0];
    const loom_value_t* result_value = loom_module_value(module, result);
    if (loom_value_has_attribute_uses(result_value) ||
        loom_module_value_has_type_uses(module, result)) {
      return iree_ok_status();
    }
    plan->ops[i] = op;
  }
  const uint16_t op_count = pruned_count;
  // Determine final boundary outputs now that the complete op set is known.
  uint16_t boundary_count = 0;
  for (uint16_t i = 0; i < op_count; ++i) {
    loom_op_t* op = plan->ops[i];
    const loom_value_id_t result = loom_op_results(op)[0];
    const loom_value_t* result_value = loom_module_value(module, result);
    bool external = false;
    const loom_use_t* uses = loom_value_uses(result_value);
    for (uint32_t u = 0; u < result_value->use_count; ++u) {
      loom_op_t* user_op = loom_use_user_op(uses[u]);
      if (!loom_scf_if_sink_find_in_ops(plan->ops, op_count, user_op)) {
        external = true;
        break;
      }
    }
    if (external) {
      if (boundary_count >= LOOM_SCF_IF_SINK_MAX_OPS) {
        return iree_ok_status();
      }
      plan->boundary_values[boundary_count] = result;
      plan->boundary_op_index[boundary_count] = i;
      ++boundary_count;
    }
  }
  if (boundary_count == 0) {
    return iree_ok_status();
  }
  plan->op_count = op_count;
  plan->boundary_count = boundary_count;
  *out_possible = true;
  return iree_ok_status();
}

static iree_status_t loom_scf_if_sink_try_rewrite(
    loom_rewriter_t* rewriter, const loom_availability_analysis_t* availability,
    iree_arena_allocator_t* remap_arena,
    loom_scf_if_sink_statistics_t* statistics, loom_op_t* if_op,
    bool* out_rewritten, loom_op_t** out_new_if) {
  *out_rewritten = false;
  *out_new_if = NULL;
  loom_module_t* module = rewriter->module;
  if (!loom_scf_if_isa(if_op) || if_op->result_count == 0 ||
      if_op->result_count > LOOM_SCF_IF_SINK_MAX_RESULTS ||
      if_op->tied_result_count != 0) {
    return iree_ok_status();
  }
  loom_region_t* then_region = loom_scf_if_then_region(if_op);
  loom_region_t* else_region = loom_scf_if_else_region(if_op);
  if (!then_region || !else_region ||
      then_region->block_count != 1 || else_region->block_count != 1) {
    return iree_ok_status();
  }
  loom_block_t* then_block = loom_region_entry_block(then_region);
  loom_block_t* else_block = loom_region_entry_block(else_region);
  loom_op_t* then_yield = then_block->last_op;
  loom_op_t* else_yield = else_block->last_op;
  if (!then_yield || !else_yield || !loom_scf_yield_isa(then_yield) ||
      !loom_scf_yield_isa(else_yield) ||
      then_yield->parent_op != if_op || else_yield->parent_op != if_op) {
    return iree_ok_status();
  }
  const uint16_t old_result_count = if_op->result_count;
  if (then_yield->operand_count != old_result_count ||
      else_yield->operand_count != old_result_count) {
    return iree_ok_status();
  }
  loom_value_id_t* old_results = loom_op_results(if_op);
  for (uint16_t i = 0; i < old_result_count; ++i) {
    if (old_results[i] == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    const loom_value_t* value = loom_module_value(module, old_results[i]);
    if (loom_value_has_attribute_uses(value) ||
        loom_module_value_has_type_uses(module, old_results[i])) {
      return iree_ok_status();
    }
    const loom_type_t type = loom_module_value_type(module, old_results[i]);
    if (loom_scf_if_sink_type_has_refs(module, type)) {
      return iree_ok_status();
    }
  }

  loom_scf_if_sink_result_plan_t plan;
  memset(&plan, 0, sizeof(plan));
  for (uint16_t i = 0; i < old_result_count; ++i) {
    plan.old_results[i] = old_results[i];
    plan.then_values[i] =
        loom_scf_yield_values(then_yield).values[i];
    plan.else_values[i] =
        loom_scf_yield_values(else_yield).values[i];
  }

  // Closure of same-block sinkable vector consumers reachable from if results.
  loom_op_t* all_sink_ops[LOOM_SCF_IF_SINK_MAX_OPS];
  uint16_t all_sink_op_count = 0;
  const loom_block_t* parent_block = if_op->parent_block;
  for (uint16_t r = 0; r < old_result_count; ++r) {
    const loom_value_t* value = loom_module_value(module, plan.old_results[r]);
    const loom_use_t* uses = loom_value_uses(value);
    for (uint32_t u = 0; u < value->use_count; ++u) {
      loom_op_t* user = loom_use_user_op(uses[u]);
      if (user->parent_block != parent_block ||
          !loom_scf_if_sink_op_can_sink(module, user)) {
        continue;
      }
      if (loom_scf_if_sink_find_in_ops(all_sink_ops, all_sink_op_count,
                                       user)) {
        continue;
      }
      if (all_sink_op_count >= LOOM_SCF_IF_SINK_MAX_OPS) {
        return iree_ok_status();
      }
      all_sink_ops[all_sink_op_count++] = user;
    }
  }
  if (all_sink_op_count == 0) {
    return iree_ok_status();
  }
  // Expand through same-block sinkable users until a fixed point.
  for (uint16_t cursor = 0; cursor < all_sink_op_count; ++cursor) {
    loom_op_t* op = all_sink_ops[cursor];
    const loom_value_id_t result = loom_op_results(op)[0];
    const loom_value_t* value = loom_module_value(module, result);
    if (loom_value_has_attribute_uses(value) ||
        loom_module_value_has_type_uses(module, result)) {
      return iree_ok_status();
    }
    const loom_use_t* uses = loom_value_uses(value);
    for (uint32_t u = 0; u < value->use_count; ++u) {
      loom_op_t* user = loom_use_user_op(uses[u]);
      if (user->parent_block != parent_block ||
          !loom_scf_if_sink_op_can_sink(module, user) ||
          loom_scf_if_sink_find_in_ops(all_sink_ops, all_sink_op_count,
                                       user)) {
        continue;
      }
      if (all_sink_op_count >= LOOM_SCF_IF_SINK_MAX_OPS) {
        return iree_ok_status();
      }
      all_sink_ops[all_sink_op_count++] = user;
    }
  }

  // Determine which old results have every use inside the candidate closure.
  uint16_t dropped_count = 0;
  for (uint16_t r = 0; r < old_result_count; ++r) {
    const loom_value_t* value = loom_module_value(module, plan.old_results[r]);
    if (value->use_count == 0) {
      continue;
    }
    bool all_uses_sink = true;
    const loom_use_t* uses = loom_value_uses(value);
    for (uint32_t u = 0; u < value->use_count; ++u) {
      loom_op_t* user = loom_use_user_op(uses[u]);
      if (!loom_scf_if_sink_find_in_ops(all_sink_ops, all_sink_op_count,
                                        user)) {
        all_uses_sink = false;
        break;
      }
    }
    if (all_uses_sink) {
      plan.drop_old[r] = true;
      ++dropped_count;
    }
  }
  if (dropped_count == 0) {
    return iree_ok_status();
  }

  bool possible = false;
  IREE_RETURN_IF_ERROR(loom_scf_if_sink_collect_sink_set(
      module, if_op, plan.old_results, old_result_count, all_sink_ops,
      all_sink_op_count, &plan, &possible));
  if (!possible || plan.op_count == 0) {
    return iree_ok_status();
  }
  // Verify every use of a dropped result belongs to the pruned op set.
  for (uint16_t r = 0; r < old_result_count; ++r) {
    if (!plan.drop_old[r]) {
      continue;
    }
    const loom_value_t* value = loom_module_value(module, plan.old_results[r]);
    const loom_use_t* uses = loom_value_uses(value);
    for (uint32_t u = 0; u < value->use_count; ++u) {
      loom_op_t* user = loom_use_user_op(uses[u]);
      if (!loom_scf_if_sink_find_in_ops(plan.ops, plan.op_count, user)) {
        return iree_ok_status();
      }
    }
  }

  // Cost check: new boundary outputs must be strictly narrower in register
  // bits than the wide if results they replace.
  uint64_t dropped_bits = 0;
  uint64_t boundary_bits = 0;
  for (uint16_t r = 0; r < old_result_count; ++r) {
    if (!plan.drop_old[r]) {
      continue;
    }
    const loom_type_t type =
        loom_module_value_type(module, plan.old_results[r]);
    bool is_static = false;
    const uint64_t bits =
        loom_scf_if_sink_vector_bits(module, type, &is_static);
    if (!is_static) {
      return iree_ok_status();
    }
    dropped_bits += bits;
  }
  for (uint16_t j = 0; j < plan.boundary_count; ++j) {
    const loom_type_t type =
        loom_module_value_type(module, plan.boundary_values[j]);
    if (!loom_type_is_vector(type)) {
      return iree_ok_status();
    }
    bool is_static = false;
    const uint64_t bits =
        loom_scf_if_sink_vector_bits(module, type, &is_static);
    if (!is_static) {
      return iree_ok_status();
    }
    boundary_bits += bits;
  }
  if (boundary_bits >= dropped_bits) {
    return iree_ok_status();
  }

  // Every operand must be either an if result, another sunk result, or a
  // value available at both arm yield points.
  for (uint16_t s = 0; s < plan.op_count; ++s) {
    loom_op_t* op = plan.ops[s];
    const loom_type_t result_type =
        loom_module_value_type(module, loom_op_results(op)[0]);
    bool type_available = false;
    IREE_RETURN_IF_ERROR(loom_availability_type_is_available_before_op(
        availability, NULL, then_yield, result_type, &type_available));
    if (!type_available) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_availability_type_is_available_before_op(
        availability, NULL, else_yield, result_type, &type_available));
    if (!type_available) {
      return iree_ok_status();
    }
    bool attrs_available = false;
    IREE_RETURN_IF_ERROR(loom_availability_op_attrs_are_available_before_op(
        availability, NULL, then_yield, op, &attrs_available));
    if (!attrs_available) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_availability_op_attrs_are_available_before_op(
        availability, NULL, else_yield, op, &attrs_available));
    if (!attrs_available) {
      return iree_ok_status();
    }
    const loom_value_id_t* operands = loom_op_const_operands(op);
    for (uint16_t j = 0; j < op->operand_count; ++j) {
      if (loom_scf_if_sink_value_is_if_result(
              plan.old_results, old_result_count, operands[j], NULL) ||
          loom_scf_if_sink_value_is_op_result(plan.ops, plan.op_count,
                                              operands[j])) {
        // Make sure the producer is not a later op in the sink order.
        if (!loom_scf_if_sink_value_is_if_result(
                plan.old_results, old_result_count, operands[j], NULL)) {
          bool found_earlier = false;
          for (uint16_t k = 0; k < s; ++k) {
            if (loom_op_results(plan.ops[k])[0] == operands[j]) {
              found_earlier = true;
              break;
            }
          }
          if (!found_earlier) {
            return iree_ok_status();
          }
        }
        continue;
      }
      bool available = loom_availability_value_is_available_before_op(
          availability, NULL, then_yield, operands[j]);
      if (!available) {
        return iree_ok_status();
      }
      available = loom_availability_value_is_available_before_op(
          availability, NULL, else_yield, operands[j]);
      if (!available) {
        return iree_ok_status();
      }
    }
  }

  // Require at least one cloned op to match existing arm-local work so the
  // transformation has a concrete CSE or folding opportunity.
  bool has_arm_match = false;
  for (uint16_t s = 0; s < plan.op_count && !has_arm_match; ++s) {
    has_arm_match = loom_scf_if_sink_has_arm_match(
        module, plan.ops[s], plan.old_results, old_result_count,
        plan.then_values, plan.else_values, then_block, else_block, plan.ops,
        plan.op_count);
  }
  if (!has_arm_match) {
    return iree_ok_status();
  }

  // Build the rebuilt result list: kept old results followed by boundary
  // outputs of the sunk chain.
  uint16_t kept_count = 0;
  for (uint16_t r = 0; r < old_result_count; ++r) {
    if (plan.drop_old[r]) {
      plan.old_to_new[r] = UINT16_MAX;
      continue;
    }
    plan.old_to_new[r] = kept_count;
    plan.result_types[kept_count++] =
        loom_module_value_type(module, plan.old_results[r]);
  }
  for (uint16_t j = 0; j < plan.boundary_count; ++j) {
    plan.result_types[kept_count + j] =
        loom_module_value_type(module, plan.boundary_values[j]);
  }
  plan.kept_count = kept_count;
  plan.new_result_count = (uint16_t)(kept_count + plan.boundary_count);

  // Allocate and install the replacement if before transferring regions so
  // summaries are published over the final region payload.
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, if_op);
  loom_op_t* new_if = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      builder, if_op->kind, if_op->operand_count, plan.new_result_count,
      if_op->region_count, /*tied_result_count=*/0, if_op->attribute_count,
      if_op->location, &new_if));
  new_if->instance_flags = if_op->instance_flags;
  new_if->traits = if_op->traits;
  new_if->intrinsic_read_spaces = if_op->intrinsic_read_spaces;
  new_if->intrinsic_write_spaces = if_op->intrinsic_write_spaces;
  new_if->flags |=
      if_op->flags & LOOM_OP_SOURCE_PRESENTATION_FLAG_MASK;
  if (if_op->operand_count != 0) {
    memcpy(loom_op_operands(new_if), loom_op_const_operands(if_op),
           (iree_host_size_t)if_op->operand_count * sizeof(loom_value_id_t));
  }
  if (if_op->attribute_count != 0) {
    memcpy(loom_op_attrs(new_if), loom_op_const_attrs(if_op),
           (iree_host_size_t)if_op->attribute_count *
               sizeof(loom_attribute_t));
  }
  IREE_RETURN_IF_ERROR(loom_builder_define_results(
      builder, plan.result_types, plan.new_result_count,
      loom_op_results(new_if)));
  loom_op_transfer_regions(if_op, new_if);
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, new_if));
  loom_value_id_t* new_results = loom_op_results(new_if);

  // Preserve kept result names.
  for (uint16_t r = 0; r < old_result_count; ++r) {
    if (!plan.drop_old[r]) {
      IREE_RETURN_IF_ERROR(loom_rewriter_move_value_name(
          rewriter, plan.old_results[r], new_results[plan.old_to_new[r]]));
    }
  }
  for (uint16_t j = 0; j < plan.boundary_count; ++j) {
    IREE_RETURN_IF_ERROR(loom_rewriter_move_value_name(
        rewriter, plan.boundary_values[j],
        new_results[kept_count + j]));
  }

  // Clone the sunk chain into both arms and replace yields with the rebuilt
  // result list.
  loom_op_t* arm_yields[2] = {then_yield, else_yield};
  const loom_value_id_t* arm_yield_values[2] = {plan.then_values,
                                                plan.else_values};
  loom_value_id_t arm_boundary_values[2][LOOM_SCF_IF_SINK_MAX_OPS];
  memset(arm_boundary_values, 0, sizeof(arm_boundary_values));
  for (uint8_t arm = 0; arm < 2; ++arm) {
    iree_arena_reset(remap_arena);
    loom_ir_remap_t remap;
    IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
        module, module, remap_arena,
        &(loom_ir_remap_options_t){.allow_unmapped_values = true}, &remap));
    for (uint16_t r = 0; r < old_result_count; ++r) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
          &remap, plan.old_results[r], arm_yield_values[arm][r]));
    }
    uint16_t boundary_cursor = 0;
    for (uint16_t s = 0; s < plan.op_count; ++s) {
      loom_op_t* source_op = plan.ops[s];
      loom_builder_set_before(builder, arm_yields[arm]);
      loom_op_t* cloned_op = NULL;
      IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, source_op, &remap,
                                            &cloned_op));
      const loom_value_id_t cloned_result = loom_op_results(cloned_op)[0];
      const loom_value_id_t source_result = loom_op_results(source_op)[0];
      IREE_RETURN_IF_ERROR(
          loom_rewriter_clear_value_name(rewriter, cloned_result));
      IREE_RETURN_IF_ERROR(loom_rewriter_try_set_derived_value_name(
          rewriter, source_result, cloned_result, IREE_SV("sink")));
      if (boundary_cursor < plan.boundary_count &&
          plan.boundary_op_index[boundary_cursor] == s) {
        arm_boundary_values[arm][boundary_cursor] = cloned_result;
        ++boundary_cursor;
      }
    }
    loom_value_id_t new_yield_values[LOOM_SCF_IF_SINK_MAX_RESULTS +
                                     LOOM_SCF_IF_SINK_MAX_OPS];
    uint16_t value_count = 0;
    for (uint16_t r = 0; r < old_result_count; ++r) {
      if (!plan.drop_old[r]) {
        new_yield_values[value_count++] = arm_yield_values[arm][r];
      }
    }
    for (uint16_t j = 0; j < plan.boundary_count; ++j) {
      new_yield_values[value_count++] = arm_boundary_values[arm][j];
    }
    if (value_count != plan.new_result_count) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "scf-if-sink result count mismatch");
    }
    loom_builder_set_before(builder, arm_yields[arm]);
    loom_op_t* new_yield = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_yield_build(
        builder, new_yield_values, value_count, arm_yields[arm]->location,
        &new_yield));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, arm_yields[arm]));
  }

  // Point external users at the new results, then erase the old chain and if.
  for (uint16_t j = 0; j < plan.boundary_count; ++j) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, plan.boundary_values[j], new_results[kept_count + j]));
  }
  for (uint16_t r = 0; r < old_result_count; ++r) {
    if (!plan.drop_old[r]) {
      IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
          rewriter, plan.old_results[r],
          new_results[plan.old_to_new[r]]));
    }
  }
  for (uint16_t i = plan.op_count; i > 0; --i) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, plan.ops[i - 1]));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, if_op));

  ++statistics->ifs_rewritten;
  statistics->results_dropped += dropped_count;
  statistics->vector_ops_sunk += plan.op_count;
  *out_rewritten = true;
  *out_new_if = new_if;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Pass entry
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_if_sink_process_block(
    loom_rewriter_t* rewriter, const loom_availability_analysis_t* availability,
    iree_arena_allocator_t* stack_arena, iree_arena_allocator_t* remap_arena,
    loom_scf_if_sink_statistics_t* statistics,
    loom_scf_if_sink_region_stack_t* region_stack, loom_block_t* block,
    bool* changed) {
  loom_op_t* op = block->first_op;
  while (op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      op = op->next_op;
      continue;
    }
    for (uint8_t i = 0; i < op->region_count; ++i) {
      loom_region_t* region = loom_op_regions(op)[i];
      if (region) {
        IREE_RETURN_IF_ERROR(loom_scf_if_sink_region_stack_push(
            stack_arena, region_stack, region));
      }
    }
    loom_op_t* next_op = op->next_op;
    if (loom_scf_if_isa(op)) {
      bool rewritten = false;
      loom_op_t* new_if = NULL;
      IREE_RETURN_IF_ERROR(loom_scf_if_sink_try_rewrite(
          rewriter, availability, remap_arena, statistics, op, &rewritten,
          &new_if));
      if (rewritten) {
        *changed = true;
        op = new_if ? new_if->next_op : NULL;
        continue;
      }
    }
    op = next_op;
  }
  return iree_ok_status();
}

iree_status_t loom_scf_if_sink_run(loom_pass_t* pass, loom_module_t* module,
                                   loom_func_like_t function) {
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }
  iree_arena_allocator_t arena;
  iree_arena_initialize(pass->arena->block_pool, &arena);
  iree_arena_allocator_t remap_arena;
  iree_arena_initialize(pass->arena->block_pool, &remap_arena);
  loom_availability_analysis_t availability;
  iree_status_t status = loom_availability_analysis_initialize_region(
      module, body, &arena, &availability);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, &arena);
  loom_scf_if_sink_region_stack_t region_stack = {0};
  bool changed = false;
  if (iree_status_is_ok(status)) {
    status = loom_scf_if_sink_region_stack_push(&arena, &region_stack, body);
  }
  while (iree_status_is_ok(status) && region_stack.count != 0) {
    loom_region_t* region = region_stack.regions[--region_stack.count];
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      status = loom_scf_if_sink_process_block(
          &rewriter, &availability, &arena, &remap_arena,
          loom_scf_if_sink_statistics(pass), &region_stack, block, &changed);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  iree_arena_deinitialize(&remap_arena);
  iree_arena_deinitialize(&arena);
  if (changed) {
    if (pass->value_facts) {
      loom_pass_value_fact_owner_invalidate(pass->value_facts);
    }
    loom_pass_mark_changed(pass);
  }
  return status;
}
