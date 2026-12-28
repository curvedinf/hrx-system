// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/memory_coalescing.h"

#include "loom/analysis/symbolic_expr_proof.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/util/fact_table.h"

// Source coalescing bounds one combined access to a 128-bit footprint. Wider
// authored vectors remain available; this pass only builds compact packets
// from scalar source accesses.
#define LOOM_VIEW_MEMORY_COALESCE_MAX_LANES 16

typedef struct loom_view_memory_coalescing_axis_index_t {
  // Static logical index on this axis when value_id is invalid.
  int64_t static_index;
  // Dynamic logical index value on this axis, or invalid for static axes.
  loom_value_id_t value_id;
} loom_view_memory_coalescing_axis_index_t;

static bool loom_view_memory_coalescing_cache_policy_matches(
    const loom_module_t* module, const loom_op_t* op,
    const loom_vector_memory_cache_policy_t* expected_policy) {
  loom_vector_memory_cache_policy_t policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(module, op, &policy)) {
    return false;
  }
  return policy.build_flags == expected_policy->build_flags &&
         policy.cache_scope == expected_policy->cache_scope &&
         policy.cache_temporal == expected_policy->cache_temporal;
}

static bool loom_view_memory_coalescing_memory_flags_allowed(
    loom_memory_access_flags_t memory_flags) {
  return !iree_any_bit_set(memory_flags,
                           ~(LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS |
                             LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT));
}

// Pure value operations between adjacent accesses do not observe memory or
// have side effects, so a combined access may cross them without changing
// program semantics. Result-producing scf.if selections whose regions contain
// only such transparent operations compute pure values as well; allow local
// coalescing to cross those selects. Hints, loops, and any effectful operation
// or region stop the run conservatively.
static bool loom_view_memory_coalescing_op_is_transparent_impl(
    const loom_module_t* module, const loom_op_t* op, uint32_t depth);

static bool loom_view_memory_coalescing_region_is_transparent(
    const loom_module_t* module, const loom_region_t* region, uint32_t depth) {
  if (!region || region->block_count != 1) {
    return false;
  }
  const loom_block_t* block = loom_region_const_entry_block(region);
  if (!block || block->arg_count != 0 ||
      region->read_effect_count != 0 || region->write_effect_count != 0 ||
      region->convergent_effect_count != 0 ||
      region->observable_effect_count != 0 ||
      region->resource_identity_count != 0 || region->memory_access_count != 0 ||
      region->hint_source_count != 0 ||
      region->read_ordering_source_count != 0) {
    return false;
  }
  const loom_op_t* cursor = block->first_op;
  while (cursor && cursor->next_op != NULL) {
    if (iree_any_bit_set(cursor->flags, LOOM_OP_FLAG_DEAD) ||
        !loom_view_memory_coalescing_op_is_transparent_impl(module, cursor,
                                                            depth)) {
      return false;
    }
    cursor = cursor->next_op;
  }
  return cursor != NULL && loom_scf_yield_isa(cursor);
}

static bool loom_view_memory_coalescing_op_is_transparent_impl(
    const loom_module_t* module, const loom_op_t* op, uint32_t depth) {
  if (!op || op->successor_count != 0 ||
      iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (iree_any_bit_set(
          traits,
          LOOM_TRAIT_READS_MEMORY | LOOM_TRAIT_WRITES_MEMORY |
              LOOM_TRAIT_UNKNOWN_EFFECTS | LOOM_TRAIT_NON_DETERMINISTIC |
              LOOM_TRAIT_MEMORY_FENCE | LOOM_TRAIT_CONVERGENT |
              LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_UNIQUE_IDENTITY |
              LOOM_TRAIT_TERMINATOR | LOOM_TRAIT_HINT |
              LOOM_TRAIT_CONTEXTUAL)) {
    return false;
  }
  if (op->region_count == 0) {
    return iree_any_bit_set(traits, LOOM_TRAIT_PURE |
                                        LOOM_TRAIT_FACT_IDENTITY |
                                        LOOM_TRAIT_VALUE_ALIAS);
  }
  if (depth >= 4 || !loom_scf_if_isa(op) || op->result_count == 0 ||
      op->tied_result_count != 0) {
    return false;
  }
  for (uint8_t region_index = 0; region_index < op->region_count;
       ++region_index) {
    const loom_region_t* region = loom_op_regions(op)[region_index];
    if (region == NULL) {
      continue;
    }
    if (!loom_view_memory_coalescing_region_is_transparent(module, region,
                                                           depth + 1)) {
      return false;
    }
  }
  return true;
}

static bool loom_view_memory_coalescing_op_is_transparent(
    const loom_module_t* module, const loom_op_t* op) {
  return loom_view_memory_coalescing_op_is_transparent_impl(module, op, 0);
}

static bool loom_view_memory_coalescing_same_view_reads_disjoint(
    const loom_module_t* module, loom_symbolic_expr_context_t* expression_context,
    const loom_op_t* current, const loom_op_t* other) {
  if (!expression_context || !loom_view_load_isa(current) ||
      !loom_view_load_isa(other) ||
      loom_view_load_view(current) != loom_view_load_view(other)) {
    return false;
  }
  const loom_value_slice_t current_indices = loom_view_load_indices(current);
  const loom_value_slice_t other_indices = loom_view_load_indices(other);
  const loom_attribute_t current_static = loom_view_load_static_indices(current);
  const loom_attribute_t other_static = loom_view_load_static_indices(other);
  const uint8_t rank =
      loom_type_rank(loom_module_value_type(module, loom_view_load_view(current)));
  uint16_t current_dynamic = 0;
  uint16_t other_dynamic = 0;
  for (uint8_t axis = 0; axis < rank; ++axis) {
    const int64_t current_literal = current_static.i64_array[axis];
    const int64_t other_literal = other_static.i64_array[axis];
    if (current_literal != INT64_MIN && other_literal != INT64_MIN) {
      if (current_literal != other_literal) {
        return true;
      }
      continue;
    }
    if (current_literal != INT64_MIN || other_literal != INT64_MIN) {
      continue;
    }
    if (current_dynamic >= current_indices.count ||
        other_dynamic >= other_indices.count) {
      return false;
    }
    loom_symbolic_proof_result_t proof = LOOM_SYMBOLIC_PROOF_UNKNOWN;
    if (!iree_status_is_ok(loom_symbolic_expr_prove_value_relation(
            expression_context, LOOM_SYMBOLIC_INTEGER_RELATION_NE,
            current_indices.values[current_dynamic++],
            other_indices.values[other_dynamic++], &proof))) {
      return false;
    }
    if (proof == LOOM_SYMBOLIC_PROOF_TRUE) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_view_memory_coalescing_indices_adjacent(
    loom_symbolic_expr_context_t* expression_context,
    loom_attribute_t left_static_indices, loom_value_slice_t left_indices,
    loom_attribute_t right_static_indices, loom_value_slice_t right_indices,
    uint8_t view_rank, bool* out_adjacent);

// Ordinary reads can be reordered even if their views alias. Cross only
// a small number of other streams to bound both the search and the new live
// ranges. Keep this permission local to loads. Stores require disjointness.
static bool loom_view_memory_coalescing_can_cross_read(
    const loom_module_t* module, loom_symbolic_expr_context_t* expression_context,
    const loom_op_t* op, loom_value_id_t view, const loom_op_t* current_load,
    uint32_t* remaining_reads) {
  if (loom_view_memory_coalescing_op_is_transparent(module, op)) {
    return true;
  }
  if (!*remaining_reads || iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return false;
  }
  if (loom_view_load_isa(op)) {
    if (loom_view_load_view(op) == view ||
        !loom_view_memory_coalescing_memory_flags_allowed(
            loom_view_load_memory_flags(op))) {
      return false;
    }
  } else if (loom_vector_load_isa(op)) {
    if (loom_vector_load_view(op) == view ||
        !loom_view_memory_coalescing_memory_flags_allowed(
            loom_vector_load_memory_flags(op))) {
      return false;
    }
  } else {
    return false;
  }
  --*remaining_reads;
  return true;
}

// A same-view read can be crossed only when it is not part of the adjacent
// run and its full multidimensional index differs from the current load.
static bool loom_view_memory_coalescing_can_cross_same_view_read(
    const loom_module_t* module, loom_symbolic_expr_context_t* expression_context,
    const loom_op_t* op, loom_value_id_t view, const loom_op_t* current_load,
    uint32_t* remaining_reads) {
  if (!*remaining_reads || !loom_view_load_isa(op) ||
      loom_view_load_view(op) != view ||
      !loom_view_memory_coalescing_memory_flags_allowed(
          loom_view_load_memory_flags(op))) {
    return false;
  }
  bool adjacent = false;
  if (!iree_status_is_ok(loom_view_memory_coalescing_indices_adjacent(
          expression_context, loom_view_load_static_indices(current_load),
          loom_view_load_indices(current_load),
          loom_view_load_static_indices(op), loom_view_load_indices(op),
          loom_type_rank(loom_module_value_type(module, view)), &adjacent)) ||
      adjacent) {
    return false;
  }
  if (!iree_status_is_ok(loom_view_memory_coalescing_indices_adjacent(
          expression_context, loom_view_load_static_indices(op),
          loom_view_load_indices(op),
          loom_view_load_static_indices(current_load),
          loom_view_load_indices(current_load),
          loom_type_rank(loom_module_value_type(module, view)), &adjacent)) ||
      adjacent) {
    return false;
  }
  if (!loom_view_memory_coalescing_same_view_reads_disjoint(
          module, expression_context, current_load, op)) {
    return false;
  }
  --*remaining_reads;
  return true;
}

// Returns true when the innermost coordinate of |load| is a literal index.
// Crossing pure operations for a dynamic innermost coordinate can produce a
// vector access whose runtime bound is not implied by the individual scalar
// loads (for example loop-unrolled lanes with separate assumptions); keep such
// combinations on the immediately-adjacent path.
static bool loom_view_memory_coalescing_load_last_axis_is_static(
    const loom_op_t* load_op, uint8_t view_rank) {
  const loom_attribute_t static_indices =
      loom_view_load_static_indices(load_op);
  return static_indices.i64_array != NULL &&
         static_indices.i64_array[view_rank - 1] != INT64_MIN;
}

// Returns the innermost coordinate if it carries an explicit assumption.
static loom_value_id_t loom_view_memory_coalescing_assumed_origin(
    const loom_rewriter_t* rewriter, const loom_op_t* op, uint8_t view_rank) {
  const bool load = loom_view_load_isa(op);
  const loom_attribute_t indices = load ? loom_view_load_static_indices(op)
                                        : loom_view_store_static_indices(op);
  if (indices.i64_array[view_rank - 1] != INT64_MIN) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_value_slice_t dynamic_indices =
      load ? loom_view_load_indices(op) : loom_view_store_indices(op);
  const loom_value_id_t origin =
      dynamic_indices.values[dynamic_indices.count - 1];
  const loom_op_t* def = loom_rewriter_value_defining_op(rewriter, origin);
  return def && loom_index_assume_isa(def) ? origin : LOOM_VALUE_ID_INVALID;
}

// A complete-group branch guards the whole vector even if the individual
// lane refinements disappear. Match its unsigned end <= extent test only
// on the true path. An in-bounds nonnegative index plus a packet width
// cannot wrap the unsigned carrier, even at the signed index limit.
static bool loom_view_memory_coalescing_has_group_bound(
    const loom_rewriter_t* rewriter, const loom_op_t* first,
    loom_value_id_t origin, loom_value_id_t extent, uint32_t lanes) {
  loom_op_t* branch = first->parent_op;
  if (!branch || !loom_scf_if_isa(branch) ||
      first->parent_block !=
          loom_region_entry_block(loom_scf_if_then_region(branch)) ||
      extent == LOOM_VALUE_ID_INVALID ||
      loom_type_element_type(loom_module_value_type(
          rewriter->module, origin)) != LOOM_SCALAR_TYPE_INDEX ||
      loom_rewriter_value_facts(rewriter, origin).range_lo < 0) {
    return false;
  }
  const loom_op_t* cmp =
      loom_rewriter_value_defining_op(rewriter, loom_scf_if_condition(branch));
  if (!cmp || !loom_index_cmp_isa(cmp) ||
      loom_index_cmp_predicate(cmp) != LOOM_INDEX_CMP_PREDICATE_ULE ||
      loom_index_cmp_rhs(cmp) != extent) {
    return false;
  }
  const loom_op_t* end =
      loom_rewriter_value_defining_op(rewriter, loom_index_cmp_lhs(cmp));
  if (!end || !loom_index_add_isa(end) ||
      !loom_rewriter_values_equal(rewriter, loom_index_add_lhs(end), origin)) {
    return false;
  }
  int64_t width = 0;
  return loom_value_facts_as_exact_i64(
             loom_rewriter_value_facts(rewriter, loom_index_add_rhs(end)),
             &width) &&
         width == lanes;
}

// A vector access retains only the first lane's index. When both ends
// have separate assumptions, keep the scalar accesses unless the first
// index already proves the full vector fits.
static bool loom_view_memory_coalescing_needs_last_bound(
    const loom_rewriter_t* rewriter, loom_type_t view_type,
    const loom_op_t* first, const loom_op_t* last, uint32_t lanes) {
  const uint8_t rank = loom_type_rank(view_type);
  const loom_value_id_t origin =
      loom_view_memory_coalescing_assumed_origin(rewriter, first, rank);
  if (origin == LOOM_VALUE_ID_INVALID ||
      loom_view_memory_coalescing_assumed_origin(rewriter, last, rank) ==
          LOOM_VALUE_ID_INVALID) {
    return false;
  }
  if (!rewriter->fact_table) {
    return true;
  }
  if (loom_type_dim_is_dynamic_at(view_type, rank - 1)) {
    return !loom_view_memory_coalescing_has_group_bound(
        rewriter, first, origin, loom_type_dim_value_id_at(view_type, rank - 1),
        lanes);
  }
  const loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, origin);
  const int64_t extent = loom_type_dim_static_size_at(view_type, rank - 1);
  return facts.range_hi > extent - (int64_t)lanes;
}

static bool loom_view_memory_coalescing_lanes_for_type(
    loom_type_t scalar_type, uint32_t* out_max_lanes) {
  *out_max_lanes = 0;
  if (!loom_type_is_scalar(scalar_type)) {
    return false;
  }
  const loom_scalar_type_t element_type =
      loom_type_element_type(scalar_type);
  if (!loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element_type)) {
    return false;
  }
  const int32_t bit_count = loom_scalar_type_bitwidth(element_type);
  if (bit_count == 8) {
    *out_max_lanes = 16;
  } else if (bit_count == 16) {
    *out_max_lanes = 8;
  } else if (bit_count == 32) {
    *out_max_lanes = 4;
  } else if (bit_count == 64) {
    *out_max_lanes = 2;
  }
  return *out_max_lanes > 0;
}

static void loom_view_memory_coalescing_axis_indices(
    loom_attribute_t static_indices, loom_value_slice_t dynamic_indices,
    uint8_t view_rank, loom_view_memory_coalescing_axis_index_t* out_indices) {
  uint16_t dynamic_index_ordinal = 0;
  for (uint8_t axis = 0; axis < view_rank; ++axis) {
    int64_t static_index = static_indices.i64_array[axis];
    if (static_index != INT64_MIN) {
      out_indices[axis] = (loom_view_memory_coalescing_axis_index_t){
          .static_index = static_index,
          .value_id = LOOM_VALUE_ID_INVALID,
      };
      continue;
    }
    out_indices[axis] = (loom_view_memory_coalescing_axis_index_t){
        .static_index = 0,
        .value_id = dynamic_indices.values[dynamic_index_ordinal++],
    };
  }
}

static iree_status_t loom_view_memory_coalescing_axis_index_difference(
    loom_symbolic_expr_context_t* expression_context,
    const loom_view_memory_coalescing_axis_index_t* left,
    const loom_view_memory_coalescing_axis_index_t* right,
    int64_t* out_difference, bool* out_exact) {
  *out_difference = 0;
  *out_exact = false;
  if (left->value_id == LOOM_VALUE_ID_INVALID &&
      right->value_id == LOOM_VALUE_ID_INVALID) {
    if (!iree_checked_sub_i64(left->static_index, right->static_index,
                              out_difference)) {
      return iree_ok_status();
    }
    *out_exact = true;
    return iree_ok_status();
  }

  loom_symbolic_expr_t left_expression = {0};
  if (left->value_id == LOOM_VALUE_ID_INVALID) {
    loom_symbolic_expr_constant(left->static_index, &left_expression);
  } else {
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
        expression_context, left->value_id, &left_expression));
  }

  loom_symbolic_expr_t right_expression = {0};
  if (right->value_id == LOOM_VALUE_ID_INVALID) {
    loom_symbolic_expr_constant(right->static_index, &right_expression);
  } else {
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
        expression_context, right->value_id, &right_expression));
  }

  loom_symbolic_expr_t difference = {0};
  IREE_RETURN_IF_ERROR(loom_symbolic_expr_sub(
      expression_context, &left_expression, &right_expression, &difference));
  if (!loom_symbolic_expr_is_constant(&difference)) {
    return iree_ok_status();
  }
  *out_difference = difference.constant;
  *out_exact = true;
  return iree_ok_status();
}

static bool loom_view_memory_coalescing_offset_constant_mod_2_64(
    const loom_module_t* module, loom_value_id_t value_id,
    uint64_t* out_value) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (value == NULL || loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* op = loom_value_def_op(value);
  if (op == NULL || !loom_index_constant_isa(op)) {
    return false;
  }
  const loom_attribute_t attr = loom_index_constant_value(op);
  if (attr.kind != LOOM_ATTR_I64) {
    return false;
  }
  *out_value = (uint64_t)loom_attr_as_i64(attr);
  return true;
}

// Computes |right_offset - left_offset| modulo 2^64 across offset-arithmetic
// additions. Offset addition wraps in its unsigned carrier, so the modular
// difference is sufficient to prove two small view spans disjoint.
static bool loom_view_memory_coalescing_offset_difference_mod_2_64(
    const loom_module_t* module, loom_value_id_t right_value,
    loom_value_id_t left_value, uint32_t depth, uint64_t* out_difference) {
  *out_difference = 0;
  if (right_value == left_value) {
    return true;
  }
  uint64_t right_constant = 0;
  uint64_t left_constant = 0;
  const bool right_is_constant =
      loom_view_memory_coalescing_offset_constant_mod_2_64(
          module, right_value, &right_constant);
  const bool left_is_constant =
      loom_view_memory_coalescing_offset_constant_mod_2_64(
          module, left_value, &left_constant);
  if (right_is_constant && left_is_constant) {
    *out_difference = right_constant - left_constant;
    return true;
  }
  if (depth >= 8) {
    return false;
  }
  const loom_value_t* right = loom_module_value(module, right_value);
  const loom_value_t* left = loom_module_value(module, left_value);
  if (right != NULL && !loom_value_is_block_arg(right)) {
    const loom_op_t* right_def = loom_value_def_op(right);
    if (right_def != NULL && loom_index_add_isa(right_def)) {
      const loom_value_id_t lhs = loom_index_add_lhs(right_def);
      const loom_value_id_t rhs = loom_index_add_rhs(right_def);
      uint64_t constant = 0;
      if (loom_view_memory_coalescing_offset_constant_mod_2_64(module, lhs,
                                                              &constant)) {
        uint64_t inner = 0;
        if (loom_view_memory_coalescing_offset_difference_mod_2_64(
                module, rhs, left_value, depth + 1, &inner)) {
          *out_difference = inner + constant;
          return true;
        }
      }
      if (loom_view_memory_coalescing_offset_constant_mod_2_64(module, rhs,
                                                              &constant)) {
        uint64_t inner = 0;
        if (loom_view_memory_coalescing_offset_difference_mod_2_64(
                module, lhs, left_value, depth + 1, &inner)) {
          *out_difference = inner + constant;
          return true;
        }
      }
    }
  }
  if (left != NULL && !loom_value_is_block_arg(left)) {
    const loom_op_t* left_def = loom_value_def_op(left);
    if (left_def != NULL && loom_index_add_isa(left_def)) {
      const loom_value_id_t lhs = loom_index_add_lhs(left_def);
      const loom_value_id_t rhs = loom_index_add_rhs(left_def);
      uint64_t constant = 0;
      if (loom_view_memory_coalescing_offset_constant_mod_2_64(module, lhs,
                                                              &constant)) {
        uint64_t inner = 0;
        if (loom_view_memory_coalescing_offset_difference_mod_2_64(
                module, right_value, rhs, depth + 1, &inner)) {
          *out_difference = inner - constant;
          return true;
        }
      }
      if (loom_view_memory_coalescing_offset_constant_mod_2_64(module, rhs,
                                                              &constant)) {
        uint64_t inner = 0;
        if (loom_view_memory_coalescing_offset_difference_mod_2_64(
                module, right_value, lhs, depth + 1, &inner)) {
          *out_difference = inner - constant;
          return true;
        }
      }
    }
  }
  return false;
}

static iree_status_t loom_view_memory_coalescing_store_view_disjoint(
    const loom_module_t* module,
    loom_symbolic_expr_context_t* expression_context,
    loom_value_id_t left_view, loom_value_id_t right_view,
    bool* out_disjoint) {
  *out_disjoint = false;
  if (left_view == right_view || expression_context == NULL) {
    return iree_ok_status();
  }
  const loom_value_t* left_value = loom_module_value(module, left_view);
  const loom_value_t* right_value = loom_module_value(module, right_view);
  if (left_value == NULL || right_value == NULL ||
      loom_value_is_block_arg(left_value) ||
      loom_value_is_block_arg(right_value)) {
    return iree_ok_status();
  }
  const loom_op_t* left_def = loom_value_def_op(left_value);
  const loom_op_t* right_def = loom_value_def_op(right_value);
  if (left_def == NULL || right_def == NULL ||
      !loom_buffer_view_isa(left_def) || !loom_buffer_view_isa(right_def)) {
    return iree_ok_status();
  }
  if (loom_buffer_view_buffer(left_def) != loom_buffer_view_buffer(right_def)) {
    return iree_ok_status();
  }
  int64_t left_span_bytes = 0;
  int64_t right_span_bytes = 0;
  const loom_type_t left_type = left_value->type;
  const loom_type_t right_type = right_value->type;
  if (!loom_type_is_view(left_type) || loom_type_rank(left_type) != 1 ||
      loom_type_has_encoding(left_type) ||
      loom_type_has_reference_element(left_type) ||
      !loom_type_is_view(right_type) || loom_type_rank(right_type) != 1 ||
      loom_type_has_encoding(right_type) ||
      loom_type_has_reference_element(right_type) ||
      loom_type_dim_is_dynamic_at(left_type, 0) ||
      loom_type_dim_is_dynamic_at(right_type, 0)) {
    return iree_ok_status();
  }
  const int64_t left_lanes = loom_type_dim_static_size_at(left_type, 0);
  const int64_t right_lanes = loom_type_dim_static_size_at(right_type, 0);
  const int32_t left_bits =
      loom_scalar_type_bitwidth(loom_type_element_type(left_type));
  const int32_t right_bits =
      loom_scalar_type_bitwidth(loom_type_element_type(right_type));
  if (left_lanes <= 0 || right_lanes <= 0 || left_bits <= 0 ||
      right_bits <= 0 || (left_bits % 8) != 0 || (right_bits % 8) != 0) {
    return iree_ok_status();
  }
  if (!iree_checked_mul_i64(left_lanes, left_bits / 8,
                            &left_span_bytes) ||
      !iree_checked_mul_i64(right_lanes, right_bits / 8,
                            &right_span_bytes)) {
    return iree_ok_status();
  }
  const loom_value_id_t left_offset = loom_buffer_view_byte_offset(left_def);
  const loom_value_id_t right_offset = loom_buffer_view_byte_offset(right_def);
  loom_symbolic_expr_t left_expression = {0};
  loom_symbolic_expr_t right_expression = {0};
  iree_status_t status = loom_symbolic_expr_from_value(
      expression_context, left_offset, &left_expression);
  if (!iree_status_is_ok(status)) return status;
  status = loom_symbolic_expr_from_value(expression_context, right_offset,
                                         &right_expression);
  if (!iree_status_is_ok(status)) return status;
  loom_symbolic_expr_t difference = {0};
  const iree_status_t sub_status = loom_symbolic_expr_sub(
      expression_context, &right_expression, &left_expression, &difference);
  if (!iree_status_is_ok(sub_status)) {
    return sub_status;
  }
  uint64_t modular_difference = 0;
  bool has_modular_difference = false;
  if (loom_symbolic_expr_is_constant(&difference)) {
    modular_difference = (uint64_t)difference.constant;
    has_modular_difference = true;
  } else {
    has_modular_difference =
        loom_view_memory_coalescing_offset_difference_mod_2_64(
            module, right_offset, left_offset, 0, &modular_difference);
  }
  if (!has_modular_difference) {
    return iree_ok_status();
  }
  // Each access stays inside its view span. Two small spans are disjoint on
  // the 2^64 offset ring when the right base starts at or after the end of
  // the left span and its own end stays inside one wrap period.
  const uint64_t left_span = (uint64_t)left_span_bytes;
  const uint64_t right_span = (uint64_t)right_span_bytes;
  const uint64_t max_start = UINT64_C(0) - right_span;
  *out_disjoint = modular_difference >= left_span &&
                  modular_difference <= max_start;
  return iree_ok_status();
}

static iree_status_t loom_view_memory_coalescing_indices_adjacent(
    loom_symbolic_expr_context_t* expression_context,
    loom_attribute_t left_static_indices, loom_value_slice_t left_indices,
    loom_attribute_t right_static_indices, loom_value_slice_t right_indices,
    uint8_t view_rank, bool* out_adjacent) {
  *out_adjacent = false;
  loom_view_memory_coalescing_axis_index_t left_axis_indices[LOOM_TYPE_MAX_RANK];
  loom_view_memory_coalescing_axis_index_t
      right_axis_indices[LOOM_TYPE_MAX_RANK];
  loom_view_memory_coalescing_axis_indices(left_static_indices, left_indices,
                                           view_rank, left_axis_indices);
  loom_view_memory_coalescing_axis_indices(right_static_indices, right_indices,
                                           view_rank, right_axis_indices);
  for (uint8_t axis = 0; axis < view_rank; ++axis) {
    int64_t difference = 0;
    bool exact = false;
    IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_axis_index_difference(
        expression_context, &right_axis_indices[axis], &left_axis_indices[axis],
        &difference, &exact));
    if (!exact) {
      return iree_ok_status();
    }
    const int64_t expected_difference = axis == view_rank - 1 ? 1 : 0;
    if (difference != expected_difference) {
      return iree_ok_status();
    }
  }
  *out_adjacent = true;
  return iree_ok_status();
}

iree_status_t loom_view_load_coalescing_rewrite(
    loom_rewriter_t* rewriter, loom_symbolic_expr_context_t* expression_context,
    loom_op_t* op, bool* out_changed) {
  *out_changed = false;
  if (!loom_view_load_isa(op)) {
    return iree_ok_status();
  }
  const loom_memory_access_flags_t memory_flags =
      loom_view_load_memory_flags(op);
  if (!loom_view_memory_coalescing_memory_flags_allowed(memory_flags)) {
    return iree_ok_status();
  }
  const loom_value_id_t view = loom_view_load_view(op);
  const loom_value_id_t first_result = loom_view_load_result(op);
  const loom_type_t scalar_type =
      loom_module_value_type(rewriter->module, first_result);
  uint32_t maximum_lanes = 0;
  if (!loom_view_memory_coalescing_lanes_for_type(scalar_type,
                                                  &maximum_lanes)) {
    return iree_ok_status();
  }
  if (maximum_lanes > LOOM_VIEW_MEMORY_COALESCE_MAX_LANES) {
    maximum_lanes = LOOM_VIEW_MEMORY_COALESCE_MAX_LANES;
  }
  const loom_type_t view_type = loom_module_value_type(rewriter->module, view);
  const uint8_t view_rank = loom_type_rank(view_type);
  if (view_rank == 0) {
    return iree_ok_status();
  }

  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(rewriter->module, op,
                                               &cache_policy)) {
    return iree_ok_status();
  }
  // The cleanup driver may visit a run from either end. Collect the adjacent
  // scalar accesses on both sides of |op| so a run becomes one vector access
  // regardless of which member triggered the rewrite.
  loom_op_t* before_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES - 1];
  uint32_t before_count = 0;
  loom_op_t* current_load = op;
  loom_op_t* cursor = op;
  uint32_t remaining_reads = maximum_lanes * 2;
  bool before_crossed_gap = false;
  while (before_count + 1 < maximum_lanes) {
    loom_op_t* previous_op = cursor->prev_op;
    if (previous_op == NULL) {
      break;
    }
    if (loom_view_memory_coalescing_can_cross_read(
            rewriter->module, expression_context, previous_op, view,
            current_load, &remaining_reads)) {
      if (!loom_view_memory_coalescing_load_last_axis_is_static(
              current_load, view_rank)) {
        break;
      }
      before_crossed_gap = true;
      cursor = previous_op;
      continue;
    }
    if (loom_view_memory_coalescing_can_cross_same_view_read(
            rewriter->module, expression_context, previous_op, view,
            current_load, &remaining_reads)) {
      if (!loom_view_memory_coalescing_load_last_axis_is_static(
              current_load, view_rank)) {
        break;
      }
      before_crossed_gap = true;
      cursor = previous_op;
      continue;
    }
    if (!loom_view_load_isa(previous_op) ||
        loom_view_load_memory_flags(previous_op) != memory_flags ||
        loom_view_load_view(previous_op) != view ||
        !loom_type_equal(
            loom_module_value_type(rewriter->module,
                                   loom_view_load_result(previous_op)),
            scalar_type) ||
        !loom_view_memory_coalescing_cache_policy_matches(
            rewriter->module, previous_op, &cache_policy) ||
        (before_crossed_gap &&
         !loom_view_memory_coalescing_load_last_axis_is_static(previous_op,
                                                               view_rank))) {
      break;
    }
    bool adjacent = false;
    IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_indices_adjacent(
        expression_context, loom_view_load_static_indices(previous_op),
        loom_view_load_indices(previous_op),
        loom_view_load_static_indices(current_load),
        loom_view_load_indices(current_load), view_rank, &adjacent));
    if (!adjacent) {
      break;
    }
    before_ops[before_count++] = previous_op;
    current_load = previous_op;
    cursor = previous_op;
  }
  loom_op_t* forward_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES] = {op};
  uint32_t forward_count = 1;
  current_load = op;
  cursor = op;
  bool forward_crossed_gap = false;
  while (before_count + forward_count < maximum_lanes) {
    loom_op_t* next_op = cursor->next_op;
    if (next_op == NULL) {
      break;
    }
    if (loom_view_memory_coalescing_can_cross_read(rewriter->module,
                                                   expression_context, next_op,
                                                   view, current_load,
                                                   &remaining_reads)) {
      if (!loom_view_memory_coalescing_load_last_axis_is_static(
              current_load, view_rank)) {
        break;
      }
      forward_crossed_gap = true;
      cursor = next_op;
      continue;
    }
    if (loom_view_memory_coalescing_can_cross_same_view_read(
            rewriter->module, expression_context, next_op, view, current_load,
            &remaining_reads)) {
      if (!loom_view_memory_coalescing_load_last_axis_is_static(
              current_load, view_rank)) {
        break;
      }
      forward_crossed_gap = true;
      cursor = next_op;
      continue;
    }
    if (!loom_view_load_isa(next_op) ||
        loom_view_load_memory_flags(next_op) != memory_flags ||
        loom_view_load_view(next_op) != view ||
        !loom_type_equal(loom_module_value_type(rewriter->module,
                                                loom_view_load_result(next_op)),
                         scalar_type) ||
        !loom_view_memory_coalescing_cache_policy_matches(
            rewriter->module, next_op, &cache_policy) ||
        (forward_crossed_gap &&
         !loom_view_memory_coalescing_load_last_axis_is_static(next_op,
                                                               view_rank))) {
      break;
    }
    bool adjacent = false;
    IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_indices_adjacent(
        expression_context, loom_view_load_static_indices(current_load),
        loom_view_load_indices(current_load),
        loom_view_load_static_indices(next_op),
        loom_view_load_indices(next_op), view_rank, &adjacent));
    if (!adjacent) {
      break;
    }
    forward_ops[forward_count++] = next_op;
    current_load = next_op;
    cursor = next_op;
  }

  loom_op_t* load_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES];
  uint32_t load_count = 0;
  for (uint32_t index = before_count; index > 0; --index) {
    load_ops[load_count++] = before_ops[index - 1];
  }
  for (uint32_t index = 0; index < forward_count; ++index) {
    load_ops[load_count++] = forward_ops[index];
  }
  if (load_count < 2) {
    return iree_ok_status();
  }
  if (loom_view_memory_coalescing_needs_last_bound(
          rewriter, view_type, load_ops[0], load_ops[load_count - 1],
          load_count)) {
    return iree_ok_status();
  }
  loom_op_t* first_op = load_ops[0];

  const loom_type_t vector_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(scalar_type),
                          loom_dim_pack_static((int64_t)load_count),
                          /*encoding_id=*/0);
  loom_vector_memory_access_t access = {0};
  const loom_fact_context_t* fact_context =
      rewriter->fact_table ? &rewriter->fact_table->context : NULL;
  if (!loom_vector_memory_access_describe(fact_context, rewriter->module,
                                          view_type, vector_type, &access)) {
    return iree_ok_status();
  }

  uint32_t vector_load_build_flags = 0;
  if (iree_any_bit_set(cache_policy.build_flags,
                       LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_SCOPE)) {
    vector_load_build_flags |= LOOM_VECTOR_LOAD_BUILD_FLAG_HAS_CACHE_SCOPE;
  }
  if (iree_any_bit_set(cache_policy.build_flags,
                       LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_TEMPORAL)) {
    vector_load_build_flags |= LOOM_VECTOR_LOAD_BUILD_FLAG_HAS_CACHE_TEMPORAL;
  }

  loom_builder_set_before(&rewriter->builder, first_op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* vector_load_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_load_build(
      &rewriter->builder, vector_load_build_flags, memory_flags, view,
      loom_view_load_indices(first_op).values,
      loom_view_load_indices(first_op).count,
      loom_view_load_static_indices(first_op).i64_array,
      loom_view_load_static_indices(first_op).count, cache_policy.cache_scope,
      cache_policy.cache_temporal, vector_type, first_op->location,
      &vector_load_op));
  const loom_value_id_t loaded_vector = loom_vector_load_result(vector_load_op);

  for (uint32_t lane = 0; lane < load_count; ++lane) {
    if (lane != 0) {
      loom_builder_set_before(&rewriter->builder, load_ops[lane]);
    }
    const int64_t lane_index[1] = {(int64_t)lane};
    loom_op_t* extract_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        &rewriter->builder, loaded_vector, /*indices=*/NULL, 0, lane_index,
        IREE_ARRAYSIZE(lane_index), scalar_type, load_ops[lane]->location,
        &extract_op));
    loom_value_id_t replacement = loom_vector_extract_result(extract_op);
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, load_ops[lane], &replacement, 1, value_checkpoint));
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, loom_view_load_result(load_ops[lane]), replacement));
  }
  for (uint32_t lane = 0; lane < load_count; ++lane) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, load_ops[lane]));
  }
  *out_changed = true;
  return iree_ok_status();
}

iree_status_t loom_view_store_coalescing_rewrite(
    loom_rewriter_t* rewriter, loom_symbolic_expr_context_t* expression_context,
    loom_op_t* op, bool* out_changed) {
  *out_changed = false;
  if (!loom_view_store_isa(op)) {
    return iree_ok_status();
  }
  const loom_memory_access_flags_t memory_flags =
      loom_view_store_memory_flags(op);
  if (!loom_view_memory_coalescing_memory_flags_allowed(memory_flags)) {
    return iree_ok_status();
  }
  const loom_value_id_t view = loom_view_store_view(op);
  const loom_value_id_t first_value = loom_view_store_value(op);
  const loom_type_t scalar_type =
      loom_module_value_type(rewriter->module, first_value);
  uint32_t maximum_lanes = 0;
  if (!loom_view_memory_coalescing_lanes_for_type(scalar_type,
                                                  &maximum_lanes)) {
    return iree_ok_status();
  }
  if (maximum_lanes > LOOM_VIEW_MEMORY_COALESCE_MAX_LANES) {
    maximum_lanes = LOOM_VIEW_MEMORY_COALESCE_MAX_LANES;
  }
  const loom_type_t view_type = loom_module_value_type(rewriter->module, view);
  const uint8_t view_rank = loom_type_rank(view_type);
  if (view_rank == 0) {
    return iree_ok_status();
  }

  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(rewriter->module, op,
                                               &cache_policy)) {
    return iree_ok_status();
  }
  loom_op_t* before_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES - 1];
  uint32_t before_count = 0;
  loom_op_t* current_store = op;
  loom_op_t* cursor = op;
  while (before_count + 1 < maximum_lanes) {
    loom_op_t* previous_op = cursor->prev_op;
    if (previous_op == NULL) {
      break;
    }
    if (loom_view_memory_coalescing_op_is_transparent(rewriter->module,
                                                      previous_op)) {
      cursor = previous_op;
      continue;
    }
    if (loom_view_store_isa(previous_op) &&
        loom_view_store_view(previous_op) != view &&
        loom_view_memory_coalescing_memory_flags_allowed(
            loom_view_store_memory_flags(previous_op))) {
      bool disjoint = false;
      IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_store_view_disjoint(
          rewriter->module, expression_context, view,
          loom_view_store_view(previous_op), &disjoint));
      if (disjoint) {
        cursor = previous_op;
        continue;
      }
    }
    if (!loom_view_store_isa(previous_op) ||
        loom_view_store_memory_flags(previous_op) != memory_flags ||
        loom_view_store_view(previous_op) != view ||
        !loom_type_equal(
            loom_module_value_type(rewriter->module,
                                   loom_view_store_value(previous_op)),
            scalar_type) ||
        !loom_view_memory_coalescing_cache_policy_matches(
            rewriter->module, previous_op, &cache_policy)) {
      break;
    }
    bool adjacent = false;
    IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_indices_adjacent(
        expression_context, loom_view_store_static_indices(previous_op),
        loom_view_store_indices(previous_op),
        loom_view_store_static_indices(current_store),
        loom_view_store_indices(current_store), view_rank, &adjacent));
    if (!adjacent) {
      break;
    }
    before_ops[before_count++] = previous_op;
    current_store = previous_op;
    cursor = previous_op;
  }
  loom_op_t* forward_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES] = {op};
  uint32_t forward_count = 1;
  current_store = op;
  cursor = op;
  while (before_count + forward_count < maximum_lanes) {
    loom_op_t* next_op = cursor->next_op;
    if (next_op == NULL) {
      break;
    }
    if (loom_view_memory_coalescing_op_is_transparent(rewriter->module,
                                                      next_op)) {
      cursor = next_op;
      continue;
    }
    if (loom_view_store_isa(next_op) &&
        loom_view_store_view(next_op) != view &&
        loom_view_memory_coalescing_memory_flags_allowed(
            loom_view_store_memory_flags(next_op))) {
      bool disjoint = false;
      IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_store_view_disjoint(
          rewriter->module, expression_context, view,
          loom_view_store_view(next_op), &disjoint));
      if (disjoint) {
        cursor = next_op;
        continue;
      }
    }
    if (!loom_view_store_isa(next_op) ||
        loom_view_store_memory_flags(next_op) != memory_flags ||
        loom_view_store_view(next_op) != view ||
        !loom_type_equal(
            loom_module_value_type(rewriter->module,
                                   loom_view_store_value(next_op)),
            scalar_type) ||
        !loom_view_memory_coalescing_cache_policy_matches(
            rewriter->module, next_op, &cache_policy)) {
      break;
    }
    bool adjacent = false;
    IREE_RETURN_IF_ERROR(loom_view_memory_coalescing_indices_adjacent(
        expression_context, loom_view_store_static_indices(current_store),
        loom_view_store_indices(current_store),
        loom_view_store_static_indices(next_op),
        loom_view_store_indices(next_op), view_rank, &adjacent));
    if (!adjacent) {
      break;
    }
    forward_ops[forward_count++] = next_op;
    current_store = next_op;
    cursor = next_op;
  }

  loom_op_t* store_ops[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES];
  uint32_t store_count = 0;
  for (uint32_t index = before_count; index > 0; --index) {
    store_ops[store_count++] = before_ops[index - 1];
  }
  for (uint32_t index = 0; index < forward_count; ++index) {
    store_ops[store_count++] = forward_ops[index];
  }
  if (store_count < 2) {
    return iree_ok_status();
  }
  if (loom_view_memory_coalescing_needs_last_bound(
          rewriter, view_type, store_ops[0], store_ops[store_count - 1],
          store_count)) {
    return iree_ok_status();
  }
  loom_value_id_t store_values[LOOM_VIEW_MEMORY_COALESCE_MAX_LANES];
  for (uint32_t index = 0; index < store_count; ++index) {
    store_values[index] = loom_view_store_value(store_ops[index]);
  }
  loom_op_t* first_op = store_ops[0];
  // Build the combined store at the last member of the run so every stored
  // value is already available while earlier pure operations stay in order.
  loom_op_t* insertion_op = store_ops[store_count - 1];

  const loom_type_t vector_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(scalar_type),
                          loom_dim_pack_static((int64_t)store_count),
                          /*encoding_id=*/0);
  const loom_fact_context_t* fact_context =
      rewriter->fact_table ? &rewriter->fact_table->context : NULL;
  if (!loom_vector_memory_access_describe(fact_context, rewriter->module,
                                          view_type, vector_type,
                                          &(loom_vector_memory_access_t){0})) {
    return iree_ok_status();
  }

  uint32_t vector_store_build_flags = 0;
  if (iree_any_bit_set(cache_policy.build_flags,
                       LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_SCOPE)) {
    vector_store_build_flags |= LOOM_VECTOR_STORE_BUILD_FLAG_HAS_CACHE_SCOPE;
  }
  if (iree_any_bit_set(cache_policy.build_flags,
                       LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_TEMPORAL)) {
    vector_store_build_flags |=
        LOOM_VECTOR_STORE_BUILD_FLAG_HAS_CACHE_TEMPORAL;
  }

  loom_builder_set_before(&rewriter->builder, insertion_op);
  loom_op_t* vector_build_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      &rewriter->builder, store_values, store_count, vector_type,
      first_op->location, &vector_build_op));
  const loom_value_id_t stored_vector =
      loom_vector_from_elements_result(vector_build_op);
  loom_op_t* vector_store_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_store_build(
      &rewriter->builder, vector_store_build_flags, memory_flags, stored_vector,
      view, loom_view_store_indices(first_op).values,
      loom_view_store_indices(first_op).count,
      loom_view_store_static_indices(first_op).i64_array,
      loom_view_store_static_indices(first_op).count, cache_policy.cache_scope,
      cache_policy.cache_temporal, first_op->location, &vector_store_op));
  for (uint32_t lane = 0; lane < store_count; ++lane) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, store_ops[lane]));
  }
  *out_changed = true;
  return iree_ok_status();
}
