// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/combine_patterns.h"

#include "iree/base/internal/math.h"
#include "loom/analysis/symbolic_expr_proof.h"
#include "loom/ir/attribute.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/elementwise_fold.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/table.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/cleanup/patterns.h"
#include "loom/transforms/conversion/chain.h"

static bool loom_vector_combine_value_is_non_negative(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id) {
  if (rewriter->fact_table == NULL) {
    return false;
  }
  const loom_fact_context_t* context = &rewriter->fact_table->context;
  const loom_value_facts_t facts =
      loom_rewriter_value_facts(rewriter, value_id);
  loom_value_fact_uniform_element_t uniform = {0};
  if (loom_value_facts_query_uniform_element(context, facts, &uniform)) {
    return loom_value_facts_is_non_negative(uniform.element);
  }

  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(context, facts, &lanes)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < lanes.count; ++i) {
    if (!loom_value_facts_is_non_negative(lanes.lanes[i])) {
      return false;
    }
  }
  return true;
}

// Returns one exact integer when every lane of |value_id| is proven equal.
static bool loom_vector_combine_uniform_exact_integer(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id,
    int64_t* out_value) {
  if (rewriter->fact_table == NULL) {
    return false;
  }
  const loom_fact_context_t* context = &rewriter->fact_table->context;
  const loom_value_facts_t facts =
      loom_rewriter_value_facts(rewriter, value_id);
  loom_value_fact_uniform_element_t uniform = {0};
  if (loom_value_facts_query_uniform_element(context, facts, &uniform)) {
    return loom_value_facts_as_exact_i64(uniform.element, out_value);
  }
  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(context, facts, &lanes) ||
      lanes.count == 0) {
    return false;
  }
  if (!loom_value_facts_as_exact_i64(lanes.lanes[0], out_value)) {
    return false;
  }
  for (iree_host_size_t i = 1; i < lanes.count; ++i) {
    int64_t other = 0;
    if (!loom_value_facts_as_exact_i64(lanes.lanes[i], &other) ||
        other != *out_value) {
      return false;
    }
  }
  return true;
}

static loom_conversion_kind_t loom_vector_combine_conversion_kind(
    const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_VECTOR_EXTF:
      return LOOM_CONVERSION_EXTF;
    case LOOM_OP_VECTOR_FPTRUNC:
      return LOOM_CONVERSION_FPTRUNC;
    case LOOM_OP_VECTOR_EXTSI:
      return LOOM_CONVERSION_EXTSI;
    case LOOM_OP_VECTOR_EXTUI:
      return LOOM_CONVERSION_EXTUI;
    case LOOM_OP_VECTOR_TRUNCI:
      return LOOM_CONVERSION_TRUNCI;
    case LOOM_OP_VECTOR_SITOFP:
      return LOOM_CONVERSION_SITOFP;
    case LOOM_OP_VECTOR_UITOFP:
      return LOOM_CONVERSION_UITOFP;
    default:
      return LOOM_CONVERSION_NONE;
  }
}

static iree_status_t loom_vector_combine_replace_with_value(
    loom_rewriter_t* rewriter, loom_op_t* op, loom_value_id_t replacement) {
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

static iree_status_t loom_vector_combine_replace_with_conversion(
    loom_rewriter_t* rewriter, loom_op_t* op, loom_conversion_kind_t candidate,
    loom_value_id_t input, bool* out_changed) {
  const loom_type_t input_type =
      loom_module_value_type(rewriter->module, input);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  const loom_conversion_kind_t replacement_kind =
      loom_conversion_chain_resolve(candidate, input_type, result_type);
  if (replacement_kind == LOOM_CONVERSION_NONE) {
    return iree_ok_status();
  }
  if (replacement_kind == LOOM_CONVERSION_IDENTITY) {
    IREE_RETURN_IF_ERROR(
        loom_vector_combine_replace_with_value(rewriter, op, input));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* replacement_op = NULL;
  switch (replacement_kind) {
    case LOOM_CONVERSION_EXTF: {
      IREE_RETURN_IF_ERROR(loom_vector_extf_build(
          &rewriter->builder, /*instance_flags=*/0, input, input_type,
          result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_CONVERSION_FPTRUNC: {
      IREE_RETURN_IF_ERROR(loom_vector_fptrunc_build(
          &rewriter->builder, /*instance_flags=*/0, input, input_type,
          result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_CONVERSION_EXTSI: {
      IREE_RETURN_IF_ERROR(
          loom_vector_extsi_build(&rewriter->builder, input, input_type,
                                  result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_CONVERSION_EXTUI: {
      IREE_RETURN_IF_ERROR(
          loom_vector_extui_build(&rewriter->builder, input, input_type,
                                  result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_CONVERSION_TRUNCI: {
      IREE_RETURN_IF_ERROR(
          loom_vector_trunci_build(&rewriter->builder, input, input_type,
                                   result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_CONVERSION_SITOFP:
    case LOOM_CONVERSION_UITOFP: {
      IREE_RETURN_IF_ERROR((replacement_kind == LOOM_CONVERSION_SITOFP
                                ? loom_vector_sitofp_build
                                : loom_vector_uitofp_build)(
          &rewriter->builder, input, input_type, result_type, op->location,
          &replacement_op));
      break;
    }
    case LOOM_CONVERSION_EXTRACT_SIGNED:
    case LOOM_CONVERSION_EXTRACT_UNSIGNED: {
      const loom_type_t intermediate_type = loom_module_value_type(
          rewriter->module, loom_op_const_operands(op)[0]);
      const int32_t field_width =
          loom_scalar_type_bitwidth(loom_type_element_type(intermediate_type));
      IREE_RETURN_IF_ERROR((replacement_kind == LOOM_CONVERSION_EXTRACT_SIGNED
                                ? loom_vector_bitfield_extracts_build
                                : loom_vector_bitfield_extractu_build)(
          &rewriter->builder, input, 0, field_width, result_type, op->location,
          &replacement_op));
      break;
    }
    default:
      IREE_ASSERT_UNREACHABLE("unsupported vector conversion replacement");
      IREE_BUILTIN_UNREACHABLE();
  }

  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_vector_combine_replace_with_value(rewriter, op, replacement));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_combine_sink_conversion_through_splat(
    loom_rewriter_t* rewriter, loom_op_t* op, loom_op_t* splat_op) {
  const loom_value_id_t scalar = loom_vector_splat_scalar(splat_op);
  const loom_type_t scalar_type =
      loom_module_value_type(rewriter->module, scalar);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  const loom_type_t scalar_result_type =
      loom_type_scalar(loom_type_element_type(result_type));

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* scalar_op = NULL;
  switch (op->kind) {
    case LOOM_OP_VECTOR_EXTF: {
      IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
          &rewriter->builder, op->instance_flags, scalar, scalar_type,
          scalar_result_type, op->location, &scalar_op));
      break;
    }
    case LOOM_OP_VECTOR_FPTRUNC: {
      IREE_RETURN_IF_ERROR(loom_scalar_fptrunc_build(
          &rewriter->builder, op->instance_flags, scalar, scalar_type,
          scalar_result_type, op->location, &scalar_op));
      break;
    }
    case LOOM_OP_VECTOR_EXTSI: {
      IREE_RETURN_IF_ERROR(loom_scalar_extsi_build(
          &rewriter->builder, scalar, scalar_type, scalar_result_type,
          op->location, &scalar_op));
      break;
    }
    case LOOM_OP_VECTOR_EXTUI: {
      IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
          &rewriter->builder, scalar, scalar_type, scalar_result_type,
          op->location, &scalar_op));
      break;
    }
    case LOOM_OP_VECTOR_TRUNCI: {
      IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(
          &rewriter->builder, scalar, scalar_type, scalar_result_type,
          op->location, &scalar_op));
      break;
    }
    default:
      IREE_ASSERT_UNREACHABLE("unsupported vector splat conversion");
      IREE_BUILTIN_UNREACHABLE();
  }

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splat_build(
      &rewriter->builder, loom_op_const_results(scalar_op)[0], result_type,
      op->location, &replacement_op));
  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_combine_replace_with_value(rewriter, op, replacement);
}

// Recognizes an integer -> float -> integer round trip whose intermediate
// element format represents every source lane exactly.
static bool loom_vector_combine_match_exact_float_roundtrip(
    loom_op_t* op, loom_op_t* defining_op, loom_rewriter_t* rewriter,
    loom_value_id_t* out_source) {
  const bool signed_integer = loom_vector_fptosi_isa(op);
  if (!signed_integer && !loom_vector_fptoui_isa(op)) {
    return false;
  }
  if (signed_integer ? !loom_vector_sitofp_isa(defining_op)
                     : !loom_vector_uitofp_isa(defining_op)) {
    return false;
  }
  const loom_value_id_t source = signed_integer
                                     ? loom_vector_sitofp_input(defining_op)
                                     : loom_vector_uitofp_input(defining_op);
  const loom_type_t source_type =
      loom_module_value_type(rewriter->module, source);
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_op_const_results(op)[0]);
  if (!loom_type_equal(source_type, result_type)) {
    return false;
  }
  const loom_type_t intermediate_type = loom_module_value_type(
      rewriter->module, loom_op_const_results(defining_op)[0]);
  const loom_float_integer_conversion_kind_t kind =
      signed_integer ? LOOM_FLOAT_INTEGER_CONVERSION_SIGNED
                     : LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED;
  const loom_scalar_type_set_t exact_types =
      loom_value_facts_integer_exact_float_types(
          (loom_scalar_type_t)loom_type_element_type(source_type), kind,
          loom_rewriter_value_facts(rewriter, source));
  if (!loom_scalar_type_set_contains(
          exact_types,
          (loom_scalar_type_t)loom_type_element_type(intermediate_type))) {
    return false;
  }
  *out_source = source;
  return true;
}

iree_status_t loom_vector_combine_conversion(loom_op_t* op,
                                             loom_rewriter_t* rewriter,
                                             bool allow_bitfield,
                                             bool* out_changed) {
  *out_changed = false;
  const loom_conversion_kind_t outer_kind =
      loom_vector_combine_conversion_kind(op);
  // Callers supply a verified unary width conversion.
  const loom_value_id_t outer_input = loom_op_const_operands(op)[0];
  loom_op_t* defining_op =
      loom_rewriter_value_defining_op(rewriter, outer_input);
  if (defining_op == NULL) {
    return iree_ok_status();
  }
  loom_value_id_t exact_roundtrip_source = LOOM_VALUE_ID_INVALID;
  if (loom_vector_combine_match_exact_float_roundtrip(
          op, defining_op, rewriter, &exact_roundtrip_source)) {
    IREE_RETURN_IF_ERROR(loom_vector_combine_replace_with_value(
        rewriter, op, exact_roundtrip_source));
    *out_changed = true;
    return iree_ok_status();
  }
  if (loom_vector_splat_isa(defining_op)) {
    IREE_RETURN_IF_ERROR(loom_vector_combine_sink_conversion_through_splat(
        rewriter, op, defining_op));
    *out_changed = true;
    return iree_ok_status();
  }

  const loom_conversion_kind_t inner_kind =
      loom_vector_combine_conversion_kind(defining_op);
  if ((loom_conversion_kind_is_float(outer_kind) && op->instance_flags != 0) ||
      (loom_conversion_kind_is_float(inner_kind) &&
       defining_op->instance_flags != 0)) {
    return iree_ok_status();
  }

  const loom_conversion_chain_match_t match =
      loom_conversion_chain_match(outer_kind, inner_kind);
  if (!allow_bitfield &&
      (match.candidate == LOOM_CONVERSION_EXTRACT_SIGNED ||
       match.candidate == LOOM_CONVERSION_EXTRACT_UNSIGNED)) {
    return iree_ok_status();
  }
  if (match.candidate == LOOM_CONVERSION_NONE) {
    return iree_ok_status();
  }
  if (iree_any_bit_set(match.flags, LOOM_CONVERSION_CHAIN_FLAG_NON_NEGATIVE) &&
      !loom_vector_combine_value_is_non_negative(rewriter, outer_input)) {
    return iree_ok_status();
  }
  const loom_value_id_t input = loom_op_const_operands(defining_op)[0];
  if (iree_any_bit_set(match.flags, LOOM_CONVERSION_CHAIN_FLAG_EXACT_INTEGER)) {
    const loom_scalar_type_t input_type =
        loom_type_element_type(loom_module_value_type(rewriter->module, input));
    const loom_scalar_type_t intermediate_type = loom_type_element_type(
        loom_module_value_type(rewriter->module, outer_input));
    const loom_float_integer_conversion_kind_t kind =
        inner_kind == LOOM_CONVERSION_SITOFP
            ? LOOM_FLOAT_INTEGER_CONVERSION_SIGNED
            : LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED;
    if (!loom_scalar_type_set_contains(
            loom_value_facts_integer_exact_float_types(
                input_type, kind, loom_rewriter_value_facts(rewriter, input)),
            intermediate_type)) {
      return iree_ok_status();
    }
  }
  return loom_vector_combine_replace_with_conversion(
      rewriter, op, match.candidate, input, out_changed);
}

static iree_status_t loom_vector_conversion_chain_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_combine_conversion(op, rewriter, false, out_changed);
}

static iree_status_t loom_vector_from_elements_combine_lanes_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_from_elements_combine_lanes(op, rewriter, out_changed);
}

static iree_status_t loom_vector_from_elements_fold_slice_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_from_elements_fold_contiguous_slice(op, rewriter,
                                                         out_changed);
}

static iree_status_t loom_vector_insert_combine_elements_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_insert_combine_elements(op, rewriter, out_changed);
}

static iree_status_t loom_vector_from_elements_to_table_lookup_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_from_elements_to_table_lookup(op, rewriter, out_changed);
}

static iree_status_t loom_vector_table_lookup_simplify_indices_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_table_lookup_simplify_indices(op, rewriter, out_changed);
}

static iree_status_t loom_vector_table_lookup_to_shuffle_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_vector_table_lookup_to_shuffle(op, rewriter, out_changed);
}

static iree_status_t loom_vector_mask_range_relations_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  *out_changed = false;
  const loom_value_id_t lower = loom_vector_mask_range_lower_bound(op);
  const loom_type_t coordinate_type =
      loom_module_value_type(rewriter->module, lower);
  const loom_scalar_type_t element_type =
      loom_type_element_type(coordinate_type);
  int32_t bit_count = loom_scalar_type_bitwidth(element_type);
  if (element_type == LOOM_SCALAR_TYPE_INDEX) {
    bit_count = loom_index_target_carrier_bitwidth(
        &rewriter->fact_table->context, element_type);
    if (bit_count <= 0) {
      return iree_ok_status();
    }
  }
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_mask_range_result(op));
  const uint64_t maximum_lane_count =
      loom_value_fact_table_maximum_element_count(rewriter->fact_table,
                                                  result_type);
  if (maximum_lane_count == 0) {
    return iree_ok_status();
  }
  const loom_value_fact_vector_iota_t coordinates = {
      .base = loom_rewriter_value_facts(rewriter, lower),
      .step =
          loom_rewriter_value_facts(rewriter, loom_vector_mask_range_step(op)),
      .bit_count = (uint8_t)bit_count,
  };
  int64_t minimum = 0;
  int64_t maximum = 0;
  if (!loom_value_fact_vector_iota_bounds(coordinates, maximum_lane_count,
                                          &minimum, &maximum)) {
    return iree_ok_status();
  }
  // The bounds query checked both deltas before adding them to the base.
  const int64_t minimum_delta = minimum - coordinates.base.range_lo;
  const int64_t maximum_delta = maximum - coordinates.base.range_hi;
  loom_cleanup_pattern_context_t* cleanup =
      (loom_cleanup_pattern_context_t*)context;
  loom_symbolic_expr_context_t* expressions =
      cleanup->symbolic_expression_context;
  loom_symbolic_expr_t base = {0};
  loom_symbolic_expr_t bound = {0};
  IREE_RETURN_IF_ERROR(
      loom_symbolic_expr_from_value(expressions, lower, &base));
  IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
      expressions, loom_vector_mask_range_upper_bound(op), &bound));

  loom_symbolic_proof_result_t proof = LOOM_SYMBOLIC_PROOF_UNKNOWN;
  loom_symbolic_expr_t extreme = base;
  extreme.facts = loom_value_facts_unknown();
  if (iree_checked_add_i64(base.constant, maximum_delta, &extreme.constant) &&
      iree_checked_add_i64(extreme.constant, 1, &extreme.constant)) {
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_prove_le_with_active_facts(
        expressions, &extreme, &bound, &proof));
  }
  const bool all_true = proof == LOOM_SYMBOLIC_PROOF_TRUE;
  if (!all_true) {
    proof = LOOM_SYMBOLIC_PROOF_UNKNOWN;
    if (iree_checked_add_i64(base.constant, minimum_delta, &extreme.constant)) {
      IREE_RETURN_IF_ERROR(loom_symbolic_expr_prove_le_with_active_facts(
          expressions, &bound, &extreme, &proof));
    }
  }
  if (proof != LOOM_SYMBOLIC_PROOF_TRUE) {
    return iree_ok_status();
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(&rewriter->builder,
                                                all_true ? 1 : 0, result_type,
                                                op->location, &replacement_op));
  const loom_value_id_t replacement = loom_vector_splati_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_vector_combine_replace_with_value(rewriter, op, replacement));
  *out_changed = true;
  return iree_ok_status();
}

// (zext(lo) | (ext(hi) << width)) is exactly the bit pattern of
// interleaved narrow lanes. Keep the data packed through the permutation.
// The upper source may be sign extended because the shift discards its sign
// bits. Sign extension of the lower source would overwrite the upper half.
static bool loom_vector_match_pack_halves(loom_rewriter_t* rewriter,
                                          loom_op_t* op,
                                          loom_value_id_t* out_lo,
                                          loom_value_id_t* out_hi) {
  if (!loom_vector_ori_isa(op) || op->instance_flags != 0) {
    return false;
  }
  loom_op_t* lower =
      loom_rewriter_value_defining_op(rewriter, loom_vector_ori_lhs(op));
  loom_op_t* upper =
      loom_rewriter_value_defining_op(rewriter, loom_vector_ori_rhs(op));
  if (!lower || !upper) {
    return false;
  }
  if (loom_vector_shli_isa(lower)) {
    loom_op_t* swap = lower;
    lower = upper;
    upper = swap;
  }
  if (!loom_vector_extui_isa(lower) || !loom_vector_shli_isa(upper) ||
      upper->instance_flags != 0 ||
      !loom_value_has_single_use(loom_module_value(
          rewriter->module, loom_vector_shli_result(upper)))) {
    return false;
  }
  loom_op_t* shift =
      loom_rewriter_value_defining_op(rewriter, loom_vector_shli_rhs(upper));
  loom_op_t* extend =
      loom_rewriter_value_defining_op(rewriter, loom_vector_shli_lhs(upper));
  if (!shift || !loom_vector_splati_isa(shift) || !extend ||
      (!loom_vector_extsi_isa(extend) && !loom_vector_extui_isa(extend))) {
    return false;
  }
  const loom_value_id_t lo = loom_vector_extui_input(lower);
  const loom_value_id_t hi = loom_vector_extui_isa(extend)
                                 ? loom_vector_extui_input(extend)
                                 : loom_vector_extsi_input(extend);
  const loom_type_t narrow = loom_module_value_type(rewriter->module, lo);
  const loom_type_t result =
      loom_module_value_type(rewriter->module, loom_vector_ori_result(op));
  const loom_scalar_type_t element = loom_type_element_type(narrow);
  const int32_t width = loom_scalar_type_bitwidth(element);
  if (loom_type_rank(narrow) != 1 || loom_type_rank(result) != 1 ||
      loom_type_dim_is_dynamic_at(narrow, 0) ||
      !loom_type_equal(narrow, loom_module_value_type(rewriter->module, hi)) ||
      (width != 8 && width != 16) || loom_vector_splati_value(shift) != width ||
      loom_scalar_type_bitwidth(loom_type_element_type(result)) != 2 * width) {
    return false;
  }
  const int64_t lanes = loom_type_dim_static_size_at(narrow, 0);
  if (lanes <= 0 || lanes > INT32_MAX / 2) {
    return false;
  }
  *out_lo = lo;
  *out_hi = hi;
  return true;
}

static iree_status_t loom_vector_pack_halves_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  loom_value_id_t lo, hi;
  if (!loom_vector_match_pack_halves(rewriter, op, &lo, &hi)) {
    return iree_ok_status();
  }
  const loom_type_t narrow = loom_module_value_type(rewriter->module, lo);
  const loom_type_t result =
      loom_module_value_type(rewriter->module, loom_vector_ori_result(op));
  const int64_t lanes = loom_type_dim_static_size_at(narrow, 0);
  const loom_scalar_type_t element = loom_type_element_type(narrow);
  const loom_type_t interleaved = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, element, loom_dim_pack_static(2 * lanes), 0);
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* zip = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_interleave_build(
      &rewriter->builder, 0, lo, hi, interleaved, op->location, &zip));
  loom_op_t* cast = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      &rewriter->builder, loom_vector_interleave_result(zip), interleaved,
      result, op->location, &cast));
  const loom_value_id_t replacement = loom_vector_bitcast_result(cast);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_changed = true;
  return iree_ok_status();
}

// Packs a widened halfword left shift into word operations. Extending each
// 16-bit lane to i32 and shifting by 16 is equivalent to moving the low and
// high halves of each packed word into the high half of separate i32 lanes.
// The bitcast, shift, mask, and interleave preserve register order without
// materializing zero-extended halfwords.
static iree_status_t loom_vector_shli_extend_pack_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  if (!loom_vector_shli_isa(op) || op->instance_flags != 0) {
    return iree_ok_status();
  }
  const loom_use_t* use = loom_value_single_use(
      loom_module_value(rewriter->module, loom_vector_shli_result(op)));
  loom_value_id_t lo, hi;
  if (use && loom_vector_match_pack_halves(rewriter, loom_use_user_op(*use),
                                           &lo, &hi)) {
    // Let the enclosing pack consume both halves before splitting the shift.
    return iree_ok_status();
  }
  const loom_value_id_t lhs = loom_vector_shli_lhs(op);
  const loom_value_id_t rhs = loom_vector_shli_rhs(op);
  loom_op_t* shift_def = loom_rewriter_value_defining_op(rewriter, rhs);
  if (shift_def == NULL || !loom_vector_splati_isa(shift_def) ||
      loom_vector_splati_value(shift_def) != 16) {
    return iree_ok_status();
  }
  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  loom_value_id_t source = LOOM_VALUE_ID_INVALID;
  if (lhs_def != NULL && loom_vector_extui_isa(lhs_def)) {
    source = loom_vector_extui_input(lhs_def);
  } else if (lhs_def != NULL && loom_vector_extsi_isa(lhs_def)) {
    source = loom_vector_extsi_input(lhs_def);
  } else {
    return iree_ok_status();
  }
  const loom_module_t* module = rewriter->module;
  const loom_type_t result_type =
      loom_module_value_type(module, loom_vector_shli_result(op));
  const loom_type_t lhs_type = loom_module_value_type(module, lhs);
  const loom_type_t source_type = loom_module_value_type(module, source);
  if (!loom_type_is_vector(result_type) || !loom_type_is_vector(lhs_type) ||
      !loom_type_is_vector(source_type) ||
      loom_type_rank(result_type) != 1 || loom_type_rank(source_type) != 1 ||
      loom_type_dim_is_dynamic_at(result_type, 0) ||
      loom_type_dim_is_dynamic_at(source_type, 0)) {
    return iree_ok_status();
  }
  const loom_scalar_type_t source_element = loom_type_element_type(source_type);
  const loom_scalar_type_t result_element = loom_type_element_type(result_type);
  if (!loom_scalar_type_is_integer(source_element) ||
      !loom_scalar_type_is_integer(result_element) ||
      loom_scalar_type_bitwidth(source_element) != 16 ||
      loom_scalar_type_bitwidth(result_element) != 32) {
    return iree_ok_status();
  }
  const int64_t lane_count = loom_type_dim_static_size_at(result_type, 0);
  if (lane_count < 2 || (lane_count & 1) != 0 ||
      loom_type_dim_static_size_at(source_type, 0) != lane_count ||
      !loom_type_equal(lhs_type, result_type)) {
    return iree_ok_status();
  }
  const loom_type_t packed_type = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, result_element,
      loom_dim_pack_static(lane_count / 2), /*encoding_id=*/0);

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* bitcast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      &rewriter->builder, source, source_type, packed_type, op->location,
      &bitcast_op));
  const loom_value_id_t packed = loom_vector_bitcast_result(bitcast_op);
  loom_op_t* shift_splat_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, 16, packed_type, op->location, &shift_splat_op));
  const loom_value_id_t shift_value = loom_vector_splati_result(shift_splat_op);
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_shli_build(
      &rewriter->builder, /*instance_flags=*/0, packed, shift_value,
      packed_type, op->location, &low_op));
  const loom_value_id_t low = loom_vector_shli_result(low_op);
  loom_op_t* mask_splat_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, -65536, packed_type, op->location, &mask_splat_op));
  const loom_value_id_t mask = loom_vector_splati_result(mask_splat_op);
  loom_op_t* high_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(
      &rewriter->builder, packed, mask, packed_type, op->location, &high_op));
  const loom_value_id_t high = loom_vector_andi_result(high_op);
  loom_op_t* interleave_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_interleave_build(
      &rewriter->builder, /*axis=*/0, low, high, result_type, op->location,
      &interleave_op));
  const loom_value_id_t replacement =
      loom_vector_interleave_result(interleave_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, &replacement, 1));
  bool erased = false;
  IREE_RETURN_IF_ERROR(loom_rewriter_erase_if_dead(rewriter, lhs_def, &erased));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_select_combine_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  return loom_select_combine_integer_extremum(op, rewriter, out_changed);
}

// Repeated route IDs in a gather name the same logical element in every
// lane. Compute the signed offset once, load the element and broadcast it.
// A partial mask could suppress every read, and volatile reads retain their
// original multiplicity. Leave both cases to the memory legalizer.
static iree_status_t loom_vector_repeated_gather_pattern(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)pattern;
  (void)context;
  *out_changed = false;
  if (!loom_vector_gather_isa(op) ||
      iree_any_bit_set(loom_vector_gather_memory_flags(op),
                       ~(LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS |
                         LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT))) {
    return iree_ok_status();
  }
  const loom_op_t* offsets =
      loom_rewriter_value_defining_op(rewriter, loom_vector_gather_offsets(op));
  int64_t uniform_offset = 0;
  const bool uniform =
      offsets && loom_vector_combine_uniform_exact_integer(
                     rewriter, loom_vector_gather_offsets(op), &uniform_offset);
  if (!offsets || (!loom_vector_splat_isa(offsets) &&
                   !loom_vector_splati_isa(offsets) && !uniform)) {
    return iree_ok_status();
  }
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_vector_gather_result(op));
  uint64_t count = 0;
  if (!loom_type_static_element_count(result_type, &count) || count < 2) {
    return iree_ok_status();
  }
  const loom_attribute_t origins = loom_vector_gather_static_indices(op);
  const loom_value_slice_t indices = loom_vector_gather_indices(op);
  loom_vector_memory_cache_policy_t cache = {0};
  if (origins.count == 0 || origins.count > LOOM_TYPE_MAX_RANK ||
      !loom_vector_memory_cache_policy_from_op(rewriter->module, op, &cache)) {
    return iree_ok_status();
  }
  const uint8_t last = origins.count - 1;
  int64_t literals[LOOM_TYPE_MAX_RANK];
  loom_value_id_t dynamic[LOOM_TYPE_MAX_RANK];
  uint16_t n = 0;
  for (uint8_t axis = 0; axis < last; ++axis) {
    literals[axis] = origins.i64_array[axis];
    if (literals[axis] == INT64_MIN) {
      dynamic[n] = indices.values[n];
      ++n;
    }
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const loom_type_t offset_type =
      loom_type_scalar(loom_type_element_type(loom_module_value_type(
          rewriter->module, loom_vector_gather_offsets(op))));
  loom_value_id_t offset;
  if (loom_vector_splat_isa(offsets)) {
    offset = loom_vector_splat_scalar(offsets);
  } else {
    loom_op_t* constant = NULL;
    const loom_attribute_t value = loom_attr_i64(
        loom_vector_splati_isa(offsets) ? loom_vector_splati_value(offsets)
                                        : uniform_offset);
    if (loom_type_equal(offset_type, index_type)) {
      IREE_RETURN_IF_ERROR(loom_index_constant_build(
          &rewriter->builder, value, index_type, op->location, &constant));
      offset = loom_index_constant_result(constant);
    } else {
      IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
          &rewriter->builder, value, offset_type, op->location, &constant));
      offset = loom_scalar_constant_result(constant);
    }
  }
  if (!loom_type_equal(offset_type, index_type)) {
    loom_op_t* cast = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cast_build(&rewriter->builder, offset,
                                               offset_type, index_type,
                                               op->location, &cast));
    offset = loom_index_cast_result(cast);
  }
  if (origins.i64_array[last] != 0) {
    loom_value_id_t base;
    if (origins.i64_array[last] == INT64_MIN) {
      base = indices.values[n];
    } else {
      loom_op_t* constant = NULL;
      IREE_RETURN_IF_ERROR(loom_index_constant_build(
          &rewriter->builder, loom_attr_i64(origins.i64_array[last]),
          index_type, op->location, &constant));
      base = loom_index_constant_result(constant);
    }
    loom_op_t* sum = NULL;
    IREE_RETURN_IF_ERROR(loom_index_add_build(&rewriter->builder, base, offset,
                                              index_type, op->location, &sum));
    offset = loom_index_add_result(sum);
  }
  literals[last] = INT64_MIN;
  dynamic[n++] = offset;
  loom_op_t* load = NULL;
  IREE_RETURN_IF_ERROR(loom_view_load_build(
      &rewriter->builder, cache.build_flags,
      loom_vector_gather_memory_flags(op), loom_vector_gather_view(op), dynamic,
      n, literals, origins.count, cache.cache_scope, cache.cache_temporal,
      loom_type_scalar(loom_type_element_type(result_type)), op->location,
      &load));
  loom_op_t* splat = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splat_build(&rewriter->builder, loom_view_load_result(load),
                              result_type, op->location, &splat));
  const loom_value_id_t replacement = loom_vector_splat_result(splat);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_changed = true;
  return iree_ok_status();
}

static const loom_rewrite_pattern_t kVectorSourceCombinePatterns[] = {
    {
        .root_kind = LOOM_OP_VECTOR_GATHER,
        .match_and_rewrite = loom_vector_repeated_gather_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_ORI,
        .match_and_rewrite = loom_vector_pack_halves_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SHLI,
        .match_and_rewrite = loom_vector_shli_extend_pack_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SELECT,
        .match_and_rewrite = loom_vector_select_combine_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_MASK_RANGE,
        .match_and_rewrite = loom_vector_mask_range_relations_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_EXTF,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FPTRUNC,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_EXTSI,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_EXTUI,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TRUNCI,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FPTOSI,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FPTOUI,
        .match_and_rewrite = loom_vector_conversion_chain_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_INSERT,
        .match_and_rewrite = loom_vector_insert_combine_elements_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FROM_ELEMENTS,
        .match_and_rewrite = loom_vector_from_elements_combine_lanes_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FROM_ELEMENTS,
        .match_and_rewrite = loom_vector_from_elements_fold_slice_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FROM_ELEMENTS,
        .match_and_rewrite = loom_vector_from_elements_to_table_lookup_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TABLE_LOOKUP,
        .match_and_rewrite = loom_vector_table_lookup_to_shuffle_pattern,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TABLE_LOOKUP,
        .match_and_rewrite = loom_vector_table_lookup_simplify_indices_pattern,
    },
};

const loom_rewrite_pattern_provider_t
    loom_vector_source_combine_pattern_provider = {
        .name = IREE_SVL("vector"),
        .patterns = kVectorSourceCombinePatterns,
        .pattern_count = IREE_ARRAYSIZE(kVectorSourceCombinePatterns),
};
