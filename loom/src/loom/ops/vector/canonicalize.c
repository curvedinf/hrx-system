// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/ir/attribute.h"
#include "loom/ir/facts.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/combining.h"
#include "loom/ops/elementwise_fold.h"
#include "loom/ops/encoding/auxiliary.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/power.h"
#include "loom/ops/scalar/compare.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/combining.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/fact_table.h"

//===----------------------------------------------------------------------===//
// Fact queries
//===----------------------------------------------------------------------===//

static bool loom_vector_exact_facts_equal(loom_value_facts_t lhs,
                                          loom_value_facts_t rhs) {
  if (!loom_value_facts_is_exact(lhs) || !loom_value_facts_is_exact(rhs)) {
    return false;
  }
  return loom_value_facts_equal(lhs, rhs);
}

static bool loom_vector_exact_i64_facts_match(loom_value_facts_t facts,
                                              int64_t expected) {
  return loom_value_facts_is_exact(facts) &&
         !loom_value_facts_is_float(facts) && facts.range_lo == expected;
}

static bool loom_vector_query_all_equal_element(
    const loom_fact_context_t* context, loom_value_facts_t facts,
    loom_value_facts_t* out_element) {
  loom_value_fact_uniform_element_t uniform = {0};
  if (loom_value_facts_query_uniform_element(context, facts, &uniform)) {
    *out_element = uniform.element;
    return true;
  }

  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(context, facts, &lanes) ||
      lanes.count == 0 || !loom_value_facts_is_exact(lanes.lanes[0])) {
    return false;
  }
  for (iree_host_size_t i = 1; i < lanes.count; ++i) {
    if (!loom_vector_exact_facts_equal(lanes.lanes[0], lanes.lanes[i])) {
      return false;
    }
  }
  *out_element = lanes.lanes[0];
  return true;
}

static bool loom_vector_value_is_all_exact_i64(const loom_rewriter_t* rewriter,
                                               loom_value_id_t value_id,
                                               int64_t expected_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_value_facts_t element = {0};
  if (!loom_vector_query_all_equal_element(&rewriter->fact_table->context,
                                           facts, &element)) {
    return false;
  }
  return loom_value_facts_is_exact(element) &&
         !loom_value_facts_is_float(element) &&
         element.range_lo == expected_value;
}

static bool loom_vector_query_all_exact_i64(const loom_rewriter_t* rewriter,
                                            loom_value_id_t value_id,
                                            int64_t* out_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_value_facts_t element = {0};
  if (!loom_vector_query_all_equal_element(&rewriter->fact_table->context,
                                           facts, &element) ||
      !loom_value_facts_is_exact(element) ||
      loom_value_facts_is_float(element)) {
    return false;
  }
  *out_value = element.range_lo;
  return true;
}

static bool loom_vector_query_all_exact_raw_bits(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id,
    int32_t bit_count, uint64_t* out_bits) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_value_facts_t element = {0};
  if (!loom_vector_query_all_equal_element(&rewriter->fact_table->context,
                                           facts, &element)) {
    return false;
  }
  return loom_value_facts_as_exact_raw_bits(element, bit_count, out_bits);
}

static loom_type_t loom_vector_predicate_type(loom_type_t type) {
  type.header =
      loom_type_make_header(loom_type_kind(type), LOOM_SCALAR_TYPE_I1,
                            loom_type_rank(type), loom_type_flags(type));
  return type;
}

static bool loom_vector_query_all_exact_float(const loom_rewriter_t* rewriter,
                                              loom_value_id_t value_id,
                                              double* out_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_value_facts_t element = {0};
  if (!loom_vector_query_all_equal_element(&rewriter->fact_table->context,
                                           facts, &element)) {
    return false;
  }
  const loom_type_t type = loom_module_value_type(rewriter->module, value_id);
  return loom_value_facts_as_exact_float(loom_type_element_type(type), element,
                                         out_value);
}

static bool loom_vector_value_is_all_exact_float(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id,
    double expected_value) {
  double actual_value = 0.0;
  return loom_vector_query_all_exact_float(rewriter, value_id, &actual_value) &&
         actual_value == expected_value;
}

static bool loom_vector_value_is_unit_stride_iota(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id,
    loom_type_t vector_type, int64_t* out_base) {
  if (!loom_type_is_vector(vector_type) || loom_type_rank(vector_type) != 1) {
    return false;
  }

  loom_value_fact_vector_iota_t iota = {0};
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  if (loom_value_facts_query_vector_iota(&rewriter->fact_table->context, facts,
                                         &iota)) {
    int64_t step = 0;
    if (!loom_value_facts_as_exact_i64(iota.step, &step) || step != 1 ||
        !loom_value_facts_as_exact_i64(iota.base, out_base)) {
      return false;
    }
    int64_t lower = 0;
    int64_t upper = 0;
    return iota.bit_count == 0 ||
           loom_value_fact_vector_iota_bounds(
               iota,
               loom_value_fact_table_maximum_element_count(rewriter->fact_table,
                                                           vector_type),
               &lower, &upper);
  }

  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(&rewriter->fact_table->context,
                                                 facts, &lanes)) {
    return false;
  }
  uint64_t lane_count = 0;
  if (!loom_type_static_element_count(vector_type, &lane_count) ||
      lane_count != lanes.count) {
    return false;
  }
  int64_t base = 0;
  if (!loom_value_facts_as_exact_i64(lanes.lanes[0], &base)) {
    return false;
  }
  if (out_base) {
    *out_base = base;
  }
  for (iree_host_size_t i = 0; i < lanes.count; ++i) {
    if (!loom_vector_exact_i64_facts_match(lanes.lanes[i], base + (int64_t)i)) {
      return false;
    }
  }
  return true;
}

static bool loom_vector_value_is_all_bool(const loom_rewriter_t* rewriter,
                                          loom_value_id_t value_id,
                                          bool expected) {
  return loom_vector_value_is_all_exact_i64(rewriter, value_id,
                                            expected ? 1 : 0);
}

static bool loom_vector_value_is_workgroup_view(const loom_rewriter_t* rewriter,
                                                loom_value_id_t value_id) {
  if (!rewriter->fact_table) {
    return false;
  }
  loom_value_fact_view_reference_t reference = {0};
  if (!loom_value_facts_query_view_reference(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter, value_id), &reference)) {
    return false;
  }
  return reference.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP;
}

static bool loom_vector_facts_to_constant_attr(loom_value_facts_t facts,
                                               loom_scalar_type_t element_type,
                                               loom_attribute_t* out_attr) {
  if (!loom_value_facts_is_exact(facts)) {
    return false;
  }

  if (loom_scalar_type_is_float(element_type)) {
    double value = 0.0;
    if (!loom_value_facts_as_exact_float(element_type, facts, &value)) {
      return false;
    }
    *out_attr = loom_attr_f64(value);
    return true;
  }

  if (loom_value_facts_is_float(facts)) {
    return false;
  }
  if (element_type == LOOM_SCALAR_TYPE_I1) {
    if (facts.range_lo != 0 && facts.range_lo != 1) {
      return false;
    }
    *out_attr = loom_attr_bool(facts.range_lo != 0);
    return true;
  }

  *out_attr = loom_attr_i64(facts.range_lo);
  return true;
}

//===----------------------------------------------------------------------===//
// IR helpers
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_build_literal_splat(
    loom_builder_t* builder, loom_attribute_t attr, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_result) {
  loom_op_t* splat_op = NULL;
  if (attr.kind == LOOM_ATTR_F64) {
    IREE_RETURN_IF_ERROR(loom_vector_splatf_build(
        builder, loom_attr_as_f64(attr), result_type, location, &splat_op));
  } else {
    const int64_t value = attr.kind == LOOM_ATTR_BOOL
                              ? (loom_attr_as_bool(attr) ? 1 : 0)
                              : loom_attr_as_i64(attr);
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(builder, value, result_type,
                                                  location, &splat_op));
  }
  *out_result = loom_op_const_results(splat_op)[0];
  return iree_ok_status();
}

static bool loom_vector_static_ordinal_from_indices(
    loom_type_t type, const int64_t* indices, iree_host_size_t* out_ordinal) {
  iree_host_size_t ordinal = 0;
  uint8_t rank = loom_type_rank(type);
  for (uint8_t axis = 0; axis < rank; ++axis) {
    int64_t dimension_size = loom_type_dim_static_size_at(type, axis);
    if (dimension_size < 0 || indices[axis] < 0 ||
        indices[axis] >= dimension_size) {
      return false;
    }
    if (!iree_host_size_checked_mul(ordinal, (iree_host_size_t)dimension_size,
                                    &ordinal) ||
        !iree_host_size_checked_add(ordinal, (iree_host_size_t)indices[axis],
                                    &ordinal)) {
      return false;
    }
  }
  *out_ordinal = ordinal;
  return true;
}

static iree_status_t loom_vector_replace_single_result_with_constant_attr(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_type_t result_type,
    loom_attribute_t attr) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_literal_splat(
      &rewriter->builder, attr, result_type, op->location, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_vector_replace_single_result_with_negf(
    loom_op_t* op, loom_rewriter_t* rewriter, uint8_t instance_flags,
    loom_value_id_t input, loom_type_t result_type) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_negf_build(&rewriter->builder, instance_flags, input,
                             result_type, op->location, &replacement_op));
  loom_value_id_t replacement = loom_vector_negf_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_vector_replace_single_result_with_scalar_i64(
    loom_op_t* op, loom_rewriter_t* rewriter, int64_t value,
    loom_type_t result_type) {
  const loom_value_facts_t facts = loom_value_facts_exact_i64(value);
  if (!loom_rewriter_can_materialize_constant(rewriter, facts, result_type)) {
    return iree_ok_status();
  }
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
      rewriter, facts, result_type, op->location, &replacement));

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_vector_build_iota_lane_symbolic(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t base,
    loom_value_id_t step, iree_host_size_t lane, loom_type_t result_type,
    loom_value_id_t value_checkpoint, loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  if (lane == 0) {
    *out_value = base;
    return iree_ok_status();
  }

  int64_t step_value = 0;
  if (loom_value_facts_as_exact_i64(loom_rewriter_value_facts(rewriter, step),
                                    &step_value) &&
      step_value == 0) {
    *out_value = base;
    return iree_ok_status();
  }

  loom_scalar_type_t element_type = loom_type_element_type(result_type);
  loom_value_id_t scaled_step = step;
  loom_value_id_t lane_value = LOOM_VALUE_ID_INVALID;
  if (lane > 1) {
    if (lane > (iree_host_size_t)INT64_MAX) {
      return iree_ok_status();
    }
    const loom_value_facts_t lane_facts =
        loom_value_facts_exact_i64((int64_t)lane);
    if (!loom_rewriter_can_materialize_constant(rewriter, lane_facts,
                                                result_type)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
        rewriter, lane_facts, result_type, op->location, &lane_value));
    if (element_type != LOOM_SCALAR_TYPE_INDEX) {
      loom_op_t* multiply_op = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_muli_build(
          &rewriter->builder, /*instance_flags=*/0, step, lane_value,
          result_type, op->location, &multiply_op));
      scaled_step = loom_scalar_muli_result(multiply_op);
    }
  }

  int64_t base_value = 0;
  if (loom_value_facts_as_exact_i64(loom_rewriter_value_facts(rewriter, base),
                                    &base_value) &&
      base_value == 0) {
    if (element_type == LOOM_SCALAR_TYPE_INDEX && lane > 1) {
      loom_op_t* multiply_op = NULL;
      IREE_RETURN_IF_ERROR(loom_index_mul_build(
          &rewriter->builder, step, lane_value, op->location, &multiply_op));
      scaled_step = loom_index_mul_result(multiply_op);
    }
    *out_value = scaled_step;
    return loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, out_value, 1, value_checkpoint);
  }

  loom_op_t* add_op = NULL;
  if (element_type == LOOM_SCALAR_TYPE_INDEX) {
    if (lane > 1) {
      IREE_RETURN_IF_ERROR(loom_index_madd_build(
          &rewriter->builder, step, lane_value, base, op->location, &add_op));
    } else {
      IREE_RETURN_IF_ERROR(loom_index_add_build(
          &rewriter->builder, base, step, result_type, op->location, &add_op));
    }
    *out_value = loom_op_const_results(add_op)[0];
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
        &rewriter->builder, /*instance_flags=*/0, base, scaled_step,
        result_type, op->location, &add_op));
    *out_value = loom_scalar_addi_result(add_op);
  }

  return loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, out_value, 1, value_checkpoint);
}

static bool loom_vector_get_single_result_type(const loom_rewriter_t* rewriter,
                                               const loom_op_t* op,
                                               loom_type_t* out_result_type) {
  if (op->result_count != 1) {
    return false;
  }
  loom_value_id_t result = loom_op_const_results(op)[0];
  if (result >= rewriter->module->values.count) {
    return false;
  }
  *out_result_type = loom_module_value_type(rewriter->module, result);
  return true;
}

static int64_t loom_vector_integer_all_ones(loom_scalar_type_t element_type) {
  return element_type == LOOM_SCALAR_TYPE_I1 ? 1 : -1;
}

static iree_status_t loom_vector_replace_single_result_with_integer_zero(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_type_t result_type) {
  loom_attribute_t attr =
      loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_I1
          ? loom_attr_bool(false)
          : loom_attr_i64(0);
  return loom_vector_replace_single_result_with_constant_attr(
      op, rewriter, result_type, attr);
}

//===----------------------------------------------------------------------===//
// Generic vector fact materialization
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_canonicalize_uniform_result(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  if (op->kind == LOOM_OP_VECTOR_SPLATI || op->kind == LOOM_OP_VECTOR_SPLATF ||
      op->kind == LOOM_OP_VECTOR_EMPTY || op->kind == LOOM_OP_VECTOR_POISON) {
    return iree_ok_status();
  }
  loom_trait_flags_t traits = loom_op_effective_traits(rewriter->module, op);
  if (!iree_any_bit_set(traits, LOOM_TRAIT_PURE)) {
    return iree_ok_status();
  }
  if (loom_traits_are_convergent(traits)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t result = results[i];
    if (!loom_module_value_has_uses(rewriter->module, result)) {
      continue;
    }
    const loom_type_t result_type =
        loom_module_value_type(rewriter->module, result);
    if (!loom_type_is_vector(result_type)) {
      continue;
    }
    const loom_value_facts_t facts =
        loom_rewriter_value_facts(rewriter, result);
    loom_value_facts_t element = {0};
    loom_attribute_t attr = {0};
    if (!loom_vector_query_all_equal_element(&rewriter->fact_table->context,
                                             facts, &element) ||
        !loom_vector_facts_to_constant_attr(
            element, loom_type_element_type(result_type), &attr)) {
      continue;
    }
    loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_build_literal_splat(
        &rewriter->builder, attr, result_type, op->location, &replacement));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_copy_value_name(rewriter, result, replacement));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_replace_all_uses_with(rewriter, result, replacement));
    *out_changed = true;
  }
  if (*out_changed && loom_rewriter_is_trivially_dead(rewriter, op)) {
    return loom_rewriter_erase(rewriter, op);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Construction and access
//===----------------------------------------------------------------------===//

// A static projection depends only on values that already dominate the load.
// Narrow the read there even when its sole consumer follows a write or runs
// repeatedly in a nested region.
static iree_status_t loom_vector_canonicalize_load_projection(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_t* load,
    loom_type_t result_type, bool* out_changed) {
  if (!loom_vector_memory_load_projection(rewriter->module, load) ||
      loom_vector_value_is_workgroup_view(rewriter,
                                          loom_vector_load_view(load))) {
    return iree_ok_status();
  }
  if (loom_vector_slice_isa(op)) {
    // A rank-one prefix can use the low part of a native register for free.
    // Leave it to transfer selection. Elsewhere, take an aligned
    // power-of-two window without splitting it into smaller transfers.
    const uint8_t axis = loom_type_rank(result_type) - 1u;
    const uint64_t offset =
        loom_vector_slice_static_offsets(op).i64_array[axis];
    const uint64_t width = loom_type_dim_static_size_at(result_type, axis);
    if ((!axis && !offset) || !iree_math_is_power_of_two_i64(width) ||
        (offset & (width - 1u))) {
      return iree_ok_status();
    }
  }
  return loom_vector_memory_project_load(rewriter, load, op, out_changed);
}

static iree_status_t loom_vector_canonicalize_slice(loom_op_t* op,
                                                    loom_rewriter_t* rewriter,
                                                    bool* out_changed) {
  *out_changed = false;
  const loom_value_id_t result = loom_vector_slice_result(op);
  loom_value_id_t scalar_origin = LOOM_VALUE_ID_INVALID;
  if (loom_value_fact_table_query_uniform_element_origin(
          rewriter->fact_table, rewriter->module, result, &scalar_origin)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_splat(
        op, rewriter, scalar_origin,
        loom_module_value_type(rewriter->module, result)));
    *out_changed = true;
    return iree_ok_status();
  }
  const loom_value_id_t source = loom_vector_slice_source(op);
  const loom_type_t source_type =
      loom_module_value_type(rewriter->module, source);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_vector_slice_result(op));
  if (!loom_type_is_vector(source_type) || !loom_type_is_vector(result_type) ||
      loom_type_rank(source_type) != loom_type_rank(result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_normalize_coordinates(op, rewriter, out_changed));
  if (*out_changed || loom_vector_slice_offsets(op).count != 0) {
    return iree_ok_status();
  }

  loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, source);
  if (producer && loom_vector_load_isa(producer)) {
    return loom_vector_canonicalize_load_projection(op, rewriter, producer,
                                                    result_type, out_changed);
  }

  IREE_RETURN_IF_ERROR(
      loom_vector_project_regular_partition(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }

  return loom_vector_project_structure(op, rewriter, out_changed);
}

static loom_type_t loom_vector_concat_type_with_static_axis_extent(
    loom_type_t type, uint8_t axis, int64_t extent,
    uint64_t* dimension_storage) {
  uint8_t rank = loom_type_rank(type);
  uint8_t flags = rank <= 2 ? LOOM_TYPE_FLAG_INLINE_DIMS : 0;
  bool all_static = true;
  for (uint8_t i = 0; i < rank; ++i) {
    uint64_t dimension =
        i == axis ? loom_dim_pack_static(extent) : loom_type_dim(type, i);
    dimension_storage[i] = dimension;
    all_static &= !loom_dim_is_dynamic(dimension);
  }
  if (all_static) {
    flags |= LOOM_TYPE_FLAG_ALL_STATIC;
  }

  loom_type_t result_type = type;
  result_type.header =
      (type.header & ~(UINT32_C(0xF) << 20)) | ((uint32_t)flags << 20);
  result_type.dims[0] = 0;
  result_type.dims[1] = 0;
  if (rank <= 2) {
    for (uint8_t i = 0; i < rank; ++i) {
      result_type.dims[i] = dimension_storage[i];
    }
  } else {
    result_type.dims[0] = (uint64_t)(uintptr_t)dimension_storage;
  }
  return result_type;
}

static iree_status_t loom_vector_simplify_concat(loom_op_t* op,
                                                 loom_rewriter_t* rewriter,
                                                 bool build_pairs,
                                                 bool* out_changed) {
  *out_changed = false;
  loom_value_slice_t old_inputs = loom_vector_concat_inputs(op);
  if (old_inputs.count == 0) {
    return iree_ok_status();
  }

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type) ||
      !loom_type_is_vector(result_type)) {
    return iree_ok_status();
  }
  int64_t axis = loom_vector_concat_axis(op);
  if (axis < 0 || axis >= loom_type_rank(result_type)) {
    return iree_ok_status();
  }

  iree_host_size_t retained_count = 0;
  bool removed_empty_input = false;
  bool retained_extents_are_static = true;
  for (uint16_t i = 0; i < old_inputs.count; ++i) {
    loom_type_t input_type =
        loom_module_value_type(rewriter->module, old_inputs.values[i]);
    if (!loom_type_is_vector(input_type) ||
        axis >= loom_type_rank(input_type)) {
      return iree_ok_status();
    }
    if (!loom_type_dim_is_dynamic_at(input_type, (uint8_t)axis) &&
        loom_type_dim_static_size_at(input_type, (uint8_t)axis) == 0) {
      removed_empty_input = true;
      continue;
    }
    retained_extents_are_static &=
        !loom_type_dim_is_dynamic_at(input_type, (uint8_t)axis);
    ++retained_count;
  }

  loom_value_id_t* filtered_inputs = NULL;
  const loom_value_id_t* retained_inputs = old_inputs.values;
  if (removed_empty_input && retained_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, retained_count, sizeof(*filtered_inputs),
        (void**)&filtered_inputs));
    iree_host_size_t retained_index = 0;
    for (uint16_t i = 0; i < old_inputs.count; ++i) {
      loom_type_t input_type =
          loom_module_value_type(rewriter->module, old_inputs.values[i]);
      if (!loom_type_dim_is_dynamic_at(input_type, (uint8_t)axis) &&
          loom_type_dim_static_size_at(input_type, (uint8_t)axis) == 0) {
        continue;
      }
      filtered_inputs[retained_index++] = old_inputs.values[i];
    }
    retained_inputs = filtered_inputs;
  }

  if (retained_count == 1) {
    loom_type_t input_type =
        loom_module_value_type(rewriter->module, retained_inputs[0]);
    if (!loom_type_equal(input_type, result_type)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, retained_inputs[0]));
    *out_changed = true;
    return iree_ok_status();
  }
  if (retained_count == 0) {
    return iree_ok_status();
  }

  build_pairs &= retained_count > 2 && retained_extents_are_static;
  if (!build_pairs && !removed_empty_input) {
    return iree_ok_status();
  }
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  if (!build_pairs) {
    loom_op_t* replacement_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        &rewriter->builder, axis, retained_inputs, retained_count, result_type,
        op->location, &replacement_op));
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
        op, rewriter, replacement_op, value_checkpoint));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_value_id_t* value_storage = NULL;
  int64_t* extent_storage = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, 2 * retained_count, sizeof(*value_storage),
      (void**)&value_storage));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, 2 * retained_count, sizeof(*extent_storage),
      (void**)&extent_storage));
  loom_value_id_t* current_values = value_storage;
  loom_value_id_t* next_values = value_storage + retained_count;
  int64_t* current_extents = extent_storage;
  int64_t* next_extents = extent_storage + retained_count;
  int64_t retained_extent_sum = 0;
  for (iree_host_size_t i = 0; i < retained_count; ++i) {
    current_values[i] = retained_inputs[i];
    current_extents[i] = loom_type_dim_static_size_at(
        loom_module_value_type(rewriter->module, retained_inputs[i]),
        (uint8_t)axis);
    if (!iree_checked_add_i64(retained_extent_sum, current_extents[i],
                              &retained_extent_sum)) {
      return iree_ok_status();
    }
  }

  iree_host_size_t current_count = retained_count;
  loom_op_t* replacement_op = NULL;
  while (current_count > 1) {
    iree_host_size_t next_count = 0;
    for (iree_host_size_t i = 0; i < current_count; i += 2) {
      if (i + 1 == current_count) {
        next_values[next_count] = current_values[i];
        next_extents[next_count] = current_extents[i];
        ++next_count;
        continue;
      }

      const int64_t pair_extent = current_extents[i] + current_extents[i + 1];
      loom_type_t pair_type = result_type;
      uint64_t pair_dimensions[LOOM_TYPE_MAX_RANK];
      if (current_count > 2) {
        pair_type = loom_vector_concat_type_with_static_axis_extent(
            result_type, (uint8_t)axis, pair_extent, pair_dimensions);
      }
      loom_value_id_t pair_inputs[2] = {
          current_values[i],
          current_values[i + 1],
      };
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(
          &rewriter->builder, axis, pair_inputs, IREE_ARRAYSIZE(pair_inputs),
          pair_type, op->location, &replacement_op));
      next_values[next_count] = loom_vector_concat_result(replacement_op);
      next_extents[next_count] = pair_extent;
      ++next_count;
    }
    current_count = next_count;
    loom_value_id_t* swap_values = current_values;
    current_values = next_values;
    next_values = swap_values;
    int64_t* swap_extents = current_extents;
    current_extents = next_extents;
    next_extents = swap_extents;
  }
  IREE_ASSERT_EQ(current_extents[0], retained_extent_sum);

  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
      op, rewriter, replacement_op, value_checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_from_elements(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  loom_value_slice_t elements = loom_vector_from_elements_elements(op);
  if (elements.count == 0) {
    return iree_ok_status();
  }

  loom_value_id_t first_element = elements.values[0];
  bool all_elements_equal = true;
  for (uint16_t i = 1; i < elements.count; ++i) {
    if (elements.values[i] != first_element) {
      all_elements_equal = false;
      break;
    }
  }
  if (!all_elements_equal) {
    loom_value_facts_t element_facts = {0};
    const loom_value_id_t result = loom_vector_from_elements_result(op);
    if (!loom_vector_query_all_equal_element(
            &rewriter->fact_table->context,
            loom_rewriter_value_facts(rewriter, result), &element_facts) ||
        !loom_value_facts_is_exact(element_facts)) {
      return loom_vector_from_elements_fold_source(op, rewriter, out_changed);
    }
  }

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_splat(
      op, rewriter, first_element, result_type));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_iota(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  uint64_t lane_count = 0;
  if (!loom_type_is_vector(result_type) ||
      !loom_type_static_element_count(result_type, &lane_count) ||
      lane_count == 0 || lane_count > LOOM_VALUE_FACT_SMALL_STATIC_LANE_LIMIT) {
    return iree_ok_status();
  }

  loom_value_fact_vector_iota_t iota = {0};
  if (!loom_value_facts_query_vector_iota(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter, loom_vector_iota_result(op)),
          &iota)) {
    return iree_ok_status();
  }
  loom_value_facts_t lanes[LOOM_VALUE_FACT_SMALL_STATIC_LANE_LIMIT];
  for (uint64_t i = 0; i < lane_count; ++i) {
    lanes[i] = loom_value_fact_vector_iota_element(iota, i);
    if (!loom_value_facts_is_exact(lanes[i])) {
      return iree_ok_status();
    }
  }

  loom_type_t element_type =
      loom_type_scalar(loom_type_element_type(result_type));
  for (uint64_t i = 0; i < lane_count; ++i) {
    if (!loom_rewriter_can_materialize_constant(rewriter, lanes[i],
                                                element_type)) {
      return iree_ok_status();
    }
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* replacement_op = NULL;
  if (loom_scalar_type_is_integer(loom_type_element_type(result_type))) {
    int64_t values[LOOM_VALUE_FACT_SMALL_STATIC_LANE_LIMIT] = {0};
    for (uint64_t i = 0; i < lane_count; ++i) {
      const bool exact = loom_value_facts_as_exact_i64(lanes[i], &values[i]);
      IREE_ASSERT_TRUE(exact);
    }
    IREE_RETURN_IF_ERROR(loom_vector_constanti_build(
        &rewriter->builder, values, (iree_host_size_t)lane_count, result_type,
        op->location, &replacement_op));
  } else {
    loom_value_id_t elements[LOOM_VALUE_FACT_SMALL_STATIC_LANE_LIMIT] = {
        LOOM_VALUE_ID_INVALID};
    for (uint64_t i = 0; i < lane_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
          rewriter, lanes[i], element_type, op->location, &elements[i]));
    }
    IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
        &rewriter->builder, elements, (iree_host_size_t)lane_count, result_type,
        op->location, &replacement_op));
  }
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
      op, rewriter, replacement_op, value_checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

// A wide mask need not have per-lane facts for a single selected comparison
// to be known. Read each dense literal at that coordinate or reuse a uniform
// operand's element facts. Use the same proof as a scalar comparison.
static bool loom_vector_compare_lane(const loom_rewriter_t* rewriter,
                                     const loom_op_t* op, iree_host_size_t lane,
                                     bool* out_result) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_scalar_type_t element = loom_type_element_type(
      loom_module_value_type(rewriter->module, operands[0]));
  loom_value_facts_t facts[2];
  for (size_t i = 0; i < IREE_ARRAYSIZE(facts); ++i) {
    const loom_op_t* producer =
        loom_rewriter_value_defining_op(rewriter, operands[i]);
    if (producer && (loom_vector_constanti_isa(producer) ||
                     loom_vector_constantf_isa(producer))) {
      facts[i] = loom_vector_dense_literal_lane(producer, element, lane);
    } else {
      loom_value_fact_uniform_element_t uniform;
      if (!loom_value_facts_query_uniform_element(
              &rewriter->fact_table->context,
              loom_rewriter_value_facts(rewriter, operands[i]), &uniform)) {
        return false;
      }
      facts[i] = uniform.element;
    }
  }
  return loom_vector_cmpi_isa(op) ? loom_scalar_cmpi_result_from_facts(
                                        element, loom_vector_cmpi_predicate(op),
                                        &facts[0], &facts[1], out_result)
                                  : loom_scalar_cmpf_result_from_facts(
                                        element, loom_vector_cmpf_predicate(op),
                                        &facts[0], &facts[1], out_result);
}

static iree_status_t loom_vector_canonicalize_scalar_projection(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_t* source_def_op,
    loom_type_t source_type, loom_type_t result_type, bool* out_changed) {
  *out_changed = false;
  if (!loom_type_is_scalar(result_type)) {
    return iree_ok_status();
  }

  loom_attribute_t static_indices = loom_vector_extract_static_indices(op);
  if (static_indices.count != loom_type_rank(source_type)) {
    return iree_ok_status();
  }
  iree_host_size_t lane = 0;
  if (!loom_vector_static_ordinal_from_indices(
          source_type, static_indices.i64_array, &lane)) {
    return iree_ok_status();
  }

  if (!loom_vector_iota_isa(source_def_op)) {
    bool value;
    if (loom_vector_compare_lane(rewriter, source_def_op, lane, &value)) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_scalar_i64(
          op, rewriter, value, result_type));
      *out_changed = true;
    }
    return iree_ok_status();
  }

  loom_value_fact_vector_iota_t iota = {0};
  if (loom_value_facts_query_vector_iota(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter,
                                    loom_vector_iota_result(source_def_op)),
          &iota)) {
    int64_t value = 0;
    if (loom_value_facts_as_exact_i64(
            loom_value_fact_vector_iota_element(iota, lane), &value)) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_scalar_i64(
          op, rewriter, value, result_type));
      *out_changed = true;
      return iree_ok_status();
    }
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_iota_lane_symbolic(
      op, rewriter, loom_vector_iota_base(source_def_op),
      loom_vector_iota_step(source_def_op), lane, result_type, value_checkpoint,
      &replacement));
  if (replacement == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_vector_replace_single_result_with_value(op, rewriter, replacement));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_extract(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      bool* out_changed) {
  *out_changed = false;

  loom_value_id_t source = loom_vector_extract_source(op);
  loom_type_t source_type = loom_module_value_type(rewriter->module, source);
  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_vector_normalize_coordinates(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_vector_project_regular_partition(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }

  loom_op_t* source_def_op = loom_rewriter_value_defining_op(rewriter, source);
  if (!source_def_op) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_vector_project_structure(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  if (loom_vector_lane_bitcast_isa(rewriter->module, source_def_op,
                                   source_type) &&
      loom_type_is_scalar(result_type) &&
      loom_vector_extract_indices(op).count == 0 &&
      loom_type_is_all_static(source_type)) {
    // A static extraction from reinterpreted uniform lanes only needs the
    // original payload. In particular, a singleton tail can stay scalar.
    loom_value_id_t scalar = LOOM_VALUE_ID_INVALID;
    if (!loom_value_fact_table_query_uniform_element_origin(
            rewriter->fact_table, rewriter->module,
            loom_vector_bitcast_input(source_def_op), &scalar)) {
      return iree_ok_status();
    }
    const loom_type_t input_type =
        loom_module_value_type(rewriter->module, scalar);
    loom_builder_set_before(&rewriter->builder, op);
    const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* cast = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_bitcast_build(&rewriter->builder, scalar,
                                                   input_type, result_type,
                                                   op->location, &cast));
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
        op, rewriter, cast, checkpoint));
    *out_changed = true;
    return iree_ok_status();
  }
  if (loom_vector_iota_isa(source_def_op) ||
      loom_vector_cmpi_isa(source_def_op) ||
      loom_vector_cmpf_isa(source_def_op)) {
    return loom_vector_canonicalize_scalar_projection(
        op, rewriter, source_def_op, source_type, result_type, out_changed);
  }
  if (loom_vector_load_isa(source_def_op) &&
      loom_vector_extract_indices(op).count == 0) {
    return loom_vector_canonicalize_load_projection(op, rewriter, source_def_op,
                                                    result_type, out_changed);
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_insert(loom_op_t* op,
                                                     loom_rewriter_t* rewriter,
                                                     bool* out_changed) {
  IREE_RETURN_IF_ERROR(
      loom_vector_normalize_coordinates(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  return loom_vector_project_structure(op, rewriter, out_changed);
}

static iree_status_t loom_vector_canonicalize_shuffle(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      bool* out_changed) {
  *out_changed = false;

  loom_attribute_t source_lanes = loom_vector_shuffle_source_lanes(op);
  bool identity = true;
  for (uint16_t i = 0; i < source_lanes.count; ++i) {
    identity &= source_lanes.i64_array[i] == (int64_t)i;
  }

  loom_value_id_t source = loom_vector_shuffle_source(op);
  if (identity) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, source));
    *out_changed = true;
    return iree_ok_status();
  }
  const loom_op_t* source_def =
      loom_rewriter_value_defining_op(rewriter, source);
  if (source_def != NULL && loom_vector_shuffle_isa(source_def)) {
    const loom_attribute_t outer_lanes = loom_vector_shuffle_source_lanes(op);
    const loom_attribute_t inner_lanes =
        loom_vector_shuffle_source_lanes(source_def);
    if (outer_lanes.count != inner_lanes.count ||
        outer_lanes.count == 0) {
      return iree_ok_status();
    }
    int64_t* composed = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, outer_lanes.count, sizeof(*composed),
        (void**)&composed));
    bool composed_identity = true;
    for (uint16_t i = 0; i < outer_lanes.count; ++i) {
      const int64_t middle = outer_lanes.i64_array[i];
      if (middle < 0 || middle >= inner_lanes.count) {
        return iree_ok_status();
      }
      const int64_t lane = inner_lanes.i64_array[middle];
      if (lane < 0 || lane >= outer_lanes.count) {
        return iree_ok_status();
      }
      composed[i] = lane;
      composed_identity &= lane == (int64_t)i;
    }
    if (composed_identity) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
          op, rewriter, loom_vector_shuffle_source(source_def)));
      *out_changed = true;
      return iree_ok_status();
    }
    loom_builder_set_before(&rewriter->builder, op);
    const loom_value_id_t value_checkpoint =
        loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* replacement_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_shuffle_build(
        &rewriter->builder, composed, outer_lanes.count,
        loom_vector_shuffle_source(source_def),
        loom_module_value_type(rewriter->module, loom_vector_shuffle_result(op)),
        op->location, &replacement_op));
    loom_value_id_t replacement =
        loom_vector_shuffle_result(replacement_op);
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, &replacement, 1, value_checkpoint));
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, replacement));
    *out_changed = true;
    return iree_ok_status();
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Selection and comparison
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_canonicalize_select(loom_op_t* op,
                                                     loom_rewriter_t* rewriter,
                                                     bool* out_changed) {
  *out_changed = false;
  loom_value_id_t true_value = loom_vector_select_true_value(op);
  loom_value_id_t false_value = loom_vector_select_false_value(op);
  loom_value_id_t value = loom_select_forwarded_value(op, rewriter);
  if (value != LOOM_VALUE_ID_INVALID) {
    *out_changed = true;
    return loom_vector_replace_single_result_with_value(op, rewriter, value);
  }
  const loom_value_id_t condition = loom_vector_select_condition(op);
  loom_op_t* condition_def_op =
      loom_rewriter_value_defining_op(rewriter, condition);
  if (condition_def_op && loom_vector_splat_isa(condition_def_op)) {
    loom_type_t result_type =
        loom_module_value_type(rewriter->module, loom_vector_select_result(op));
    loom_builder_set_before(&rewriter->builder, op);
    loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* replacement_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_select_build(
        &rewriter->builder, loom_vector_splat_scalar(condition_def_op),
        true_value, false_value, result_type, op->location, &replacement_op));
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
        op, rewriter, replacement_op, value_checkpoint));
    *out_changed = true;
  }
  return iree_ok_status();
}

// Both integer extensions preserve whether a predicate is zero. Only the
// immediate producer participates; other integer vectors retain their test.
static loom_value_id_t loom_vector_extended_boolean_input(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id) {
  loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, value_id);
  if (!producer ||
      (!loom_vector_extui_isa(producer) && !loom_vector_extsi_isa(producer))) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_value_id_t input = loom_op_const_operands(producer)[0];
  return loom_type_element_type(loom_module_value_type(
             rewriter->module, input)) == LOOM_SCALAR_TYPE_I1
             ? input
             : LOOM_VALUE_ID_INVALID;
}

static iree_status_t loom_vector_canonicalize_extended_boolean_comparison(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  const uint8_t predicate = loom_vector_cmpi_predicate(op);
  if (predicate != LOOM_VECTOR_CMPI_PREDICATE_EQ &&
      predicate != LOOM_VECTOR_CMPI_PREDICATE_NE) {
    return iree_ok_status();
  }

  const loom_value_id_t lhs = loom_vector_cmpi_lhs(op);
  const loom_value_id_t rhs = loom_vector_cmpi_rhs(op);
  loom_value_id_t input = LOOM_VALUE_ID_INVALID;
  if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
    input = loom_vector_extended_boolean_input(rewriter, lhs);
  }
  if (input == LOOM_VALUE_ID_INVALID &&
      loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
    input = loom_vector_extended_boolean_input(rewriter, rhs);
  }
  if (input == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }

  if (predicate == LOOM_VECTOR_CMPI_PREDICATE_NE) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, input));
    *out_changed = true;
    return iree_ok_status();
  }

  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* one = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, 1, result_type, op->location, &one));
  loom_op_t* inverted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_xori_build(
      &rewriter->builder, input, loom_vector_splati_result(one), result_type,
      op->location, &inverted));
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
      op, rewriter, inverted, checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_comparison(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;

  loom_value_id_t lhs = loom_vector_cmpi_isa(op) ? loom_vector_cmpi_lhs(op)
                                                 : loom_vector_cmpf_lhs(op);
  loom_value_id_t rhs = loom_vector_cmpi_isa(op) ? loom_vector_cmpi_rhs(op)
                                                 : loom_vector_cmpf_rhs(op);
  bool value = false;
  bool has_result = loom_vector_cmpi_isa(op)
                        ? loom_rewriter_values_equal(rewriter, lhs, rhs) &&
                              loom_scalar_cmpi_same_value_result(
                                  loom_vector_cmpi_predicate(op), &value)
                        : loom_scalar_cmpf_constant_result(
                              loom_vector_cmpf_predicate(op),
                              loom_rewriter_value_identity(rewriter, lhs),
                              loom_rewriter_value_identity(rewriter, rhs),
                              loom_vector_cmpf_fastmath(op), &value);
  if (has_result) {
    loom_type_t result_type = {0};
    if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_constant_attr(
        op, rewriter, result_type, loom_attr_bool(value)));
    *out_changed = true;
    return iree_ok_status();
  }
  if (loom_vector_cmpi_isa(op)) {
    return loom_vector_canonicalize_extended_boolean_comparison(op, rewriter,
                                                                out_changed);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Lanewise arithmetic
//===----------------------------------------------------------------------===//

static bool loom_vector_fastmath_has_all(const loom_op_t* op, uint8_t flags) {
  return (op->instance_flags & flags) == flags;
}

static float loom_vector_divide_f32(float lhs, float rhs) { return lhs / rhs; }
static double loom_vector_divide_f64(double lhs, double rhs) {
  return lhs / rhs;
}

static iree_status_t loom_vector_canonicalize_subf(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  *out_changed = false;

  loom_value_id_t lhs = loom_vector_subf_lhs(op);
  loom_value_id_t rhs = loom_vector_subf_rhs(op);
  if (loom_vector_fastmath_has_all(op, LOOM_VECTOR_FASTMATHFLAGS_NSZ) &&
      loom_vector_value_is_all_exact_float(rewriter, rhs, 0.0)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    *out_changed = true;
    return iree_ok_status();
  }

  const uint8_t neg_flags =
      LOOM_VECTOR_FASTMATHFLAGS_NNAN | LOOM_VECTOR_FASTMATHFLAGS_NSZ;
  if (!loom_vector_fastmath_has_all(op, neg_flags) ||
      !loom_vector_value_is_all_exact_float(rewriter, lhs, 0.0)) {
    return iree_ok_status();
  }

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_negf(
      op, rewriter, loom_vector_subf_fastmath(op), rhs, result_type));
  *out_changed = true;
  return iree_ok_status();
}

static bool loom_vector_match_negf(const loom_rewriter_t* rewriter,
                                   loom_value_id_t value_id,
                                   loom_value_id_t* out_input) {
  loom_op_t* def_op = loom_rewriter_value_defining_op(rewriter, value_id);
  if (!def_op || !loom_vector_negf_isa(def_op)) {
    return false;
  }
  *out_input = loom_vector_negf_input(def_op);
  return true;
}

static iree_status_t loom_vector_replace_mulf_with_negated_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t input,
    double constant_value, loom_type_t result_type) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splatf_build(&rewriter->builder,
                                                -constant_value, result_type,
                                                op->location, &constant_op));
  loom_value_id_t negated_constant = loom_vector_splatf_result(constant_op);

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_mulf_build(
      &rewriter->builder, loom_vector_mulf_fastmath(op), input,
      negated_constant, result_type, op->location, &replacement_op));
  loom_value_id_t replacement = loom_vector_mulf_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_vector_canonicalize_addf(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_addf_build_contraction(op, rewriter, &value));
  *out_changed = value != LOOM_VALUE_ID_INVALID;
  return *out_changed
             ? loom_vector_replace_single_result_with_value(op, rewriter, value)
             : iree_ok_status();
}

static iree_status_t loom_vector_replace_divf_with_reciprocal_mulf(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    double divisor_value, loom_type_t result_type) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  const loom_scalar_type_t scalar_type = loom_type_element_type(result_type);
  loom_value_facts_t one_facts = loom_value_facts_exact_float(scalar_type, 1.0);
  loom_value_facts_t divisor_facts =
      loom_value_facts_exact_float(scalar_type, divisor_value);
  loom_value_facts_t reciprocal_facts = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(scalar_type, &one_facts, &divisor_facts,
                                     loom_vector_divide_f32,
                                     loom_vector_divide_f64, &reciprocal_facts);
  double reciprocal_value = 0.0;
  const bool has_reciprocal = loom_value_facts_as_exact_float(
      scalar_type, reciprocal_facts, &reciprocal_value);
  IREE_ASSERT(has_reciprocal);

  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splatf_build(&rewriter->builder,
                                                reciprocal_value, result_type,
                                                op->location, &constant_op));
  loom_value_id_t reciprocal = loom_vector_splatf_result(constant_op);

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_mulf_build(
      &rewriter->builder, loom_vector_divf_fastmath(op), lhs, reciprocal,
      result_type, op->location, &replacement_op));
  loom_value_id_t replacement = loom_vector_mulf_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_vector_canonicalize_mulf(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  loom_value_id_t lhs = loom_vector_mulf_lhs(op);
  loom_value_id_t rhs = loom_vector_mulf_rhs(op);
  if (loom_vector_value_is_all_exact_float(rewriter, lhs, 1.0)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, rhs));
    *out_changed = true;
    return iree_ok_status();
  }
  if (loom_vector_value_is_all_exact_float(rewriter, rhs, 1.0)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_value_id_t negated_input = LOOM_VALUE_ID_INVALID;
  double constant_value = 0.0;
  if (loom_vector_match_negf(rewriter, lhs, &negated_input) &&
      loom_vector_query_all_exact_float(rewriter, rhs, &constant_value)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_mulf_with_negated_constant(
        op, rewriter, negated_input, constant_value, result_type));
    *out_changed = true;
    return iree_ok_status();
  }
  if (loom_vector_match_negf(rewriter, rhs, &negated_input) &&
      loom_vector_query_all_exact_float(rewriter, lhs, &constant_value)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_mulf_with_negated_constant(
        op, rewriter, negated_input, constant_value, result_type));
    *out_changed = true;
    return iree_ok_status();
  }

  const uint8_t zero_flags = LOOM_VECTOR_FASTMATHFLAGS_NNAN |
                             LOOM_VECTOR_FASTMATHFLAGS_NINF |
                             LOOM_VECTOR_FASTMATHFLAGS_NSZ;
  if (loom_vector_fastmath_has_all(op, zero_flags) &&
      (loom_vector_value_is_all_exact_float(rewriter, lhs, 0.0) ||
       loom_vector_value_is_all_exact_float(rewriter, rhs, 0.0))) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_constant_attr(
        op, rewriter, result_type, loom_attr_f64(0.0)));
    *out_changed = true;
    return iree_ok_status();
  }

  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_divf(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  loom_value_id_t lhs = loom_vector_divf_lhs(op);
  loom_value_id_t rhs = loom_vector_divf_rhs(op);
  if (loom_vector_value_is_all_exact_float(rewriter, rhs, 1.0)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    *out_changed = true;
    return iree_ok_status();
  }
  if (!loom_vector_fastmath_has_all(op, LOOM_VECTOR_FASTMATHFLAGS_ARCP)) {
    return iree_ok_status();
  }

  double divisor_value = 0.0;
  if (loom_vector_query_all_exact_float(rewriter, rhs, &divisor_value)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_divf_with_reciprocal_mulf(
        op, rewriter, lhs, divisor_value, result_type));
    *out_changed = true;
    return iree_ok_status();
  }
  return iree_ok_status();
}

static bool loom_vector_unsigned_remainder_is_identity(
    loom_rewriter_t* rewriter, const loom_value_id_t* operands,
    loom_scalar_type_t element_type) {
  const loom_fact_context_t* context = &rewriter->fact_table->context;
  loom_value_facts_t uniform[2];
  loom_value_fact_small_static_lanes_t elements[2] = {{0}};
  for (uint32_t i = 0; i < 2; ++i) {
    const loom_value_facts_t facts =
        loom_rewriter_value_facts(rewriter, operands[i]);
    if (loom_value_facts_query_all_equal_element(context, facts, &uniform[i])) {
      elements[i].lanes = &uniform[i];
      elements[i].count = 1;
    } else if (!loom_value_facts_query_small_static_lanes(context, facts,
                                                          &elements[i])) {
      return false;
    }
    if (elements[i].count == 0) {
      // Verified operand shapes agree; an empty result is the empty dividend.
      return true;
    }
  }
  const int32_t bit_count = loom_scalar_type_bitwidth(element_type);
  const iree_host_size_t count = iree_max(elements[0].count, elements[1].count);
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (!loom_value_facts_remui_is_identity(
            elements[0].lanes[elements[0].count == 1 ? 0 : i],
            elements[1].lanes[elements[1].count == 1 ? 0 : i], bit_count)) {
      return false;
    }
  }
  return true;
}

// Integer extrema and Boolean arithmetic share the reduction algebra.
// Subtraction is an additive combining operation only modulo two.
static loom_combining_kind_t loom_vector_integer_arithmetic_kind(
    loom_op_kind_t kind) {
  switch (kind) {
    case LOOM_OP_VECTOR_ADDI:
    case LOOM_OP_VECTOR_SUBI:
      return LOOM_COMBINING_KIND_ADDI;
    case LOOM_OP_VECTOR_MULI:
      return LOOM_COMBINING_KIND_MULI;
    default:
      return loom_integer_extremum_kind(kind);
  }
}

// (x << L) >>u R extracts static 32-bit lanes [R-L, 32-L) with zero
// extension; the arithmetic form sign-extends the same field. Wider and
// dynamic-shape carriers keep the shifts for target selection.
static iree_status_t loom_vector_canonicalize_shifted_bitfield(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  if ((!loom_vector_shrsi_isa(op) && !loom_vector_shrui_isa(op)) ||
      op->instance_flags != 0) {
    return iree_ok_status();
  }
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_op_const_results(op)[0]);
  if (!loom_type_is_all_static(result_type)) {
    return iree_ok_status();
  }
  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (bit_count != 32) {
    return iree_ok_status();
  }
  int64_t right_shift = 0;
  if (!loom_vector_query_all_exact_i64(rewriter, loom_op_const_operands(op)[1],
                                       &right_shift) ||
      right_shift <= 0 || right_shift >= bit_count) {
    return iree_ok_status();
  }
  const loom_value_id_t shifted = loom_op_const_operands(op)[0];
  const loom_op_t* left_op =
      loom_rewriter_value_defining_op(rewriter, shifted);
  if (!left_op || !loom_vector_shli_isa(left_op) ||
      left_op->instance_flags != 0) {
    return iree_ok_status();
  }
  int64_t left_shift = 0;
  if (!loom_vector_query_all_exact_i64(
          rewriter, loom_op_const_operands(left_op)[1], &left_shift) ||
      left_shift <= 0 || left_shift > right_shift) {
    return iree_ok_status();
  }
  const loom_value_id_t source = loom_op_const_operands(left_op)[0];
  if (!loom_type_equal(loom_module_value_type(rewriter->module, source),
                       result_type)) {
    return iree_ok_status();
  }
  const int64_t offset = right_shift - left_shift;
  const int64_t width = bit_count - right_shift;
  if (width <= 0 || offset < 0 || offset + width > bit_count) {
    return iree_ok_status();
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* extract_op = NULL;
  const bool signed_extract = loom_vector_shrsi_isa(op);
  if (signed_extract) {
    IREE_RETURN_IF_ERROR(loom_vector_bitfield_extracts_build(
        &rewriter->builder, source, offset, width, result_type, op->location,
        &extract_op));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_bitfield_extractu_build(
        &rewriter->builder, source, offset, width, result_type, op->location,
        &extract_op));
  }
  loom_value_id_t replacement =
      signed_extract ? loom_vector_bitfield_extracts_result(extract_op)
                     : loom_vector_bitfield_extractu_result(extract_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
      op, rewriter, replacement));
  *out_changed = true;
  return iree_ok_status();
}

// Extracts the non-constant operand when an ANDI applies |expected_mask|.
static bool loom_vector_match_andi_mask(const loom_rewriter_t* rewriter,
                                        const loom_op_t* op,
                                        int32_t bit_count,
                                        uint64_t expected_mask,
                                        loom_value_id_t* out_value) {
  if (!op || !loom_vector_andi_isa(op) || op->instance_flags != 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  uint64_t bits = 0;
  if (loom_vector_query_all_exact_raw_bits(rewriter, operands[0], bit_count,
                                           &bits) &&
      bits == expected_mask) {
    *out_value = operands[1];
    return true;
  }
  if (loom_vector_query_all_exact_raw_bits(rewriter, operands[1], bit_count,
                                           &bits) &&
      bits == expected_mask) {
    *out_value = operands[0];
    return true;
  }
  return false;
}

// Matches one side of a bitfield-clearing OR: (base & ~target_mask).
static bool loom_vector_match_bitfield_base(const loom_rewriter_t* rewriter,
                                            loom_value_id_t value,
                                            int32_t bit_count,
                                            loom_value_id_t* out_base,
                                            uint64_t* out_target_mask,
                                            int64_t* out_offset,
                                            int64_t* out_width) {
  const loom_op_t* and_op = loom_rewriter_value_defining_op(rewriter, value);
  if (!and_op || !loom_vector_andi_isa(and_op) ||
      and_op->instance_flags != 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(and_op);
  loom_value_id_t base = LOOM_VALUE_ID_INVALID;
  uint64_t clear_mask = 0;
  if (loom_vector_query_all_exact_raw_bits(rewriter, operands[0], bit_count,
                                           &clear_mask)) {
    base = operands[1];
  } else if (loom_vector_query_all_exact_raw_bits(
                 rewriter, operands[1], bit_count, &clear_mask)) {
    base = operands[0];
  } else {
    return false;
  }
  const uint64_t all_ones = bit_count == 32 ? UINT32_MAX : UINT64_MAX;
  const uint64_t target_mask = (~clear_mask) & all_ones;
  if (target_mask == 0) {
    return false;
  }
  const int trailing =
      iree_math_count_trailing_zeros_u32((uint32_t)target_mask);
  const uint64_t contiguous = target_mask >> trailing;
  if (contiguous == 0 || (contiguous & (contiguous + 1)) != 0) {
    return false;
  }
  const int64_t width = (int64_t)iree_math_floor_log2_u64(contiguous) + 1;
  if (trailing + width > bit_count) {
    return false;
  }
  *out_base = base;
  *out_target_mask = target_mask;
  *out_offset = trailing;
  *out_width = width;
  return true;
}

// Matches (field << offset) with an exact shift amount.
static bool loom_vector_match_shli_offset(const loom_rewriter_t* rewriter,
                                          loom_value_id_t value,
                                          int64_t expected_offset,
                                          loom_value_id_t* out_field) {
  const loom_op_t* shift_op = loom_rewriter_value_defining_op(rewriter, value);
  if (!shift_op || !loom_vector_shli_isa(shift_op) ||
      shift_op->instance_flags != 0) {
    return false;
  }
  int64_t amount = 0;
  if (!loom_vector_query_all_exact_i64(
          rewriter, loom_op_const_operands(shift_op)[1], &amount) ||
      amount != expected_offset) {
    return false;
  }
  *out_field = loom_op_const_operands(shift_op)[0];
  return true;
}

// Matches the field side of a bitfield-clearing OR in either the
// ((field & low_mask) << offset) or ((field << offset) & target_mask) form.
static bool loom_vector_match_bitfield_field(
    const loom_rewriter_t* rewriter, loom_value_id_t value, int32_t bit_count,
    uint64_t target_mask, int64_t offset, int64_t width,
    loom_value_id_t* out_field) {
  const loom_op_t* op = loom_rewriter_value_defining_op(rewriter, value);
  if (!op) {
    return false;
  }
  // ((field << offset) & target_mask), or (field & low_mask) at offset zero.
  loom_value_id_t shifted = LOOM_VALUE_ID_INVALID;
  if (loom_vector_match_andi_mask(rewriter, op, bit_count, target_mask,
                                  &shifted)) {
    if (offset == 0) {
      *out_field = shifted;
      return true;
    }
    return loom_vector_match_shli_offset(rewriter, shifted, offset, out_field);
  }
  // ((field & low_mask) << offset).
  if (!loom_vector_shli_isa(op) || op->instance_flags != 0) {
    return false;
  }
  int64_t amount = 0;
  if (!loom_vector_query_all_exact_i64(rewriter,
                                       loom_op_const_operands(op)[1], &amount) ||
      amount != offset || offset == 0) {
    return false;
  }
  const uint64_t low_mask =
      iree_math_mask_low_bits_u64(UINT64_MAX, (int32_t)width);
  return loom_vector_match_andi_mask(rewriter,
                                     loom_rewriter_value_defining_op(
                                         rewriter, loom_op_const_operands(op)[0]),
                                     bit_count, low_mask, out_field);
}

// Folds a masked clear-and-insert OR into vector.bitfield.insert. Only
// static 32-bit vectors form the idiom; wider and dynamic carriers keep the
// explicit bitwise operations.
static iree_status_t loom_vector_canonicalize_bitfield_insert(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  if (!loom_vector_ori_isa(op) || op->instance_flags != 0) {
    return iree_ok_status();
  }
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_op_const_results(op)[0]);
  if (!loom_type_is_all_static(result_type) ||
      loom_scalar_type_bitwidth(loom_type_element_type(result_type)) != 32) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (int order = 0; order < 2; ++order) {
    const loom_value_id_t base_value = operands[order];
    const loom_value_id_t field_value = operands[1 - order];
    loom_value_id_t base = LOOM_VALUE_ID_INVALID;
    uint64_t target_mask = 0;
    int64_t offset = 0;
    int64_t width = 0;
    if (!loom_vector_match_bitfield_base(rewriter, base_value, 32, &base,
                                         &target_mask, &offset, &width)) {
      continue;
    }
    loom_value_id_t field = LOOM_VALUE_ID_INVALID;
    if (!loom_vector_match_bitfield_field(rewriter, field_value, 32,
                                          target_mask, offset, width, &field)) {
      continue;
    }
    if (!loom_type_equal(loom_module_value_type(rewriter->module, base),
                         result_type) ||
        loom_scalar_type_bitwidth(loom_type_element_type(
            loom_module_value_type(rewriter->module, field))) < width) {
      continue;
    }
    loom_builder_set_before(&rewriter->builder, op);
    const loom_value_id_t value_checkpoint =
        loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* insert_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_bitfield_insert_build(
        &rewriter->builder, field, base, offset, width, result_type,
        op->location, &insert_op));
    loom_value_id_t replacement =
        loom_vector_bitfield_insert_result(insert_op);
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, &replacement, 1, value_checkpoint));
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, replacement));
    *out_changed = true;
    return iree_ok_status();
  }
  return iree_ok_status();
}

// Integer multiply-add identities mirror the scalar fmai rules and preserve
// the authored overflow flags on the replacement operation.
static iree_status_t loom_vector_canonicalize_fmai(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  const loom_value_id_t a = loom_vector_fmai_a(op);
  const loom_value_id_t b = loom_vector_fmai_b(op);
  const loom_value_id_t c = loom_vector_fmai_c(op);
  if (loom_vector_value_is_all_exact_i64(rewriter, a, 0) ||
      loom_vector_value_is_all_exact_i64(rewriter, b, 0)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, c));
    *out_changed = true;
    return iree_ok_status();
  }
  const uint8_t overflow = loom_vector_fmai_overflow(op);
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_fmai_result(op));
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* replacement_op = NULL;
  if (loom_vector_value_is_all_exact_i64(rewriter, c, 0)) {
    IREE_RETURN_IF_ERROR(loom_vector_muli_build(
        &rewriter->builder, overflow, a, b, result_type, op->location,
        &replacement_op));
  } else if (loom_vector_value_is_all_exact_i64(rewriter, a, 1)) {
    IREE_RETURN_IF_ERROR(loom_vector_addi_build(
        &rewriter->builder, overflow, b, c, result_type, op->location,
        &replacement_op));
  } else if (loom_vector_value_is_all_exact_i64(rewriter, b, 1)) {
    IREE_RETURN_IF_ERROR(loom_vector_addi_build(
        &rewriter->builder, overflow, a, c, result_type, op->location,
        &replacement_op));
  } else {
    return iree_ok_status();
  }
  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
      op, rewriter, replacement));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_binary_identity(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_vector_canonicalize_shifted_bitfield(
      op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_canonicalize_bitfield_insert(
      op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  loom_scalar_type_t element_type = loom_type_element_type(result_type);
  int64_t all_ones = loom_vector_integer_all_ones(element_type);

  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_value_id_t lhs = operands[0];
  loom_value_id_t rhs = operands[1];
  if ((op->kind == LOOM_OP_VECTOR_ANDI || op->kind == LOOM_OP_VECTOR_ORI) &&
      lhs == rhs) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  switch (op->kind) {
    case LOOM_OP_VECTOR_MINSI:
    case LOOM_OP_VECTOR_MAXSI:
    case LOOM_OP_VECTOR_MINUI:
    case LOOM_OP_VECTOR_MAXUI:
      replacement = loom_integer_extremum_forwarded_value(
          op, rewriter, result_type, loom_integer_extremum_kind(op->kind));
      break;
    case LOOM_OP_VECTOR_REMUI:
      if (loom_vector_unsigned_remainder_is_identity(rewriter, operands,
                                                     element_type)) {
        replacement = lhs;
      }
      break;
    case LOOM_OP_VECTOR_ADDI:
    case LOOM_OP_VECTOR_ORI:
      if (loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
        replacement = rhs;
      }
      if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
        replacement = lhs;
      }
      break;
    case LOOM_OP_VECTOR_SUBI:
    case LOOM_OP_VECTOR_SHLI:
    case LOOM_OP_VECTOR_SHRSI:
    case LOOM_OP_VECTOR_SHRUI:
      if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
        replacement = lhs;
      }
      break;
    case LOOM_OP_VECTOR_MULI:
      if (loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
        replacement = lhs;
      }
      if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
        replacement = rhs;
      }
      if (replacement == LOOM_VALUE_ID_INVALID &&
          loom_vector_value_is_all_exact_i64(rewriter, lhs, 1)) {
        replacement = rhs;
      }
      if (replacement == LOOM_VALUE_ID_INVALID &&
          loom_vector_value_is_all_exact_i64(rewriter, rhs, 1)) {
        replacement = lhs;
      }
      break;
    case LOOM_OP_VECTOR_ANDI:
      if (loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
        replacement = lhs;
      }
      if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
        replacement = rhs;
      }
      if (replacement == LOOM_VALUE_ID_INVALID &&
          loom_vector_value_is_all_exact_i64(rewriter, lhs, all_ones)) {
        replacement = rhs;
      }
      if (replacement == LOOM_VALUE_ID_INVALID &&
          loom_vector_value_is_all_exact_i64(rewriter, rhs, all_ones)) {
        replacement = lhs;
      }
      break;
    case LOOM_OP_VECTOR_XORI:
      if (loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
        replacement = rhs;
      }
      if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 0)) {
        replacement = lhs;
      }
      break;
    default:
      break;
  }

  if (replacement != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, replacement));
    *out_changed = true;
    return iree_ok_status();
  }

  if ((op->kind == LOOM_OP_VECTOR_SUBI || op->kind == LOOM_OP_VECTOR_XORI) &&
      loom_rewriter_values_equal(rewriter, lhs, rhs)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_integer_zero(
        op, rewriter, result_type));
    *out_changed = true;
    return iree_ok_status();
  }

  // (x >> offset) & mask recovers one unsigned bitfield. An arithmetic shift
  // keeps the same low bits; mask width and offset keep the field in range.
  const int32_t bit_count = loom_scalar_type_bitwidth(element_type);
  if (op->kind == LOOM_OP_VECTOR_ANDI && bit_count == 32 &&
      loom_type_is_all_static(result_type)) {
    loom_value_id_t shift_value = LOOM_VALUE_ID_INVALID;
    int64_t mask_value = 0;
    if (loom_vector_query_all_exact_i64(rewriter, lhs, &mask_value) &&
        mask_value > 0) {
      shift_value = rhs;
    } else if (loom_vector_query_all_exact_i64(rewriter, rhs, &mask_value) &&
               mask_value > 0) {
      shift_value = lhs;
    }
    const uint64_t extract_mask = (uint64_t)mask_value;
    if (shift_value != LOOM_VALUE_ID_INVALID &&
        (extract_mask & (extract_mask + 1)) == 0) {
      const int64_t width =
          (int64_t)iree_math_floor_log2_u64(extract_mask) + 1;
      const loom_op_t* shift_op =
          loom_rewriter_value_defining_op(rewriter, shift_value);
      int64_t offset = 0;
      if (width < bit_count && shift_op != NULL &&
          (loom_vector_shrui_isa(shift_op) ||
           loom_vector_shrsi_isa(shift_op)) &&
          loom_vector_query_all_exact_i64(
              rewriter, loom_op_const_operands(shift_op)[1], &offset) &&
          offset > 0 && offset < bit_count && offset <= bit_count - width) {
        const loom_value_id_t source = loom_op_const_operands(shift_op)[0];
        if (loom_type_equal(loom_module_value_type(rewriter->module, source),
                            result_type)) {
          loom_builder_set_before(&rewriter->builder, op);
          const loom_value_id_t value_checkpoint =
              loom_rewriter_value_checkpoint(rewriter);
          loom_op_t* extract_op = NULL;
          IREE_RETURN_IF_ERROR(loom_vector_bitfield_extractu_build(
              &rewriter->builder, source, offset, width, result_type,
              op->location, &extract_op));
          loom_value_id_t extracted =
              loom_vector_bitfield_extractu_result(extract_op);
          IREE_RETURN_IF_ERROR(
              loom_rewriter_preserve_result_names_on_new_values(
                  rewriter, op, &extracted, 1, value_checkpoint));
          IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
              op, rewriter, extracted));
          *out_changed = true;
          return iree_ok_status();
        }
      }
    }
  }

  if (element_type == LOOM_SCALAR_TYPE_I1 && !op->instance_flags) {
    const loom_combining_kind_t kind =
        loom_vector_integer_arithmetic_kind(op->kind);
    if (kind != LOOM_COMBINING_KIND_COUNT_) {
      loom_builder_set_before(&rewriter->builder, op);
      IREE_RETURN_IF_ERROR(loom_vector_combining_build(
          &rewriter->builder, kind, /*fastmath_flags=*/0, lhs, rhs, result_type,
          op->location, &replacement));
      IREE_RETURN_IF_ERROR(loom_rewriter_copy_value_name(
          rewriter, loom_op_const_results(op)[0], replacement));
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
          op, rewriter, replacement));
      *out_changed = true;
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Integer division and remainder
//===----------------------------------------------------------------------===//

// True when every lane of |value_id| carries |predicate|. A uniform element
// covers symbolic splats; otherwise each small static lane must carry it.
static bool loom_vector_uniform_lanes_satisfy(
    const loom_rewriter_t* rewriter, loom_value_id_t value_id,
    bool (*predicate)(loom_value_facts_t)) {
  if (!rewriter->fact_table) {
    return false;
  }
  const loom_fact_context_t* context = &rewriter->fact_table->context;
  const loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_value_fact_uniform_element_t uniform = {0};
  if (loom_value_facts_query_uniform_element(context, facts, &uniform)) {
    return predicate(uniform.element);
  }
  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(context, facts, &lanes) ||
      lanes.count == 0) {
    return false;
  }
  for (iree_host_size_t i = 0; i < lanes.count; ++i) {
    if (!predicate(lanes.lanes[i])) {
      return false;
    }
  }
  return true;
}

static bool loom_vector_lanes_are_non_zero(const loom_rewriter_t* rewriter,
                                           loom_value_id_t value_id) {
  return loom_vector_uniform_lanes_satisfy(rewriter, value_id,
                                           loom_value_facts_is_non_zero);
}

static bool loom_vector_lanes_are_non_negative(const loom_rewriter_t* rewriter,
                                               loom_value_id_t value_id) {
  return loom_vector_uniform_lanes_satisfy(
      rewriter, value_id, loom_value_facts_is_non_negative);
}

// Replaces the result of |op| with a splat of |value|.
static iree_status_t loom_vector_replace_single_result_with_i64_splat(
    loom_op_t* op, loom_rewriter_t* rewriter, int64_t value,
    loom_type_t result_type) {
  const loom_attribute_t attr =
      loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_I1
          ? loom_attr_bool(value != 0)
          : loom_attr_i64(value);
  return loom_vector_replace_single_result_with_constant_attr(
      op, rewriter, result_type, attr);
}

// Builds the negation of an integer vector. Narrow lanes use an explicit
// zero subtraction so the result stays on the supported binary path.
static iree_status_t loom_vector_build_integer_negation(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_type_t result_type,
    loom_value_id_t input, loom_value_id_t* out_result) {
  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (bit_count >= 32) {
    loom_op_t* negate_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_negi_build(
        &rewriter->builder, input, result_type, op->location, &negate_op));
    *out_result = loom_vector_negi_result(negate_op);
    return iree_ok_status();
  }
  loom_op_t* zero_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, 0, result_type, op->location, &zero_op));
  loom_op_t* subtract_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_subi_build(
      &rewriter->builder, /*instance_flags=*/0, loom_vector_splati_result(zero_op),
      input, result_type, op->location, &subtract_op));
  *out_result = loom_vector_subi_result(subtract_op);
  return iree_ok_status();
}

// Forwards the result of |op| to |replacement|, which was built after
// |checkpoint|, and moves the result names with it.
static iree_status_t loom_vector_forward_division_result(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t replacement,
    loom_value_id_t checkpoint) {
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  return loom_vector_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

// Rewrites floor and ceiling division into truncating division plus a
// predicate-selected adjustment. Positive power-of-two floor divisors use one
// arithmetic shift, including floor rounding for negative dividends.
static iree_status_t loom_vector_canonicalize_rounding_division(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  const bool is_floor = loom_vector_floordivsi_isa(op);
  const bool is_signed = is_floor || loom_vector_ceildivsi_isa(op);
  const bool is_ceil = !is_floor;
  const loom_value_id_t lhs = loom_op_const_operands(op)[0];
  const loom_value_id_t rhs = loom_op_const_operands(op)[1];
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_op_const_results(op)[0]);
  if (is_floor && is_signed) {
    int64_t divisor = 0;
    if (loom_vector_query_all_exact_i64(rewriter, rhs, &divisor) &&
        divisor > 1 &&
        ((uint64_t)divisor & ((uint64_t)divisor - 1)) == 0) {
      loom_builder_set_before(&rewriter->builder, op);
      const loom_value_id_t checkpoint =
          loom_rewriter_value_checkpoint(rewriter);
      loom_op_t* shift_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_splati_build(
          &rewriter->builder,
          (int64_t)iree_math_floor_log2_u64((uint64_t)divisor), result_type,
          op->location, &shift_op));
      loom_op_t* shift_right_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_shrsi_build(
          &rewriter->builder, lhs, loom_vector_splati_result(shift_op),
          result_type, op->location, &shift_right_op));
      IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
          op, rewriter, loom_vector_shrsi_result(shift_right_op), checkpoint));
      *out_changed = true;
      return iree_ok_status();
    }
  }
  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (bit_count <= 1) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_types[2] = {result_type, result_type};
  loom_op_t* divrem_op = NULL;
  if (is_signed) {
    IREE_RETURN_IF_ERROR(loom_vector_divremsi_build(
        &rewriter->builder, lhs, rhs, result_types, op->location,
        &divrem_op));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_divremui_build(
        &rewriter->builder, lhs, rhs, result_types, op->location,
        &divrem_op));
  }
  const loom_value_id_t quotient = loom_op_const_results(divrem_op)[0];
  const loom_value_id_t remainder = loom_op_const_results(divrem_op)[1];
  loom_op_t* zero_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, 0, result_type, op->location, &zero_op));
  const loom_value_id_t zero = loom_vector_splati_result(zero_op);
  const loom_type_t predicate_type = loom_vector_predicate_type(result_type);
  loom_op_t* nonzero_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      &rewriter->builder, LOOM_VECTOR_CMPI_PREDICATE_NE, remainder, zero,
      result_type, predicate_type, op->location, &nonzero_op));
  loom_value_id_t condition = loom_vector_cmpi_result(nonzero_op);
  if (is_signed) {
    loom_op_t* signs_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_xori_build(
        &rewriter->builder, remainder, rhs, result_type, op->location,
        &signs_op));
    loom_op_t* sign_test_op = NULL;
    const loom_vector_cmpi_predicate_t predicate =
        is_ceil ? LOOM_VECTOR_CMPI_PREDICATE_SGE
                : LOOM_VECTOR_CMPI_PREDICATE_SLT;
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        &rewriter->builder, predicate, loom_vector_xori_result(signs_op), zero,
        result_type, predicate_type, op->location, &sign_test_op));
    loom_op_t* and_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_andi_build(
        &rewriter->builder, condition, loom_vector_cmpi_result(sign_test_op),
        predicate_type, op->location, &and_op));
    condition = loom_vector_andi_result(and_op);
  }
  loom_op_t* adjustment_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extui_build(
      &rewriter->builder, condition, predicate_type, result_type,
      op->location, &adjustment_op));
  loom_op_t* result_op = NULL;
  if (is_ceil) {
    IREE_RETURN_IF_ERROR(loom_vector_addi_build(
        &rewriter->builder, /*instance_flags=*/0, quotient,
        loom_vector_extui_result(adjustment_op), result_type, op->location,
        &result_op));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_subi_build(
        &rewriter->builder, /*instance_flags=*/0, quotient,
        loom_vector_extui_result(adjustment_op), result_type, op->location,
        &result_op));
  }
  IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
      op, rewriter, loom_op_const_results(result_op)[0], checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

static bool loom_vector_query_signed_power_of_two_divisor(
    const loom_rewriter_t* rewriter, loom_type_t result_type,
    loom_value_id_t divisor_value, int64_t* out_shift, int64_t* out_mask,
    bool* out_negate) {
  const int32_t bit_count = loom_scalar_type_bitwidth(
      loom_type_element_type(result_type));
  if (bit_count != 8 && bit_count != 16 && bit_count != 32 &&
      bit_count != 64) {
    return false;
  }
  int64_t divisor = 0;
  if (!loom_vector_query_all_exact_i64(rewriter, divisor_value, &divisor) ||
      divisor == 0 || divisor == 1 || divisor == -1) {
    return false;
  }
  const bool negate = divisor < 0;
  const uint64_t magnitude = negate
                                 ? (uint64_t)(-(divisor + 1)) + 1
                                 : (uint64_t)divisor;
  if ((magnitude & (magnitude - 1)) != 0) {
    return false;
  }
  const int64_t shift = (int64_t)iree_math_floor_log2_u64(magnitude);
  if (shift <= 0 || shift >= bit_count ||
      magnitude > (UINT64_C(1) << (bit_count - 1))) {
    return false;
  }
  *out_shift = shift;
  *out_mask = (int64_t)(magnitude - 1);
  *out_negate = negate;
  return true;
}

static iree_status_t loom_vector_build_signed_power_of_two_quotient(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_type_t result_type,
    loom_value_id_t lhs, int64_t bit_count, int64_t shift, int64_t mask,
    loom_value_id_t* out_quotient, loom_value_id_t* out_shift) {
  loom_op_t* sign_shift_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, bit_count - 1, result_type, op->location,
      &sign_shift_op));
  loom_op_t* sign_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_shrsi_build(
      &rewriter->builder, lhs, loom_vector_splati_result(sign_shift_op),
      result_type, op->location, &sign_op));
  loom_op_t* mask_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, mask, result_type, op->location, &mask_op));
  loom_op_t* bias_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(
      &rewriter->builder, loom_vector_shrsi_result(sign_op),
      loom_vector_splati_result(mask_op), result_type, op->location,
      &bias_op));
  loom_op_t* biased_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(
      &rewriter->builder, /*instance_flags=*/0, lhs,
      loom_vector_andi_result(bias_op), result_type, op->location,
      &biased_op));
  loom_op_t* shift_value_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, shift, result_type, op->location, &shift_value_op));
  loom_op_t* quotient_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_shrsi_build(
      &rewriter->builder, loom_vector_addi_result(biased_op),
      loom_vector_splati_result(shift_value_op), result_type, op->location,
      &quotient_op));
  *out_quotient = loom_vector_shrsi_result(quotient_op);
  *out_shift = loom_vector_splati_result(shift_value_op);
  return iree_ok_status();
}

// Reduces a lanewise integer division or remainder with a uniform divisor to
// an identity, a cheaper operation or its unsigned form. The guards match the
// scalar rules: a quotient by itself needs a nonzero lane and a zero dividend
// needs a nonzero divisor.
static iree_status_t loom_vector_canonicalize_integer_division(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t lhs = operands[0];
  const loom_value_id_t rhs = operands[1];
  const bool is_remainder =
      op->kind == LOOM_OP_VECTOR_REMUI || op->kind == LOOM_OP_VECTOR_REMSI;
  const bool is_signed =
      op->kind == LOOM_OP_VECTOR_DIVSI || op->kind == LOOM_OP_VECTOR_REMSI;
  const bool divisor_is_non_zero =
      loom_vector_lanes_are_non_zero(rewriter, rhs);
  const int64_t identity = is_remainder ? 0 : 1;
  loom_value_id_t checkpoint = LOOM_VALUE_ID_INVALID;
  loom_op_t* replacement_op = NULL;
  loom_op_t* constant_op = NULL;

  // x / x -> 1 and x % x -> 0 once a zero divisor lane is excluded.
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (divisor_is_non_zero ||
       loom_vector_lanes_are_non_zero(rewriter, lhs))) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_i64_splat(
        op, rewriter, identity, result_type));
    *out_changed = true;
    return iree_ok_status();
  }
  // 0 / x -> 0 and 0 % x -> 0.
  if (divisor_is_non_zero &&
      loom_vector_value_is_all_exact_i64(rewriter, lhs, 0)) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_i64_splat(
        op, rewriter, 0, result_type));
    *out_changed = true;
    return iree_ok_status();
  }
  // x / 1 -> x and x % 1 -> 0.
  if (loom_vector_value_is_all_exact_i64(rewriter, rhs, 1)) {
    if (is_remainder) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_i64_splat(
          op, rewriter, 0, result_type));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    }
    *out_changed = true;
    return iree_ok_status();
  }
  // x / -1 -> -x and x % -1 -> 0.
  if (is_signed && loom_vector_value_is_all_exact_i64(rewriter, rhs, -1)) {
    if (is_remainder) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_i64_splat(
          op, rewriter, 0, result_type));
      *out_changed = true;
      return iree_ok_status();
    }
    loom_builder_set_before(&rewriter->builder, op);
    checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_value_id_t negated = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_build_integer_negation(
        op, rewriter, result_type, lhs, &negated));
    IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
        op, rewriter, negated, checkpoint));
    *out_changed = true;
    return iree_ok_status();
  }
  // A dividend below its unsigned divisor is unchanged by the remainder.
  if (op->kind == LOOM_OP_VECTOR_REMUI &&
      loom_vector_unsigned_remainder_is_identity(
          rewriter, operands, loom_type_element_type(result_type))) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, lhs));
    *out_changed = true;
    return iree_ok_status();
  }
  // Non-negative operands divide the same way in both signednesses.
  if (is_signed && loom_vector_lanes_are_non_negative(rewriter, lhs) &&
      loom_vector_lanes_are_non_negative(rewriter, rhs)) {
    loom_builder_set_before(&rewriter->builder, op);
    checkpoint = loom_rewriter_value_checkpoint(rewriter);
    if (is_remainder) {
      IREE_RETURN_IF_ERROR(loom_vector_remui_build(
          &rewriter->builder, lhs, rhs, result_type, op->location,
          &replacement_op));
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_divui_build(
          &rewriter->builder, lhs, rhs, result_type, op->location,
          &replacement_op));
    }
    IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
        op, rewriter, loom_op_const_results(replacement_op)[0], checkpoint));
    *out_changed = true;
    return iree_ok_status();
  }
  // A signed power-of-two divisor adds the sign bias then shifts. The
  // remainder subtracts the truncated product; a negative divisor negates
  // the quotient and leaves the remainder unchanged.
  if (is_signed && loom_type_is_all_static(result_type)) {
    const int64_t bit_count = loom_scalar_type_bitwidth(
        loom_type_element_type(result_type));
    int64_t shift = 0;
    int64_t mask = 0;
    bool negate = false;
    if (loom_vector_query_signed_power_of_two_divisor(
            rewriter, result_type, rhs, &shift, &mask, &negate)) {
      loom_builder_set_before(&rewriter->builder, op);
      checkpoint = loom_rewriter_value_checkpoint(rewriter);
      loom_value_id_t quotient = LOOM_VALUE_ID_INVALID;
      loom_value_id_t shift_value = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_vector_build_signed_power_of_two_quotient(
          op, rewriter, result_type, lhs, bit_count, shift, mask, &quotient,
          &shift_value));
      loom_value_id_t replacement = quotient;
      if (is_remainder) {
        loom_op_t* product_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_shli_build(
            &rewriter->builder, /*instance_flags=*/0, quotient, shift_value,
            result_type, op->location, &product_op));
        loom_op_t* remainder_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_subi_build(
            &rewriter->builder, /*instance_flags=*/0, lhs,
            loom_vector_shli_result(product_op), result_type, op->location,
            &remainder_op));
        replacement = loom_vector_subi_result(remainder_op);
      } else if (negate) {
        IREE_RETURN_IF_ERROR(loom_vector_build_integer_negation(
            op, rewriter, result_type, quotient, &replacement));
      }
      IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
          op, rewriter, replacement, checkpoint));
      *out_changed = true;
      return iree_ok_status();
    }
  }
  // An unsigned power-of-two divisor is a shift, and its remainder a mask.
  int64_t divisor = 0;
  if (is_signed ||
      !loom_vector_query_all_exact_i64(rewriter, rhs, &divisor) ||
      divisor <= 1 || (divisor & (divisor - 1)) != 0) {
    return iree_ok_status();
  }
  const int64_t shift = (int64_t)iree_math_floor_log2_u64((uint64_t)divisor);
  loom_builder_set_before(&rewriter->builder, op);
  checkpoint = loom_rewriter_value_checkpoint(rewriter);
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      &rewriter->builder, is_remainder ? divisor - 1 : shift, result_type,
      op->location, &constant_op));
  if (is_remainder) {
    IREE_RETURN_IF_ERROR(loom_vector_andi_build(
        &rewriter->builder, lhs, loom_vector_splati_result(constant_op),
        result_type, op->location, &replacement_op));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_shrui_build(
        &rewriter->builder, lhs, loom_vector_splati_result(constant_op),
        result_type, op->location, &replacement_op));
  }
  IREE_RETURN_IF_ERROR(loom_vector_forward_division_result(
      op, rewriter, loom_op_const_results(replacement_op)[0], checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_rotation(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (bit_count <= 0) {
    return iree_ok_status();
  }

  const loom_value_id_t* operands = loom_op_const_operands(op);
  int64_t amount = 0;
  if (!loom_vector_query_all_exact_i64(rewriter, operands[1], &amount)) {
    return iree_ok_status();
  }
  int64_t normalized_amount = amount % bit_count;
  if (normalized_amount < 0) {
    normalized_amount += bit_count;
  }
  if (normalized_amount == 0) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, operands[0]));
    *out_changed = true;
    return iree_ok_status();
  }
  if (normalized_amount == amount) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_op_t* count_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(&rewriter->builder,
                                                normalized_amount, result_type,
                                                op->location, &count_op));
  IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
      rewriter, op, /*operand_index=*/1, loom_vector_splati_result(count_op)));
  *out_changed = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Encoding boundaries
//===----------------------------------------------------------------------===//

static bool loom_vector_decode_schema_is_dense_q8_0(
    const loom_rewriter_t* rewriter, loom_value_id_t schema_value) {
  if (!rewriter->fact_table) {
    return false;
  }
  loom_value_fact_encoding_summary_t summary = {0};
  if (!loom_value_facts_query_encoding_summary(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter, schema_value), &summary)) {
    return false;
  }
  loom_value_fact_encoded_operand_schema_t schema =
      summary.storage_schema.encoded_operand;
  return schema.element_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_QUANT_I8 &&
         schema.scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F16 &&
         schema.secondary_scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_NONE &&
         schema.payload_packing ==
             LOOM_VALUE_FACT_PAYLOAD_PACKING_DENSE_LANES &&
         schema.scale_topology == LOOM_VALUE_FACT_SCALE_TOPOLOGY_BLOCK_1D &&
         schema.affine_policy == LOOM_VALUE_FACT_AFFINE_POLICY_SCALE_ONLY &&
         schema.rounding_policy == LOOM_VALUE_FACT_ROUNDING_POLICY_NONE &&
         schema.codebook_policy == LOOM_VALUE_FACT_CODEBOOK_POLICY_NONE &&
         schema.sparsity_policy == LOOM_VALUE_FACT_SPARSITY_POLICY_NONE &&
         schema.flags == 0 && schema.payload_register_count == 0 &&
         schema.scale_operand_count == 1;
}

static bool loom_vector_type_is_single_lane_float_vector(
    loom_type_t type, loom_scalar_type_t* out_element_type) {
  if (!loom_type_is_vector(type) || loom_type_rank(type) != 1 ||
      !loom_type_is_all_static(type) ||
      loom_type_dim_static_size_at(type, 0) != 1) {
    return false;
  }
  loom_scalar_type_t element_type = loom_type_element_type(type);
  if (!loom_scalar_type_is_float(element_type)) {
    return false;
  }
  *out_element_type = element_type;
  return true;
}

static iree_status_t loom_vector_canonicalize_dense_q8_0_decode(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;

  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type) ||
      !loom_type_is_vector(result_type) ||
      !loom_scalar_type_is_float(loom_type_element_type(result_type))) {
    return iree_ok_status();
  }
  loom_type_t payload_type =
      loom_module_value_type(rewriter->module, loom_vector_decode_payload(op));
  if (!loom_type_is_vector(payload_type) ||
      loom_type_element_type(payload_type) != LOOM_SCALAR_TYPE_I8 ||
      !loom_type_shape_equals(payload_type, result_type)) {
    return iree_ok_status();
  }
  if (!loom_vector_decode_schema_is_dense_q8_0(rewriter,
                                               loom_vector_decode_schema(op))) {
    return iree_ok_status();
  }

  loom_encoding_auxiliary_view_t auxiliary = {0};
  if (!loom_encoding_auxiliary_view_resolve(
          rewriter->module, loom_vector_decode_auxiliary(op),
          loom_vector_decode_auxiliary_names(op), &auxiliary, NULL)) {
    return iree_ok_status();
  }
  loom_value_id_t scale_vector =
      auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE];
  if (scale_vector == LOOM_VALUE_ID_INVALID ||
      scale_vector >= rewriter->module->values.count) {
    return iree_ok_status();
  }

  loom_scalar_type_t scale_element_type = LOOM_SCALAR_TYPE_NONE;
  loom_type_t scale_vector_type =
      loom_module_value_type(rewriter->module, scale_vector);
  if (!loom_vector_type_is_single_lane_float_vector(scale_vector_type,
                                                    &scale_element_type)) {
    return iree_ok_status();
  }
  loom_scalar_type_t result_element_type = loom_type_element_type(result_type);
  if (scale_element_type != result_element_type &&
      !(scale_element_type == LOOM_SCALAR_TYPE_F16 &&
        result_element_type == LOOM_SCALAR_TYPE_F32)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_location_id_t location = op->location;

  int64_t scale_lane = 0;
  loom_op_t* scale_extract_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extract_build(
      &rewriter->builder, scale_vector, /*indices=*/NULL,
      /*indices_count=*/0, &scale_lane, /*static_indices_count=*/1,
      loom_type_scalar(scale_element_type), location, &scale_extract_op));
  loom_value_id_t scale_scalar = loom_vector_extract_result(scale_extract_op);

  if (scale_element_type != result_element_type) {
    loom_op_t* scale_ext_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
        &rewriter->builder, /*instance_flags=*/0, scale_scalar,
        loom_type_scalar(scale_element_type),
        loom_type_scalar(result_element_type), location, &scale_ext_op));
    scale_scalar = loom_scalar_extf_result(scale_ext_op);
  }

  loom_op_t* scale_splat_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splat_build(&rewriter->builder, scale_scalar,
                                               result_type, location,
                                               &scale_splat_op));
  loom_value_id_t scale_splat = loom_vector_splat_result(scale_splat_op);

  loom_type_t unpacked_type = result_type;
  unpacked_type.header = loom_type_make_header(
      loom_type_kind(result_type), LOOM_SCALAR_TYPE_I32,
      loom_type_rank(result_type), loom_type_flags(result_type));

  loom_op_t* unpacked_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitunpacks_build(
      &rewriter->builder, /*width=*/8, loom_vector_decode_payload(op),
      unpacked_type, location, &unpacked_op));
  loom_value_id_t unpacked = loom_vector_bitunpacks_result(unpacked_op);

  loom_op_t* converted_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_sitofp_build(&rewriter->builder, unpacked,
                                                unpacked_type, result_type,
                                                location, &converted_op));
  loom_value_id_t converted = loom_vector_sitofp_result(converted_op);

  loom_op_t* scaled_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_mulf_build(
      &rewriter->builder, /*instance_flags=*/0, converted, scale_splat,
      result_type, location, &scaled_op));
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
      op, rewriter, scaled_op, value_checkpoint));
  *out_changed = true;
  return iree_ok_status();
}

iree_status_t loom_vector_reduce_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_vector_reduce_input(op);
  loom_value_id_t init = loom_vector_reduce_init(op);
  loom_type_t input_type = loom_module_value_type(rewriter->module, input);
  loom_combining_kind_t kind = loom_vector_reduce_kind(op);

  if (kind == LOOM_COMBINING_KIND_ADDF &&
      loom_type_element_type(input_type) == LOOM_SCALAR_TYPE_F32 &&
      iree_any_bit_set(loom_vector_reduce_fastmath(op),
                       LOOM_VECTOR_FASTMATHFLAGS_CONTRACT)) {
    loom_op_t* product_op = loom_rewriter_value_defining_op(rewriter, input);
    if (product_op && loom_vector_mulf_isa(product_op) &&
        iree_any_bit_set(loom_vector_mulf_fastmath(product_op),
                         LOOM_VECTOR_FASTMATHFLAGS_CONTRACT)) {
      uint8_t dot_flags = loom_vector_reduce_fastmath(op) &
                          loom_vector_mulf_fastmath(product_op);
      if (!loom_rewriter_prefers_fma(
              rewriter,
              loom_module_value_type(rewriter->module,
                                     loom_vector_reduce_result(op)),
              dot_flags)) {
        return iree_ok_status();
      }
      loom_builder_set_before(&rewriter->builder, op);
      loom_value_id_t value_checkpoint =
          loom_rewriter_value_checkpoint(rewriter);
      loom_op_t* dot_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_dotf_build(
          &rewriter->builder, dot_flags, loom_vector_mulf_lhs(product_op),
          loom_vector_mulf_rhs(product_op), init,
          loom_module_value_type(rewriter->module,
                                 loom_vector_reduce_result(op)),
          op->location, &dot_op));
      return loom_vector_replace_single_result_with_new_op(op, rewriter, dot_op,
                                                           value_checkpoint);
    }
  }

  int64_t identity = 0;
  if (!loom_combining_kind_integer_identity(
          kind, loom_type_element_type(input_type), &identity)) {
    return iree_ok_status();
  }

  if (!loom_vector_value_is_all_exact_i64(rewriter, input, identity)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_replace_single_result_with_value(op, rewriter, init));
  return iree_ok_status();
}

static bool loom_vector_reduce_axes_all_source_axes(loom_type_t input_type,
                                                    loom_attribute_t axes) {
  if (axes.count != loom_type_rank(input_type)) {
    return false;
  }
  for (uint16_t i = 0; i < axes.count; ++i) {
    if (axes.i64_array[i] != (int64_t)i) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_vector_reduce_axes_canonicalize(loom_op_t* op,
                                                   loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_vector_reduce_axes_input(op);
  loom_value_id_t init = loom_vector_reduce_axes_init(op);
  loom_type_t input_type = loom_module_value_type(rewriter->module, input);
  loom_combining_kind_t kind = loom_vector_reduce_axes_kind(op);

  int64_t identity = 0;
  if (loom_combining_kind_integer_identity(
          kind, loom_type_element_type(input_type), &identity) &&
      loom_vector_value_is_all_exact_i64(rewriter, input, identity)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, init));
    return iree_ok_status();
  }

  loom_attribute_t axes = loom_vector_reduce_axes_axes(op);
  if (!loom_vector_reduce_axes_all_source_axes(input_type, axes)) {
    bool changed = false;
    return loom_vector_canonicalize_uniform_result(op, rewriter, &changed);
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_reduce_axes_result(op));
  loom_op_t* reduce_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_reduce_build(
      &rewriter->builder, kind, op->instance_flags, input, init, result_type,
      op->location, &reduce_op));
  IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
      op, rewriter, reduce_op, value_checkpoint));
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Masked memory
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_canonicalize_all_true_masked_memory(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  const loom_memory_access_t access =
      loom_memory_access_cast(rewriter->module, op);
  const loom_value_id_t mask = loom_memory_access_mask(access);
  if (mask == LOOM_VALUE_ID_INVALID ||
      !loom_vector_value_is_all_bool(rewriter, mask, true)) {
    return iree_ok_status();
  }
  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(rewriter->module, op,
                                               &cache_policy)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* new_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_memory_build_unmasked(
      &rewriter->builder, op, &cache_policy, &new_op));
  if (op->result_count) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
        op, rewriter, new_op, value_checkpoint));
  } else {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  }
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_all_false_masked_memory(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;
  const loom_memory_access_t access =
      loom_memory_access_cast(rewriter->module, op);
  const loom_value_id_t mask = loom_memory_access_mask(access);
  if (mask == LOOM_VALUE_ID_INVALID ||
      !loom_vector_value_is_all_bool(rewriter, mask, false)) {
    return iree_ok_status();
  }
  if (op->result_count) {
    IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
        op, rewriter, loom_memory_access_passthrough(access)));
  } else {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  }
  *out_changed = true;
  return iree_ok_status();
}

// Shifts the contiguous vector origin by |base| lanes. A static final axis
// absorbs the shift directly; a dynamic final axis receives one index.add.
static iree_status_t loom_vector_contiguous_indices(
    loom_rewriter_t* rewriter, loom_op_t* op, loom_attribute_t static_indices,
    loom_value_slice_t indices, int64_t base,
    int64_t static_out[LOOM_TYPE_MAX_RANK],
    loom_value_id_t dynamic_out[LOOM_TYPE_MAX_RANK],
    uint16_t* out_dynamic_count, bool* out_adjusted) {
  *out_adjusted = false;
  if (static_indices.count == 0 || static_indices.count > LOOM_TYPE_MAX_RANK ||
      indices.count > LOOM_TYPE_MAX_RANK) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < static_indices.count; ++i) {
    static_out[i] = static_indices.i64_array[i];
  }
  for (uint16_t i = 0; i < indices.count; ++i) {
    dynamic_out[i] = indices.values[i];
  }
  const uint16_t last = (uint16_t)(static_indices.count - 1);
  if (static_out[last] != INT64_MIN) {
    if (!iree_checked_add_i64(static_out[last], base, &static_out[last])) {
      return iree_ok_status();
    }
  } else {
    if (indices.count == 0) {
      return iree_ok_status();
    }
    loom_op_t* constant = NULL;
    const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
    IREE_RETURN_IF_ERROR(
        loom_index_constant_build(&rewriter->builder, loom_attr_i64(base),
                                  index_type, op->location, &constant));
    loom_op_t* add = NULL;
    const uint16_t dynamic_last = (uint16_t)(indices.count - 1);
    IREE_RETURN_IF_ERROR(loom_index_add_build(
        &rewriter->builder, indices.values[dynamic_last],
        loom_index_constant_result(constant), index_type, op->location, &add));
    dynamic_out[dynamic_last] = loom_index_add_result(add);
  }
  *out_dynamic_count = indices.count;
  *out_adjusted = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_contiguous_gather_scatter(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  *out_changed = false;

  loom_value_id_t offsets = LOOM_VALUE_ID_INVALID;
  loom_value_id_t shaped_value = LOOM_VALUE_ID_INVALID;
  switch (op->kind) {
    case LOOM_OP_VECTOR_GATHER:
      offsets = loom_vector_gather_offsets(op);
      shaped_value = loom_vector_gather_result(op);
      break;
    case LOOM_OP_VECTOR_GATHER_MASK:
      offsets = loom_vector_gather_mask_offsets(op);
      shaped_value = loom_vector_gather_mask_result(op);
      break;
    case LOOM_OP_VECTOR_SCATTER:
      offsets = loom_vector_scatter_offsets(op);
      shaped_value = loom_vector_scatter_value(op);
      break;
    case LOOM_OP_VECTOR_SCATTER_MASK:
      offsets = loom_vector_scatter_mask_offsets(op);
      shaped_value = loom_vector_scatter_mask_value(op);
      break;
    default:
      return iree_ok_status();
  }

  loom_type_t offsets_type = loom_module_value_type(rewriter->module, offsets);
  loom_type_t shaped_type =
      loom_module_value_type(rewriter->module, shaped_value);
  int64_t base = 0;
  if (!loom_type_is_vector(shaped_type) || loom_type_rank(shaped_type) != 1 ||
      !loom_vector_value_is_unit_stride_iota(rewriter, offsets, offsets_type,
                                             &base)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* new_op = NULL;
  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(rewriter->module, op,
                                               &cache_policy)) {
    return iree_ok_status();
  }
  switch (op->kind) {
    case LOOM_OP_VECTOR_GATHER: {
      loom_value_slice_t indices = loom_vector_gather_indices(op);
      loom_attribute_t static_indices = loom_vector_gather_static_indices(op);
      int64_t adjusted_static[LOOM_TYPE_MAX_RANK] = {0};
      loom_value_id_t adjusted_dynamic[LOOM_TYPE_MAX_RANK] = {0};
      uint16_t dynamic_count = 0;
      bool adjusted = false;
      IREE_RETURN_IF_ERROR(loom_vector_contiguous_indices(
          rewriter, op, static_indices, indices, base, adjusted_static,
          adjusted_dynamic, &dynamic_count, &adjusted));
      if (!adjusted) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_vector_load_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_gather_memory_flags(op), loom_vector_gather_view(op),
          adjusted_dynamic, dynamic_count, adjusted_static,
          static_indices.count, cache_policy.cache_scope,
          cache_policy.cache_temporal, shaped_type, op->location, &new_op));
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
          op, rewriter, new_op, value_checkpoint));
      break;
    }
    case LOOM_OP_VECTOR_GATHER_MASK: {
      loom_value_slice_t indices = loom_vector_gather_mask_indices(op);
      loom_attribute_t static_indices =
          loom_vector_gather_mask_static_indices(op);
      int64_t adjusted_static[LOOM_TYPE_MAX_RANK] = {0};
      loom_value_id_t adjusted_dynamic[LOOM_TYPE_MAX_RANK] = {0};
      uint16_t dynamic_count = 0;
      bool adjusted = false;
      IREE_RETURN_IF_ERROR(loom_vector_contiguous_indices(
          rewriter, op, static_indices, indices, base, adjusted_static,
          adjusted_dynamic, &dynamic_count, &adjusted));
      if (!adjusted) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_vector_load_mask_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_gather_mask_memory_flags(op),
          loom_vector_gather_mask_view(op), adjusted_dynamic, dynamic_count,
          adjusted_static, static_indices.count,
          loom_vector_gather_mask_mask(op),
          loom_vector_gather_mask_passthrough(op), cache_policy.cache_scope,
          cache_policy.cache_temporal, shaped_type, op->location, &new_op));
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_new_op(
          op, rewriter, new_op, value_checkpoint));
      break;
    }
    case LOOM_OP_VECTOR_SCATTER: {
      loom_value_slice_t indices = loom_vector_scatter_indices(op);
      loom_attribute_t static_indices = loom_vector_scatter_static_indices(op);
      int64_t adjusted_static[LOOM_TYPE_MAX_RANK] = {0};
      loom_value_id_t adjusted_dynamic[LOOM_TYPE_MAX_RANK] = {0};
      uint16_t dynamic_count = 0;
      bool adjusted = false;
      IREE_RETURN_IF_ERROR(loom_vector_contiguous_indices(
          rewriter, op, static_indices, indices, base, adjusted_static,
          adjusted_dynamic, &dynamic_count, &adjusted));
      if (!adjusted) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_vector_store_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_scatter_memory_flags(op), loom_vector_scatter_value(op),
          loom_vector_scatter_view(op), adjusted_dynamic, dynamic_count,
          adjusted_static, static_indices.count, cache_policy.cache_scope,
          cache_policy.cache_temporal, op->location, &new_op));
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
      break;
    }
    case LOOM_OP_VECTOR_SCATTER_MASK: {
      loom_value_slice_t indices = loom_vector_scatter_mask_indices(op);
      loom_attribute_t static_indices =
          loom_vector_scatter_mask_static_indices(op);
      int64_t adjusted_static[LOOM_TYPE_MAX_RANK] = {0};
      loom_value_id_t adjusted_dynamic[LOOM_TYPE_MAX_RANK] = {0};
      uint16_t dynamic_count = 0;
      bool adjusted = false;
      IREE_RETURN_IF_ERROR(loom_vector_contiguous_indices(
          rewriter, op, static_indices, indices, base, adjusted_static,
          adjusted_dynamic, &dynamic_count, &adjusted));
      if (!adjusted) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_vector_store_mask_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_scatter_mask_memory_flags(op),
          loom_vector_scatter_mask_value(op), loom_vector_scatter_mask_view(op),
          adjusted_dynamic, dynamic_count, adjusted_static,
          static_indices.count, loom_vector_scatter_mask_mask(op),
          cache_policy.cache_scope, cache_policy.cache_temporal, op->location,
          &new_op));
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
      break;
    }
    default:
      return iree_ok_status();
  }

  *out_changed = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Conversions
//===----------------------------------------------------------------------===//

static iree_status_t loom_vector_canonicalize_bitcast(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      bool* out_changed) {
  const loom_value_id_t input = loom_vector_bitcast_input(op);
  const loom_type_t input_type =
      loom_module_value_type(rewriter->module, input);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_vector_bitcast_result(op));
  if (loom_type_equal(input_type, result_type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, input));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (input_def && (loom_vector_from_elements_isa(input_def) ||
                    loom_vector_insert_isa(input_def))) {
    return loom_vector_project_structure(op, rewriter, out_changed);
  }
  if (!input_def || !loom_vector_bitcast_isa(input_def)) {
    return iree_ok_status();
  }
  const loom_value_id_t inner_input = loom_vector_bitcast_input(input_def);
  if (!loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                       result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_replace_single_result_with_value(op, rewriter, inner_input));
  // Retire the now-unused shape alias before a requeued consumer plans memory
  // ownership. A dead alias must not make its producer appear multiply used.
  bool erased = false;
  IREE_RETURN_IF_ERROR(
      loom_rewriter_erase_if_dead(rewriter, input_def, &erased));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_extf(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  IREE_RETURN_IF_ERROR(
      loom_vector_fold_constant_lanes(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  loom_value_id_t input = loom_vector_extf_input(op);
  loom_type_t input_type = loom_module_value_type(rewriter->module, input);
  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  if (loom_type_equal(input_type, result_type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, input));
    *out_changed = true;
    return iree_ok_status();
  }

  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_index_cast(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed) {
  IREE_RETURN_IF_ERROR(
      loom_vector_fold_constant_lanes(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  const loom_value_id_t input = loom_vector_index_cast_input(op);
  const loom_type_t input_type =
      loom_module_value_type(rewriter->module, input);
  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_index_cast_result(op));
  if (!loom_type_equal(input_type, result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_replace_single_result_with_value(op, rewriter, input));
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_fptrunc(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      bool* out_changed) {
  IREE_RETURN_IF_ERROR(
      loom_vector_fold_constant_lanes(op, rewriter, out_changed));
  if (*out_changed) {
    return iree_ok_status();
  }
  loom_value_id_t input = loom_vector_fptrunc_input(op);
  loom_type_t input_type = loom_module_value_type(rewriter->module, input);
  loom_type_t result_type = {0};
  if (!loom_vector_get_single_result_type(rewriter, op, &result_type)) {
    return iree_ok_status();
  }
  if (loom_type_equal(input_type, result_type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_replace_single_result_with_value(op, rewriter, input));
    *out_changed = true;
    return iree_ok_status();
  }

  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def) {
    return iree_ok_status();
  }
  // Relaxed narrowing permits preserving the original value. The widening
  // must remain exact so its other users observe the same value.
  if (loom_vector_extf_isa(input_def) && input_def->instance_flags == 0) {
    loom_value_id_t inner_input = loom_vector_extf_input(input_def);
    if (loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                        result_type)) {
      IREE_RETURN_IF_ERROR(loom_vector_replace_single_result_with_value(
          op, rewriter, inner_input));
      *out_changed = true;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_canonicalize_trunci(loom_op_t* op,
                                                     loom_rewriter_t* rewriter,
                                                     bool* out_changed) {
  *out_changed = false;
  const loom_value_id_t input = loom_vector_trunci_input(op);
  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def) {
    return iree_ok_status();
  }

  loom_value_id_t inner_input = LOOM_VALUE_ID_INVALID;
  if (loom_vector_extsi_isa(input_def)) {
    inner_input = loom_vector_extsi_input(input_def);
  } else if (loom_vector_extui_isa(input_def)) {
    inner_input = loom_vector_extui_input(input_def);
  } else {
    return iree_ok_status();
  }

  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, loom_vector_trunci_result(op));
  if (!loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                       result_type)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_replace_single_result_with_value(op, rewriter, inner_input));
  *out_changed = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Entry points
//===----------------------------------------------------------------------===//

typedef iree_status_t (*loom_vector_try_canonicalize_fn_t)(
    loom_op_t* op, loom_rewriter_t* rewriter, bool* out_changed);

iree_status_t loom_vector_uniform_result_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  bool changed = false;
  return loom_vector_canonicalize_uniform_result(op, rewriter, &changed);
}

typedef iree_status_t (*loom_vector_divrem_component_builder_t)(
    loom_builder_t* builder, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

static iree_status_t loom_vector_divrem_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter,
    loom_vector_divrem_component_builder_t quotient_builder,
    loom_vector_divrem_component_builder_t remainder_builder) {
  const loom_value_id_t* old_results = loom_op_const_results(op);
  const bool quotient_used =
      loom_module_value_has_uses(rewriter->module, old_results[0]);
  const bool remainder_used =
      loom_module_value_has_uses(rewriter->module, old_results[1]);
  int64_t exact_divisor = 0;
  if (quotient_used && remainder_used &&
      !loom_vector_query_all_exact_i64(rewriter, loom_op_const_operands(op)[1],
                                       &exact_divisor)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, old_results[0]);
  loom_value_id_t replacements[2] = {LOOM_VALUE_ID_INVALID,
                                     LOOM_VALUE_ID_INVALID};
  if (quotient_used) {
    loom_op_t* quotient_op = NULL;
    IREE_RETURN_IF_ERROR(quotient_builder(&rewriter->builder, operands[0],
                                          operands[1], result_type,
                                          op->location, &quotient_op));
    replacements[0] = loom_op_results(quotient_op)[0];
  }
  if (remainder_used) {
    loom_op_t* remainder_op = NULL;
    IREE_RETURN_IF_ERROR(remainder_builder(&rewriter->builder, operands[0],
                                           operands[1], result_type,
                                           op->location, &remainder_op));
    replacements[1] = loom_op_results(remainder_op)[0];
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, IREE_ARRAYSIZE(replacements),
      value_checkpoint));
  if (quotient_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[0], replacements[0]));
  }
  if (remainder_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[1], replacements[1]));
  }
  return loom_rewriter_erase(rewriter, op);
}

iree_status_t loom_vector_divremsi_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  return loom_vector_divrem_canonicalize(op, rewriter, loom_vector_divsi_build,
                                         loom_vector_remsi_build);
}

iree_status_t loom_vector_divremui_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  return loom_vector_divrem_canonicalize(op, rewriter, loom_vector_divui_build,
                                         loom_vector_remui_build);
}

static iree_status_t loom_vector_canonicalize_uniform_then(
    loom_op_t* op, loom_rewriter_t* rewriter,
    loom_vector_try_canonicalize_fn_t specific_canonicalize) {
  bool changed = false;
  IREE_RETURN_IF_ERROR(
      loom_vector_canonicalize_uniform_result(op, rewriter, &changed));
  if (changed) {
    return iree_ok_status();
  }
  return specific_canonicalize(op, rewriter, &changed);
}

iree_status_t loom_vector_from_elements_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_from_elements);
}

iree_status_t loom_vector_constanti_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  const loom_attribute_t values = loom_vector_constanti_values(op);
  for (uint16_t i = 1; i < values.count; ++i) {
    if (values.i64_array[i] != values.i64_array[0]) {
      return iree_ok_status();
    }
  }

  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_constanti_result(op));
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* splat_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splati_build(&rewriter->builder, values.i64_array[0],
                               result_type, op->location, &splat_op));
  return loom_vector_replace_single_result_with_new_op(op, rewriter, splat_op,
                                                       value_checkpoint);
}

iree_status_t loom_vector_constantf_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  const loom_f64_array_t values = loom_vector_constantf_values(op);
  for (uint16_t i = 1; i < values.count; ++i) {
    if (memcmp(&values.values[i], &values.values[0],
               sizeof(values.values[0])) != 0) {
      return iree_ok_status();
    }
  }

  const loom_type_t result_type = loom_module_value_type(
      rewriter->module, loom_vector_constantf_result(op));
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* splat_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splatf_build(&rewriter->builder,
                                                values.values[0], result_type,
                                                op->location, &splat_op));
  return loom_vector_replace_single_result_with_new_op(op, rewriter, splat_op,
                                                       value_checkpoint);
}

iree_status_t loom_vector_balance_concat(loom_op_t* op,
                                         loom_rewriter_t* rewriter,
                                         bool* out_changed) {
  return loom_vector_simplify_concat(op, rewriter, /*build_pairs=*/true,
                                     out_changed);
}

iree_status_t loom_vector_concat_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  // Keep the pieces of a matrix operand visible until the target selects
  // how to construct its storage. Neither a whole-panel splat nor a tree of
  // oversized register tuples describes a bank filled a piece at a time.
  if (loom_vector_concat_constructs_rhs(rewriter->module, op)) {
    bool changed;
    return loom_vector_simplify_concat(op, rewriter, /*build_pairs=*/false,
                                       &changed);
  }
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_balance_concat);
}

iree_status_t loom_vector_slice_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_slice);
}

iree_status_t loom_vector_iota_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_iota);
}

iree_status_t loom_vector_extract_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_extract);
}

iree_status_t loom_vector_insert_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_insert);
}

iree_status_t loom_vector_bitcast_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  bool changed = false;
  return loom_vector_canonicalize_bitcast(op, rewriter, &changed);
}

iree_status_t loom_vector_extf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_extf);
}

iree_status_t loom_vector_index_cast_canonicalize(loom_op_t* op,
                                                  loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_index_cast);
}

iree_status_t loom_vector_fptrunc_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_fptrunc);
}

iree_status_t loom_vector_trunci_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_trunci);
}

iree_status_t loom_vector_shuffle_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_shuffle);
}

iree_status_t loom_vector_select_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_select);
}

iree_status_t loom_vector_comparison_canonicalize(loom_op_t* op,
                                                  loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_comparison);
}

iree_status_t loom_vector_binary_identity_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_binary_identity);
}

iree_status_t loom_vector_rotation_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_rotation);
}

iree_status_t loom_vector_integer_division_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_integer_division);
}

iree_status_t loom_vector_fmai_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_fmai);
}

iree_status_t loom_vector_rounding_division_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(
      op, rewriter, loom_vector_canonicalize_rounding_division);
}

iree_status_t loom_vector_addf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_addf);
}

iree_status_t loom_vector_subf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_subf);
}

iree_status_t loom_vector_mulf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_mulf);
}

iree_status_t loom_vector_powf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  bool changed = false;
  IREE_RETURN_IF_ERROR(
      loom_vector_canonicalize_uniform_result(op, rewriter, &changed));
  return changed ? iree_ok_status() : loom_powf_canonicalize(op, rewriter);
}

iree_status_t loom_vector_divf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_vector_canonicalize_uniform_then(op, rewriter,
                                               loom_vector_canonicalize_divf);
}

iree_status_t loom_vector_decode_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  bool changed = false;
  return loom_vector_canonicalize_dense_q8_0_decode(op, rewriter, &changed);
}

iree_status_t loom_vector_gather_scatter_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  bool changed = false;
  return loom_vector_canonicalize_contiguous_gather_scatter(op, rewriter,
                                                            &changed);
}

iree_status_t loom_vector_masked_memory_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  bool changed = false;
  IREE_RETURN_IF_ERROR(
      loom_vector_canonicalize_all_false_masked_memory(op, rewriter, &changed));
  if (changed) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_canonicalize_contiguous_gather_scatter(
      op, rewriter, &changed));
  if (changed) {
    return iree_ok_status();
  }
  return loom_vector_canonicalize_all_true_masked_memory(op, rewriter,
                                                         &changed);
}
