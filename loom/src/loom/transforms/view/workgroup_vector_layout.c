// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/workgroup_vector_layout.h"

#include <inttypes.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/cache.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/options.h"
#include "loom/pass/report.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/pass_environment.h"
#include "loom/util/walk.h"

// AMDGPU LDS bank conflicts for 128-bit vector reads: a 32-element f32 group
// is one 128-byte bank period, so lanes indexing consecutive groups with a
// dense 32-element stride all hit the same banks. Padding each group by four
// 32-bit elements (16 bytes) preserves 16-byte alignment and rotates the
// starting bank by four banks per group, eliminating the conflict. The logical
// group extent stays 32 elements; the extra four elements are address padding
// and are never referenced by transformed accesses.
#define LOOM_WORKGROUP_VECTOR_LAYOUT_GROUP_LANES 32
#define LOOM_WORKGROUP_VECTOR_LAYOUT_PAD_LANES 4
#define LOOM_WORKGROUP_VECTOR_LAYOUT_STRIDE_LANES 36
#define LOOM_WORKGROUP_VECTOR_LAYOUT_ELEMENT_BYTES 4

#define LOOM_WORKGROUP_VECTOR_LAYOUT_STATISTICS(V, statistics_type)     \
  V(statistics_type, layouts_selected, "layouts-selected",              \
    "Number of workgroup vector layouts padded for bank service.")

LOOM_PASS_STATISTICS_DEFINE(loom_workgroup_vector_layout_statistics,
                            loom_workgroup_vector_layout_statistics_t,
                            LOOM_WORKGROUP_VECTOR_LAYOUT_STATISTICS)

static const loom_pass_info_t loom_workgroup_vector_layout_pass_info_storage =
    {
        .name = IREE_SVL("workgroup-vector-layout"),
        .description = IREE_SVL(
            "Pad bank-conflicting workgroup vector group views by an aligned "
            "four-lane stride."),
        .kind = LOOM_PASS_FUNCTION,
        .statistic_layout = &loom_workgroup_vector_layout_statistics_layout,
};

const loom_pass_info_t* loom_workgroup_vector_layout_pass_info(void) {
  return &loom_workgroup_vector_layout_pass_info_storage;
}

typedef struct loom_workgroup_vector_layout_candidate_t {
  loom_op_t* alloca_op;
  loom_value_id_t alloca_value;
  loom_value_id_t byte_length_value;
  uint16_t byte_length_operand_index;
  int64_t outer;
  int64_t element_bytes;
  loom_scalar_type_t element_type;
  loom_op_t* group_view_op;
  loom_value_id_t group_view_value;
  loom_type_t group_view_type;
  bool width_dynamic;
  int64_t width_static;
  loom_value_id_t width_value;
  bool groups_dynamic;
  int64_t groups_static;
  loom_op_t** linear_view_ops;
  loom_value_id_t* linear_view_values;
  loom_type_t* linear_view_types;
  uint32_t linear_view_count;
  loom_op_t** scalar_access_ops;
  uint32_t scalar_access_count;
} loom_workgroup_vector_layout_candidate_t;

typedef struct loom_workgroup_vector_layout_collector_t {
  const loom_module_t* module;
  iree_arena_allocator_t* arena;
  loom_workgroup_vector_layout_candidate_t* candidates;
  iree_host_size_t candidate_count;
  iree_host_size_t candidate_capacity;
} loom_workgroup_vector_layout_collector_t;

static bool loom_workgroup_vector_layout_constant(
    const loom_module_t* module, loom_value_id_t value_id, int64_t* out_value) {
  if (value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def_op = loom_value_def_op(value);
  if (def_op == NULL || !loom_index_constant_isa(def_op)) {
    return false;
  }
  *out_value = loom_attr_as_i64(loom_index_constant_value(def_op));
  return true;
}

static bool loom_workgroup_vector_layout_constant_zero(
    const loom_module_t* module, loom_value_id_t value_id) {
  int64_t value = 0;
  return loom_workgroup_vector_layout_constant(module, value_id, &value) &&
         value == 0;
}

static bool loom_workgroup_vector_layout_groups_expression(
    const loom_module_t* module, loom_value_id_t groups_value,
    loom_value_id_t width_value) {
  if (groups_value >= module->values.count) {
    return false;
  }
  const loom_value_t* groups = loom_module_value(module, groups_value);
  if (loom_value_is_block_arg(groups)) {
    return false;
  }
  loom_op_t* def_op = loom_value_def_op(groups);
  if (def_op == NULL || !loom_index_shrui_isa(def_op) ||
      loom_index_shrui_lhs(def_op) != width_value) {
    return false;
  }
  int64_t amount = 0;
  return loom_workgroup_vector_layout_constant(
             module, loom_index_shrui_rhs(def_op), &amount) &&
         amount == 5;
}

static bool loom_workgroup_vector_layout_defined_before(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_op_t* anchor_op) {
  if (value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def_op = loom_value_def_op(value);
  if (def_op == NULL || def_op->parent_block == NULL ||
      anchor_op->parent_block == NULL ||
      def_op->parent_block != anchor_op->parent_block) {
    return false;
  }
  for (const loom_op_t* op = anchor_op->parent_block->first_op; op != NULL;
       op = op->next_op) {
    if (op == anchor_op) {
      return false;
    }
    if (op == def_op) {
      return true;
    }
  }
  return false;
}

static bool loom_workgroup_vector_layout_static_indices_are_valid(
    loom_attribute_t static_indices, loom_value_slice_t dynamic_indices,
    uint8_t rank) {
  if (static_indices.kind != LOOM_ATTR_I64_ARRAY ||
      static_indices.count != rank || static_indices.i64_array == NULL) {
    return false;
  }
  iree_host_size_t dynamic_count = 0;
  for (uint8_t axis = 0; axis < rank; ++axis) {
    if (static_indices.i64_array[axis] == INT64_MIN) {
      ++dynamic_count;
    }
  }
  return dynamic_indices.count == dynamic_count;
}

static bool loom_workgroup_vector_layout_vector_type_matches(
    loom_type_t vector_type, loom_type_t view_type) {
  if (!loom_type_is_vector(vector_type) || loom_type_rank(vector_type) != 1) {
    return false;
  }
  if (loom_type_dim_is_dynamic_at(vector_type, 0) ||
      loom_type_dim_static_size_at(vector_type, 0) !=
          LOOM_WORKGROUP_VECTOR_LAYOUT_GROUP_LANES) {
    return false;
  }
  return loom_type_element_type(vector_type) ==
         loom_type_element_type(view_type);
}

static bool loom_workgroup_vector_layout_vector_origin_zero(
    const loom_module_t* module, loom_attribute_t static_indices,
    loom_value_slice_t dynamic_indices) {
  if (static_indices.count != 3 || static_indices.i64_array == NULL) {
    return false;
  }
  const int64_t axis2 = static_indices.i64_array[2];
  if (axis2 == 0) {
    return true;
  }
  if (axis2 != INT64_MIN) {
    return false;
  }
  iree_host_size_t dynamic_before_axis2 = 0;
  for (uint8_t axis = 0; axis < 2; ++axis) {
    if (static_indices.i64_array[axis] == INT64_MIN) {
      ++dynamic_before_axis2;
    }
  }
  if (dynamic_before_axis2 >= dynamic_indices.count) {
    return false;
  }
  return loom_workgroup_vector_layout_constant_zero(
      module, dynamic_indices.values[dynamic_before_axis2]);
}

static bool loom_workgroup_vector_layout_candidate_collect(
    loom_workgroup_vector_layout_collector_t* collector,
    loom_op_t* alloca_op) {
  if (!loom_buffer_alloca_isa(alloca_op)) {
    return false;
  }
  if (loom_buffer_alloca_pool_is_present(alloca_op) ||
      loom_buffer_alloca_memory_space(alloca_op) !=
          LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    return false;
  }
  const loom_module_t* module = collector->module;
  const loom_value_id_t alloca_value = loom_buffer_alloca_result(alloca_op);
  const loom_value_id_t byte_length = loom_buffer_alloca_byte_length(alloca_op);
  loom_value_t* buffer_value = loom_module_value(module, alloca_value);
  if (buffer_value->use_count == 0 ||
      loom_value_has_attribute_uses(buffer_value)) {
    return false;
  }

  uint16_t byte_length_operand_index = 0;
  const loom_value_id_t* operands = loom_op_const_operands(alloca_op);
  bool found_byte_length = false;
  for (uint16_t i = 0; i < alloca_op->operand_count; ++i) {
    if (operands[i] == byte_length) {
      byte_length_operand_index = i;
      found_byte_length = true;
      break;
    }
  }
  if (!found_byte_length) {
    return false;
  }

  iree_host_size_t use_total = buffer_value->use_count;
  loom_op_t** view_ops = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, use_total, sizeof(*view_ops), (void**)&view_ops))) {
    return false;
  }
  loom_value_id_t* view_values = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, use_total, sizeof(*view_values),
          (void**)&view_values))) {
    return false;
  }
  loom_type_t* view_types = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, use_total, sizeof(*view_types),
          (void**)&view_types))) {
    return false;
  }
  uint32_t view_count = 0;
  int64_t outer = 0;
  loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_NONE;
  loom_op_t* group_view_op = NULL;
  loom_value_id_t group_view_value = LOOM_VALUE_ID_INVALID;
  loom_type_t group_view_type = {0};
  bool width_dynamic = false;
  int64_t width_static = 0;
  loom_value_id_t width_value = LOOM_VALUE_ID_INVALID;
  bool groups_dynamic = false;
  int64_t groups_static = 0;
  iree_host_size_t total_view_uses = 0;

  const loom_use_t* use = NULL;
  loom_value_for_each_use(buffer_value, use) {
    loom_op_t* view_op = loom_use_user_op(*use);
    if (!loom_buffer_view_isa(view_op) || loom_use_operand_index(*use) != 0 ||
        view_count >= use_total) {
      return false;
    }
    if (!loom_workgroup_vector_layout_constant_zero(
            module, loom_buffer_view_byte_offset(view_op))) {
      return false;
    }
    const loom_value_id_t view_value = loom_buffer_view_result(view_op);
    loom_value_t* view = loom_module_value(module, view_value);
    if (loom_value_has_attribute_uses(view)) {
      return false;
    }
    const loom_type_t view_type = view->type;
    if (!loom_type_is_view(view_type) || loom_type_has_encoding(view_type) ||
        loom_type_has_reference_element(view_type)) {
      return false;
    }
    const uint8_t rank = loom_type_rank(view_type);
    if (rank < 2 || rank > 3 ||
        loom_type_dim_is_dynamic_at(view_type, 0)) {
      return false;
    }
    const int64_t view_outer = loom_type_dim_static_size_at(view_type, 0);
    const loom_scalar_type_t view_element_type =
        loom_type_element_type(view_type);
    if (view_outer <= 0 ||
        loom_scalar_type_bitwidth(view_element_type) !=
            LOOM_WORKGROUP_VECTOR_LAYOUT_ELEMENT_BYTES * 8) {
      return false;
    }
    if (view_count == 0) {
      outer = view_outer;
      element_type = view_element_type;
    } else if (view_outer != outer || view_element_type != element_type) {
      return false;
    }

    if (rank == 3) {
      if (group_view_op != NULL ||
          loom_type_dim_is_dynamic_at(view_type, 2) ||
          loom_type_dim_static_size_at(view_type, 2) !=
              LOOM_WORKGROUP_VECTOR_LAYOUT_GROUP_LANES) {
        return false;
      }
      const bool groups_is_dynamic =
          loom_type_dim_is_dynamic_at(view_type, 1);
      int64_t candidate_groups_static = 0;
      if (!groups_is_dynamic) {
        candidate_groups_static = loom_type_dim_static_size_at(view_type, 1);
        if (candidate_groups_static <= 0) {
          return false;
        }
      }
      const loom_use_t* group_use = NULL;
      bool has_group_access = false;
      loom_value_for_each_use(view, group_use) {
        loom_op_t* user = loom_use_user_op(*group_use);
        if (loom_vector_load_isa(user)) {
          if (loom_vector_load_view(user) != view_value) {
            return false;
          }
          const loom_type_t result_type = loom_module_value_type(
              module, loom_vector_load_result(user));
          if (!loom_workgroup_vector_layout_vector_type_matches(
                  result_type, view_type)) {
            return false;
          }
          const loom_attribute_t static_indices =
              loom_vector_load_static_indices(user);
          const loom_value_slice_t dynamic_indices =
              loom_vector_load_indices(user);
          if (!loom_workgroup_vector_layout_static_indices_are_valid(
                  static_indices, dynamic_indices, 3) ||
              !loom_workgroup_vector_layout_vector_origin_zero(
                  module, static_indices, dynamic_indices)) {
            return false;
          }
        } else if (loom_vector_store_isa(user)) {
          if (loom_vector_store_view(user) != view_value) {
            return false;
          }
          const loom_type_t value_type = loom_module_value_type(
              module, loom_vector_store_value(user));
          if (!loom_workgroup_vector_layout_vector_type_matches(
                  value_type, view_type)) {
            return false;
          }
          const loom_attribute_t static_indices =
              loom_vector_store_static_indices(user);
          const loom_value_slice_t dynamic_indices =
              loom_vector_store_indices(user);
          if (!loom_workgroup_vector_layout_static_indices_are_valid(
                  static_indices, dynamic_indices, 3) ||
              !loom_workgroup_vector_layout_vector_origin_zero(
                  module, static_indices, dynamic_indices)) {
            return false;
          }
        } else {
          return false;
        }
        has_group_access = true;
        total_view_uses += 1;
      }
      if (!has_group_access) {
        return false;
      }
      group_view_op = view_op;
      group_view_value = view_value;
      group_view_type = view_type;
      groups_dynamic = groups_is_dynamic;
      groups_static = candidate_groups_static;
    } else {
      if (loom_type_dim_is_dynamic_at(view_type, 1)) {
        if (width_static != 0) {
          return false;
        }
        const loom_value_id_t dim_value =
            loom_type_dim_value_id_at(view_type, 1);
        if (width_dynamic) {
          if (dim_value != width_value) {
            return false;
          }
        } else {
          width_dynamic = true;
          width_value = dim_value;
        }
      } else {
        if (width_dynamic) {
          return false;
        }
        const int64_t dim = loom_type_dim_static_size_at(view_type, 1);
        if (dim <= 0 || (width_static != 0 && width_static != dim)) {
          return false;
        }
        width_static = dim;
      }
      const loom_use_t* linear_use = NULL;
      bool has_linear_access = false;
      loom_value_for_each_use(view, linear_use) {
        loom_op_t* user = loom_use_user_op(*linear_use);
        if (loom_view_load_isa(user)) {
          if (loom_view_load_view(user) != view_value ||
              !loom_workgroup_vector_layout_static_indices_are_valid(
                  loom_view_load_static_indices(user),
                  loom_view_load_indices(user), 2)) {
            return false;
          }
        } else if (loom_view_store_isa(user)) {
          if (loom_view_store_view(user) != view_value ||
              !loom_workgroup_vector_layout_static_indices_are_valid(
                  loom_view_store_static_indices(user),
                  loom_view_store_indices(user), 2)) {
            return false;
          }
        } else {
          return false;
        }
        has_linear_access = true;
        total_view_uses += 1;
      }
      if (!has_linear_access) {
        return false;
      }
    }
    view_ops[view_count] = view_op;
    view_values[view_count] = view_value;
    view_types[view_count] = view_type;
    ++view_count;
  }

  if (group_view_op == NULL || view_count < 2) {
    return false;
  }
  // Every other view must be rank 2; the group view is the only rank-3 view.
  uint32_t linear_view_count = 0;
  for (uint32_t i = 0; i < view_count; ++i) {
    const bool is_group = view_ops[i] == group_view_op;
    if (loom_type_rank(view_types[i]) == 2) {
      if (is_group) {
        return false;
      }
      ++linear_view_count;
    } else if (!is_group) {
      return false;
    }
  }
  if (linear_view_count == 0 || linear_view_count + 1 != view_count) {
    return false;
  }

  // The scalar linear views and the group view must come from one width.
  // The only non-static relation admitted is groups = width >> 5.
  if (groups_dynamic != width_dynamic) {
    return false;
  }
  if (width_dynamic) {
    const loom_value_id_t groups_value =
        loom_type_dim_value_id_at(group_view_type, 1);
    if (!loom_workgroup_vector_layout_groups_expression(
            module, groups_value, width_value) ||
        !loom_workgroup_vector_layout_defined_before(module, width_value,
                                                     alloca_op)) {
      return false;
    }
  } else {
    if (width_static <= 0 || groups_static <= 0 ||
        width_static != groups_static * 32) {
      return false;
    }
  }

  loom_op_t** scalar_access_ops = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, total_view_uses, sizeof(*scalar_access_ops),
          (void**)&scalar_access_ops))) {
    return false;
  }
  uint32_t scalar_access_count = 0;
  for (uint32_t i = 0; i < view_count; ++i) {
    if (view_ops[i] == group_view_op) {
      continue;
    }
    loom_value_t* view = loom_module_value(module, view_values[i]);
    const loom_use_t* access_use = NULL;
    loom_value_for_each_use(view, access_use) {
      scalar_access_ops[scalar_access_count++] =
          loom_use_user_op(*access_use);
    }
  }
  if (scalar_access_count == 0) {
    return false;
  }

  loom_op_t** linear_view_ops = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, linear_view_count, sizeof(*linear_view_ops),
          (void**)&linear_view_ops))) {
    return false;
  }
  loom_value_id_t* linear_view_values = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, linear_view_count, sizeof(*linear_view_values),
          (void**)&linear_view_values))) {
    return false;
  }
  loom_type_t* linear_view_types = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, linear_view_count, sizeof(*linear_view_types),
          (void**)&linear_view_types))) {
    return false;
  }
  uint32_t linear_index = 0;
  for (uint32_t i = 0; i < view_count; ++i) {
    if (view_ops[i] == group_view_op) {
      continue;
    }
    linear_view_ops[linear_index] = view_ops[i];
    linear_view_values[linear_index] = view_values[i];
    linear_view_types[linear_index] = view_types[i];
    ++linear_index;
  }

  if (collector->candidate_count == collector->candidate_capacity) {
    iree_host_size_t new_capacity = collector->candidate_capacity == 0
                                        ? 4
                                        : collector->candidate_capacity * 2;
    if (!iree_status_is_ok(iree_arena_grow_array(
            collector->arena, collector->candidate_count, new_capacity,
            sizeof(*collector->candidates), &collector->candidate_capacity,
            (void**)&collector->candidates))) {
      return false;
    }
  }
  collector->candidates[collector->candidate_count++] =
      (loom_workgroup_vector_layout_candidate_t){
          .alloca_op = alloca_op,
          .alloca_value = alloca_value,
          .byte_length_value = byte_length,
          .byte_length_operand_index = byte_length_operand_index,
          .outer = outer,
          .element_bytes = LOOM_WORKGROUP_VECTOR_LAYOUT_ELEMENT_BYTES,
          .element_type = element_type,
          .group_view_op = group_view_op,
          .group_view_value = group_view_value,
          .group_view_type = group_view_type,
          .width_dynamic = width_dynamic,
          .width_static = width_static,
          .width_value = width_value,
          .groups_dynamic = groups_dynamic,
          .groups_static = groups_static,
          .linear_view_ops = linear_view_ops,
          .linear_view_values = linear_view_values,
          .linear_view_types = linear_view_types,
          .linear_view_count = linear_view_count,
          .scalar_access_ops = scalar_access_ops,
          .scalar_access_count = scalar_access_count,
      };
  return true;
}

static iree_status_t loom_workgroup_vector_layout_collect_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_workgroup_vector_layout_collector_t* collector =
      (loom_workgroup_vector_layout_collector_t*)user_data;
  (void)loom_workgroup_vector_layout_candidate_collect(collector, op);
  return iree_ok_status();
}

static iree_status_t loom_workgroup_vector_layout_rebuild_scalar_access(
    loom_rewriter_t* rewriter,
    const loom_workgroup_vector_layout_candidate_t* candidate,
    loom_op_t* access_op, bool* out_changed) {
  *out_changed = false;
  loom_module_t* module = rewriter->module;
  const bool is_load = loom_view_load_isa(access_op);
  const bool is_store = loom_view_store_isa(access_op);
  if (!is_load && !is_store) {
    return iree_ok_status();
  }
  const loom_value_id_t view_value =
      is_load ? loom_view_load_view(access_op)
              : loom_view_store_view(access_op);
  const loom_attribute_t static_indices =
      is_load ? loom_view_load_static_indices(access_op)
              : loom_view_store_static_indices(access_op);
  const loom_value_slice_t dynamic_indices =
      is_load ? loom_view_load_indices(access_op)
              : loom_view_store_indices(access_op);
  if (!loom_workgroup_vector_layout_static_indices_are_valid(
          static_indices, dynamic_indices, 2)) {
    return iree_ok_status();
  }

  loom_value_id_t axis0_value = LOOM_VALUE_ID_INVALID;
  int64_t axis0_static = INT64_MIN;
  loom_value_id_t axis1_value = LOOM_VALUE_ID_INVALID;
  int64_t axis1_static = INT64_MIN;
  iree_host_size_t dynamic_cursor = 0;
  if (static_indices.i64_array[0] == INT64_MIN) {
    axis0_value = dynamic_indices.values[dynamic_cursor++];
  } else {
    axis0_static = static_indices.i64_array[0];
  }
  if (static_indices.i64_array[1] == INT64_MIN) {
    axis1_value = dynamic_indices.values[dynamic_cursor++];
  } else {
    axis1_static = static_indices.i64_array[1];
  }
  if (dynamic_cursor != dynamic_indices.count) {
    return iree_ok_status();
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, access_op);
  const loom_location_id_t location = access_op->location;
  const loom_type_t index_type =
      loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);

  int64_t group_static = INT64_MIN;
  int64_t lane_static = INT64_MIN;
  loom_value_id_t group_value = LOOM_VALUE_ID_INVALID;
  loom_value_id_t lane_value = LOOM_VALUE_ID_INVALID;
  if (axis1_static != INT64_MIN) {
    if (axis1_static < 0) {
      return iree_ok_status();
    }
    group_static = axis1_static >> 5;
    lane_static = axis1_static & 31;
  } else {
    loom_op_t* add_five_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(5), index_type, location, &add_five_op));
    loom_op_t* add_mask_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(31), index_type, location, &add_mask_op));
    loom_op_t* group_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_shrui_build(
        builder, axis1_value, loom_index_constant_result(add_five_op), location,
        &group_op));
    loom_op_t* lane_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_andi_build(
        builder, axis1_value, loom_index_constant_result(add_mask_op), location,
        &lane_op));
    group_value = loom_index_shrui_result(group_op);
    lane_value = loom_index_andi_result(lane_op);
  }

  int64_t new_static_indices[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
  loom_value_id_t new_dynamic_indices[3];
  iree_host_size_t new_dynamic_count = 0;
  if (axis0_static != INT64_MIN) {
    new_static_indices[0] = axis0_static;
  } else {
    new_dynamic_indices[new_dynamic_count++] = axis0_value;
  }
  if (group_static != INT64_MIN) {
    new_static_indices[1] = group_static;
  } else {
    new_dynamic_indices[new_dynamic_count++] = group_value;
  }
  if (lane_static != INT64_MIN) {
    new_static_indices[2] = lane_static;
  } else {
    new_dynamic_indices[new_dynamic_count++] = lane_value;
  }
  (void)candidate;

  const loom_cache_policy_t policy = loom_cache_policy_cast(module, access_op);
  const loom_attribute_t cache_scope = loom_cache_policy_scope(policy);
  const loom_attribute_t cache_temporal = loom_cache_policy_temporal(policy);
  if (is_load) {
    loom_view_load_build_flags_t build_flags = 0;
    if (cache_scope.kind != 0) {
      build_flags |= LOOM_VIEW_LOAD_BUILD_FLAG_HAS_CACHE_SCOPE;
    }
    if (cache_temporal.kind != 0) {
      build_flags |= LOOM_VIEW_LOAD_BUILD_FLAG_HAS_CACHE_TEMPORAL;
    }
    loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* new_load_op = NULL;
    IREE_RETURN_IF_ERROR(loom_view_load_build(
        builder, build_flags, loom_view_load_memory_flags(access_op), view_value,
        new_dynamic_indices, new_dynamic_count, new_static_indices,
        IREE_ARRAYSIZE(new_static_indices),
        loom_view_load_cache_scope(access_op),
        loom_view_load_cache_temporal(access_op),
        loom_module_value_type(module, loom_view_load_result(access_op)),
        location, &new_load_op));
    loom_value_id_t replacement = loom_view_load_result(new_load_op);
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, access_op, &replacement, 1, value_checkpoint));
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
        rewriter, access_op, &replacement, 1));
  } else {
    loom_view_store_build_flags_t build_flags = 0;
    if (cache_scope.kind != 0) {
      build_flags |= LOOM_VIEW_STORE_BUILD_FLAG_HAS_CACHE_SCOPE;
    }
    if (cache_temporal.kind != 0) {
      build_flags |= LOOM_VIEW_STORE_BUILD_FLAG_HAS_CACHE_TEMPORAL;
    }
    loom_op_t* new_store_op = NULL;
    IREE_RETURN_IF_ERROR(loom_view_store_build(
        builder, build_flags, loom_view_store_memory_flags(access_op),
        loom_view_store_value(access_op), view_value, new_dynamic_indices,
        new_dynamic_count, new_static_indices,
        IREE_ARRAYSIZE(new_static_indices),
        loom_view_store_cache_scope(access_op),
        loom_view_store_cache_temporal(access_op), location, &new_store_op));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, access_op));
  }
  *out_changed = true;
  return iree_ok_status();
}

static iree_status_t loom_workgroup_vector_layout_apply_candidate(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    const loom_workgroup_vector_layout_candidate_t* candidate) {
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = candidate->alloca_op->location;
  const loom_type_t index_type =
      loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const loom_type_t offset_type =
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);

  loom_builder_set_before(builder, candidate->alloca_op);
  loom_value_id_t groups_value = LOOM_VALUE_ID_INVALID;
  loom_op_t* new_byte_length_op = NULL;
  if (candidate->groups_dynamic) {
    loom_op_t* five_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(5), index_type, location, &five_op));
    loom_op_t* groups_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_shrui_build(
        builder, candidate->width_value, loom_index_constant_result(five_op),
        location, &groups_op));
    groups_value = loom_index_shrui_result(groups_op);
    const int64_t stride_bytes = candidate->outer *
                                 LOOM_WORKGROUP_VECTOR_LAYOUT_STRIDE_LANES *
                                 candidate->element_bytes;
    loom_op_t* stride_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(stride_bytes), offset_type, location,
        &stride_op));
    IREE_RETURN_IF_ERROR(loom_index_scale_build(
        builder, groups_value, loom_index_constant_result(stride_op),
        offset_type, location, &new_byte_length_op));
  } else {
    const int64_t padded_bytes = candidate->outer * candidate->groups_static *
                                 LOOM_WORKGROUP_VECTOR_LAYOUT_STRIDE_LANES *
                                 candidate->element_bytes;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(padded_bytes), offset_type, location,
        &new_byte_length_op));
  }
  const loom_value_id_t new_byte_length =
      loom_index_constant_isa(new_byte_length_op)
          ? loom_index_constant_result(new_byte_length_op)
          : loom_index_scale_result(new_byte_length_op);

  loom_overflow_dim_t dimensions[3] = {
      loom_dim_pack_static(candidate->outer),
      candidate->groups_dynamic
          ? loom_dim_pack_dynamic((uint64_t)groups_value)
          : loom_dim_pack_static(candidate->groups_static),
      loom_dim_pack_static(LOOM_WORKGROUP_VECTOR_LAYOUT_STRIDE_LANES),
  };
  const uint8_t type_flags =
      candidate->groups_dynamic ? 0 : LOOM_TYPE_FLAG_ALL_STATIC;

  for (uint32_t i = 0; i < candidate->linear_view_count; ++i) {
    loom_type_t padded_type = {0};
    padded_type.header = loom_type_make_header(
        LOOM_TYPE_VIEW, candidate->element_type, 3, type_flags);
    padded_type.dims[0] = (uint64_t)(uintptr_t)dimensions;
    padded_type.encoding_id = 0;
    padded_type.encoding_flags = 0;
    padded_type = loom_type_view_with_alignment(
        padded_type,
        loom_type_view_alignment(candidate->linear_view_types[i]));
    IREE_RETURN_IF_ERROR(loom_rewriter_set_value_type(
        rewriter, candidate->linear_view_values[i], padded_type));
  }
  {
    loom_type_t padded_type = {0};
    padded_type.header = loom_type_make_header(
        LOOM_TYPE_VIEW, candidate->element_type, 3, type_flags);
    padded_type.dims[0] = (uint64_t)(uintptr_t)dimensions;
    padded_type.encoding_id = 0;
    padded_type.encoding_flags = 0;
    padded_type = loom_type_view_with_alignment(
        padded_type,
        loom_type_view_alignment(candidate->group_view_type));
    IREE_RETURN_IF_ERROR(loom_rewriter_set_value_type(
        rewriter, candidate->group_view_value, padded_type));
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
      rewriter, candidate->alloca_op, candidate->byte_length_operand_index,
      new_byte_length));

  for (uint32_t i = 0; i < candidate->scalar_access_count; ++i) {
    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_workgroup_vector_layout_rebuild_scalar_access(
        rewriter, candidate, candidate->scalar_access_ops[i], &changed));
    if (!changed) {
      return iree_make_status(
          IREE_STATUS_INTERNAL,
          "workgroup vector layout candidate changed before rewrite");
    }
  }
  ++loom_workgroup_vector_layout_statistics(pass)->layouts_selected;
  return iree_ok_status();
}

iree_status_t loom_workgroup_vector_layout_run(loom_pass_t* pass,
                                               loom_module_t* module,
                                               loom_func_like_t function) {
  if (!loom_func_like_body(function)) {
    return iree_ok_status();
  }
  const loom_target_facts_t* target_facts = NULL;
  bool target_resolved = false;
  IREE_RETURN_IF_ERROR(loom_target_pass_resolve_function_facts(
      pass, module, function, &target_resolved, &target_facts));
  if (!target_resolved || target_facts == NULL ||
      !iree_string_view_equal(target_facts->fact_type->name,
                              IREE_SV("amdgpu"))) {
    return iree_ok_status();
  }

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(pass->arena->block_pool, &scratch_arena);
  loom_workgroup_vector_layout_collector_t collector = {
      .module = module,
      .arena = &scratch_arena,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_workgroup_vector_layout_collect_callback,
          .user_data = &collector,
      },
      &walk_result);
  if (iree_status_is_ok(status) && collector.candidate_count != 0) {
    loom_rewriter_t rewriter;
    loom_rewriter_initialize(&rewriter, module, pass->arena);
    for (iree_host_size_t i = 0; i < collector.candidate_count; ++i) {
      const loom_workgroup_vector_layout_candidate_t* candidate =
          &collector.candidates[i];
      if (iree_any_bit_set(candidate->alloca_op->flags, LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      if (module->values.count >= UINT16_MAX - 2) {
        break;
      }
      status = loom_workgroup_vector_layout_apply_candidate(pass, &rewriter,
                                                            candidate);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    loom_rewriter_deinitialize(&rewriter);
  }
  iree_arena_deinitialize(&scratch_arena);
  return status;
}
