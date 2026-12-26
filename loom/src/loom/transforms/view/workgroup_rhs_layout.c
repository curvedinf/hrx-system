// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/workgroup_rhs_layout.h"

#include <inttypes.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/encoding/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/options.h"
#include "loom/pass/report.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/pass_environment.h"
#include "loom/util/walk.h"

// AMDGPU LDS is split into 32 four-byte banks (128-byte address period).
// A row stride that is an exact multiple of the bank period places successive
// fragment rows on the same bank sequence. Padding by two banks (8 bytes)
// distributes those accesses across distinct banks while keeping row starts
// naturally aligned for 8/16/32-bit element payloads.
#define LOOM_WORKGROUP_RHS_LAYOUT_BANK_PERIOD_BYTES 128
#define LOOM_WORKGROUP_RHS_LAYOUT_PAD_BYTES 8

#define LOOM_WORKGROUP_RHS_LAYOUT_STATISTICS(V, statistics_type)       \
  V(statistics_type, layouts_selected, "layouts-selected",             \
    "Number of workgroup matrix layouts padded for bank service.")

LOOM_PASS_STATISTICS_DEFINE(loom_workgroup_rhs_layout_statistics,
                            loom_workgroup_rhs_layout_statistics_t,
                            LOOM_WORKGROUP_RHS_LAYOUT_STATISTICS)

static const loom_pass_info_t loom_workgroup_rhs_layout_pass_info_storage = {
    .name = IREE_SVL("workgroup-rhs-layout"),
    .description = IREE_SVL(
        "Pad bank-conflicting rank-2 workgroup matrix views used by RHS "
        "fragments."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_workgroup_rhs_layout_statistics_layout,
};

const loom_pass_info_t* loom_workgroup_rhs_layout_pass_info(void) {
  return &loom_workgroup_rhs_layout_pass_info_storage;
}

typedef struct loom_workgroup_rhs_layout_candidate_t {
  loom_op_t* alloca_op;
  loom_value_id_t alloca_value;
  loom_value_id_t byte_length_value;
  uint16_t byte_length_operand_index;
  loom_op_t** view_ops;
  uint32_t view_count;
  int64_t rows;
  int64_t columns;
  int64_t element_bytes;
  int64_t new_bytes;
  int64_t stride;
  bool resize_allocation;
} loom_workgroup_rhs_layout_candidate_t;

typedef struct loom_workgroup_rhs_layout_collector_t {
  loom_module_t* module;
  iree_arena_allocator_t* arena;
  loom_workgroup_rhs_layout_candidate_t* candidates;
  iree_host_size_t candidate_count;
  iree_host_size_t candidate_capacity;
} loom_workgroup_rhs_layout_collector_t;

static bool loom_workgroup_rhs_layout_index_constant_zero(
    const loom_module_t* module, loom_value_id_t value_id) {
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
  return loom_attr_as_i64(loom_index_constant_value(def_op)) == 0;
}

static bool loom_workgroup_rhs_layout_view_use_allowed(const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_VIEW_LOAD:
    case LOOM_OP_VIEW_STORE:
    case LOOM_OP_VECTOR_LOAD:
    case LOOM_OP_VECTOR_STORE:
    case LOOM_OP_VECTOR_LOAD_MASK:
    case LOOM_OP_VECTOR_STORE_MASK:
    case LOOM_OP_VECTOR_FRAGMENT_LOAD:
    case LOOM_OP_VECTOR_FRAGMENT_STORE:
      return true;
    default:
      return false;
  }
}

static bool loom_workgroup_rhs_layout_candidate_collect(
    loom_workgroup_rhs_layout_collector_t* collector, loom_op_t* alloca_op) {
  if (!loom_buffer_alloca_isa(alloca_op)) return false;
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

  iree_host_size_t use_total = buffer_value->use_count;
  loom_op_t** view_ops = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, use_total, sizeof(*view_ops), (void**)&view_ops))) {
    return false;
  }
  uint32_t view_count = 0;
  int64_t rows = 0;
  int64_t columns = 0;
  int64_t element_bytes = 0;
  bool all_byte_offsets_zero = true;
  bool has_rhs_fragment_load = false;
  bool has_lhs_fragment_load = false;
  bool has_fragment_store = false;
  const loom_use_t* use = NULL;
  loom_value_for_each_use(buffer_value, use) {
    loom_op_t* user_op = loom_use_user_op(*use);
    if (!loom_buffer_view_isa(user_op) ||
        loom_use_operand_index(*use) != 0 || view_count >= use_total) {
      return false;
    }
    const loom_value_id_t byte_offset = loom_buffer_view_byte_offset(user_op);
    if (!loom_workgroup_rhs_layout_index_constant_zero(module, byte_offset)) {
      all_byte_offsets_zero = false;
    }
    const loom_value_id_t view = loom_buffer_view_result(user_op);
    loom_value_t* view_value = loom_module_value(module, view);
    if (loom_value_has_attribute_uses(view_value)) {
      return false;
    }
    const loom_type_t view_type = view_value->type;
    if (!loom_type_is_view(view_type) || loom_type_rank(view_type) != 2 ||
        loom_type_has_encoding(view_type) ||
        loom_type_has_reference_element(view_type) ||
        loom_type_dim_is_dynamic_at(view_type, 0) ||
        loom_type_dim_is_dynamic_at(view_type, 1)) {
      return false;
    }
    const int64_t view_rows = loom_type_dim_static_size_at(view_type, 0);
    const int64_t view_columns = loom_type_dim_static_size_at(view_type, 1);
    const loom_scalar_type_t element_type =
        loom_type_element_type(view_type);
    const int32_t bit_width = loom_scalar_type_bitwidth(element_type);
    if (view_rows <= 0 || view_columns <= 0 ||
        (bit_width != 8 && bit_width != 16 && bit_width != 32)) {
      return false;
    }
    const int64_t view_element_bytes = bit_width / 8;
    if (view_count == 0) {
      rows = view_rows;
      columns = view_columns;
      element_bytes = view_element_bytes;
    } else if (view_rows != rows || view_columns != columns ||
               view_element_bytes != element_bytes) {
      return false;
    }
    bool has_allowed_use = false;
    const loom_use_t* view_use = NULL;
    loom_value_for_each_use(view_value, view_use) {
      loom_op_t* view_user = loom_use_user_op(*view_use);
      if (!loom_workgroup_rhs_layout_view_use_allowed(view_user)) {
        return false;
      }
      has_allowed_use = true;
      if (loom_vector_fragment_load_isa(view_user)) {
        if (loom_vector_fragment_load_role(view_user) ==
            LOOM_VECTOR_ROLE_RHS) {
          has_rhs_fragment_load = true;
        } else if (loom_vector_fragment_load_role(view_user) ==
                   LOOM_VECTOR_ROLE_LHS) {
          has_lhs_fragment_load = true;
        }
      } else if (loom_vector_fragment_store_isa(view_user)) {
        has_fragment_store = true;
      }
    }
    if (!has_allowed_use) {
      return false;
    }
    view_ops[view_count++] = user_op;
  }
  if (!has_rhs_fragment_load || view_count == 0) {
    return false;
  }
  if (rows < 16 || columns < 16) {
    return false;
  }
  const bool bank_period_stride =
      (columns * element_bytes) % LOOM_WORKGROUP_RHS_LAYOUT_BANK_PERIOD_BYTES ==
      0;
  // Bank-period strides need padding and storage growth, which is only safe
  // when every view starts at offset zero. Smaller or non-bank-period strides
  // can transpose in place whenever the transposed span fits inside the
  // original row-major span; fragment loads then become contiguous without
  // changing any view base offsets. Restrict the in-place transpose to
  // buffers whose only fragment access is the RHS load so LHS fragments and
  // stored fragments keep their existing layout.
  const bool in_place_transpose =
      !bank_period_stride && columns <= rows && !has_lhs_fragment_load &&
      !has_fragment_store;
  if (!bank_period_stride && !in_place_transpose) {
    return false;
  }
  if (bank_period_stride &&
      (!all_byte_offsets_zero ||
       LOOM_WORKGROUP_RHS_LAYOUT_PAD_BYTES % element_bytes != 0)) {
    return false;
  }
  const int64_t pad_elements = bank_period_stride
                                   ? LOOM_WORKGROUP_RHS_LAYOUT_PAD_BYTES /
                                         element_bytes
                                   : 0;
  int64_t stride = 0;
  if (!iree_checked_add_i64(columns, pad_elements, &stride) ||
      (bank_period_stride && rows > stride)) {
    return false;
  }
  int64_t row_span = 0;
  if (!iree_checked_mul_i64(columns - 1, stride, &row_span)) {
    return false;
  }
  int64_t max_offset = 0;
  if (!iree_checked_add_i64(rows - 1, row_span, &max_offset)) {
    return false;
  }
  int64_t element_count = 0;
  if (!iree_checked_add_i64(max_offset, 1, &element_count)) {
    return false;
  }
  int64_t required_bytes = 0;
  if (!iree_checked_mul_i64(element_count, element_bytes, &required_bytes)) {
    return false;
  }
  int64_t aligned_bytes = required_bytes;
  if (bank_period_stride) {
    int64_t alignment = loom_buffer_alloca_base_alignment(alloca_op);
    if (alignment <= 0) {
      alignment = 1;
    }
    if (alignment & (alignment - 1)) {
      return false;
    }
    if (!iree_checked_add_i64(required_bytes, alignment - 1, &aligned_bytes)) {
      return false;
    }
    aligned_bytes = (aligned_bytes / alignment) * alignment;
  } else {
    // The in-place transpose must not overlap neighboring views, so the
    // transposed footprint must fit inside the original row-major footprint.
    int64_t original_elements = 0;
    int64_t original_bytes = 0;
    if (!iree_checked_mul_i64(rows, columns, &original_elements) ||
        !iree_checked_mul_i64(original_elements, element_bytes,
                              &original_bytes) ||
        required_bytes > original_bytes) {
      return false;
    }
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
  if (bank_period_stride && !found_byte_length) {
    return false;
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
      (loom_workgroup_rhs_layout_candidate_t){
          .alloca_op = alloca_op,
          .alloca_value = alloca_value,
          .byte_length_value = byte_length,
          .byte_length_operand_index = byte_length_operand_index,
          .view_ops = view_ops,
          .view_count = view_count,
          .rows = rows,
          .columns = columns,
          .element_bytes = element_bytes,
          .new_bytes = aligned_bytes,
          .stride = stride,
          .resize_allocation = bank_period_stride,
      };
  return true;
}

static iree_status_t loom_workgroup_rhs_layout_collect_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_workgroup_rhs_layout_collector_t* collector =
      (loom_workgroup_rhs_layout_collector_t*)user_data;
  (void)loom_workgroup_rhs_layout_candidate_collect(collector, op);
  return iree_ok_status();
}

iree_status_t loom_workgroup_rhs_layout_run(loom_pass_t* pass,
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
  loom_workgroup_rhs_layout_collector_t collector = {
      .module = module,
      .arena = &scratch_arena,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_workgroup_rhs_layout_collect_callback,
          .user_data = &collector,
      },
      &walk_result);
  if (iree_status_is_ok(status) && collector.candidate_count != 0) {
    loom_rewriter_t rewriter;
    loom_rewriter_initialize(&rewriter, module, pass->arena);
    for (iree_host_size_t i = 0; i < collector.candidate_count; ++i) {
      const loom_workgroup_rhs_layout_candidate_t* candidate =
          &collector.candidates[i];
      if (iree_any_bit_set(candidate->alloca_op->flags, LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      if (module->values.count >= UINT16_MAX - 2) {
        break;
      }
      loom_builder_set_before(&rewriter.builder, candidate->alloca_op);
      const int64_t strides[2] = {1, candidate->stride};
      loom_op_t* layout_op = NULL;
      status = loom_encoding_layout_strided_build(
          &rewriter.builder, NULL, 0, strides, IREE_ARRAYSIZE(strides),
          loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
          candidate->alloca_op->location, &layout_op);
      if (!iree_status_is_ok(status)) {
        break;
      }
      const loom_value_id_t layout_value =
          loom_encoding_layout_strided_result(layout_op);
      if (candidate->resize_allocation) {
        loom_op_t* size_op = NULL;
        const loom_type_t byte_length_type = loom_module_value_type(
            module, candidate->byte_length_value);
        status = loom_index_constant_build(
            &rewriter.builder, loom_attr_i64(candidate->new_bytes),
            byte_length_type, candidate->alloca_op->location, &size_op);
        if (!iree_status_is_ok(status)) {
          break;
        }
        status = loom_rewriter_set_operand(
            &rewriter, candidate->alloca_op,
            candidate->byte_length_operand_index,
            loom_index_constant_result(size_op));
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      for (uint32_t j = 0; j < candidate->view_count; ++j) {
        loom_op_t* view_op = candidate->view_ops[j];
        const loom_value_id_t view_value = loom_buffer_view_result(view_op);
        loom_type_t view_type = loom_module_value_type(module, view_value);
        view_type.encoding_id = (uint16_t)layout_value;
        view_type.encoding_flags = LOOM_ENCODING_FLAG_SSA;
        status = loom_rewriter_set_value_type(&rewriter, view_value, view_type);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      loom_workgroup_rhs_layout_statistics(pass)->layouts_selected++;
    }
    loom_rewriter_deinitialize(&rewriter);
  }
  iree_arena_deinitialize(&scratch_arena);
  return status;
}
