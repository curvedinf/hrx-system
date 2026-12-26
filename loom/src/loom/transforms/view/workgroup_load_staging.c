// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/workgroup_load_staging.h"

#include <inttypes.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/cache.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/types.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/pass_environment.h"
#include "loom/util/walk.h"

// A group of independent subgroup columns commonly shares one input row. Each
// subgroup loads the same 32-element f32 blocks from global memory. Stage the
// row into workgroup storage with a 36-element padded stride: the extra four
// lanes rotate the LDS bank start by four banks per block, so 128-bit staged
// reads from different lanes avoid the 32-bank period collision. The 18 KiB
// cap keeps the allocation within the 64 KiB MI100 workgroup limit while still
// covering common hidden widths, and loads outside the cap retain their global
// path.
#define LOOM_WORKGROUP_LOAD_STAGING_BLOCK_ELEMENTS 32
#define LOOM_WORKGROUP_LOAD_STAGING_VECTOR_ELEMENTS 16
#define LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS 128
#define LOOM_WORKGROUP_LOAD_STAGING_STAGE_STRIDE 36
#define LOOM_WORKGROUP_LOAD_STAGING_ELEMENT_BYTES 4
#define LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS 4
#define LOOM_WORKGROUP_LOAD_STAGING_BYTE_COUNT                            \
  (LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS *                             \
   LOOM_WORKGROUP_LOAD_STAGING_STAGE_STRIDE *                            \
   LOOM_WORKGROUP_LOAD_STAGING_ELEMENT_BYTES)

static const loom_pass_info_t kWorkgroupLoadStagingPassInfo = {
    .name = IREE_SVL("workgroup-load-staging"),
    .description = IREE_SVL(
        "Stage subgroup-replicated read-only row loads into padded workgroup "
        "memory."),
    .kind = LOOM_PASS_FUNCTION,
};

const loom_pass_info_t* loom_workgroup_load_staging_pass_info(void) {
  return &kWorkgroupLoadStagingPassInfo;
}

typedef struct loom_wls_load_t {
  loom_op_t* op;
  int64_t column;
} loom_wls_load_t;

typedef struct loom_wls_candidate_t {
  loom_op_t* loop_op;
  loom_op_t* top_op;
  loom_value_id_t source_buffer;
  loom_value_id_t source_view;
  loom_value_id_t row_value;
  loom_value_id_t block_value;
  loom_value_id_t blocks_value;
  int64_t blocks_static;
  // Statically evaluated block count (0 when not compile-time constant).
  int64_t blocks_constant;
  loom_value_id_t outer_dim_value;
  bool outer_dim_dynamic;
  int64_t outer_dim_static;
  uint32_t workgroup_threads;
  loom_wls_load_t* loads;
  uint16_t load_count;
} loom_wls_candidate_t;

typedef struct loom_wls_collector_t {
  const loom_module_t* module;
  loom_func_like_t function;
  const loom_block_t* entry_block;
  loom_value_fact_table_t* facts;
  iree_arena_allocator_t* arena;
  uint32_t workgroup_threads;
  loom_wls_candidate_t* candidates;
  iree_host_size_t candidate_count;
  iree_host_size_t candidate_capacity;
} loom_wls_collector_t;

static bool loom_wls_constant_i64(const loom_module_t* module,
                                  loom_value_id_t value_id, int64_t* out_value) {
  if (value_id == LOOM_VALUE_ID_INVALID || value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL || !loom_index_constant_isa(def)) {
    return false;
  }
  *out_value = loom_attr_as_i64(loom_index_constant_value(def));
  return true;
}

// Bounded evaluator for non-negative index expressions used in row geometry.
// Static call-site specialization materializes widths, and the block count is a
// shift/division of that constant; folding it lets staging size its workgroup
// storage to the exact row instead of reserving the worst-case cap.
static bool loom_wls_eval_constant_i64(const loom_module_t* module,
                                       loom_value_id_t value_id,
                                       uint32_t depth, int64_t* out_value) {
  if (depth > 16 || value_id == LOOM_VALUE_ID_INVALID ||
      value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL) {
    return false;
  }
  if (loom_index_constant_isa(def)) {
    const int64_t constant = loom_attr_as_i64(loom_index_constant_value(def));
    if (constant < 0 || constant > (1LL << 30)) {
      return false;
    }
    *out_value = constant;
    return true;
  }
  int64_t operands[3] = {0, 0, 0};
  uint16_t operand_count = 0;
  const loom_value_id_t* operand_ids = loom_op_const_operands(def);
  switch (def->kind) {
    case LOOM_OP_INDEX_CAST:
    case LOOM_OP_INDEX_ADD:
    case LOOM_OP_INDEX_SUB:
    case LOOM_OP_INDEX_MUL:
    case LOOM_OP_INDEX_SCALE:
    case LOOM_OP_INDEX_MADD:
    case LOOM_OP_INDEX_DIV:
    case LOOM_OP_INDEX_REM:
    case LOOM_OP_INDEX_ANDI:
    case LOOM_OP_INDEX_ORI:
    case LOOM_OP_INDEX_XORI:
    case LOOM_OP_INDEX_SHLI:
    case LOOM_OP_INDEX_SHRSI:
    case LOOM_OP_INDEX_SHRUI:
      operand_count = def->operand_count;
      break;
    case LOOM_OP_INDEX_ASSUME:
      if (def->result_count == 0 ||
          loom_index_assume_results(def).values[0] != value_id ||
          def->operand_count == 0) {
        return false;
      }
      operand_count = 1;
      break;
    default:
      return false;
  }
  if (operand_count == 0 || operand_count > IREE_ARRAYSIZE(operands)) {
    return false;
  }
  for (uint16_t i = 0; i < operand_count; ++i) {
    if (!loom_wls_eval_constant_i64(module, operand_ids[i], depth + 1,
                                    &operands[i])) {
      return false;
    }
  }
  int64_t result = 0;
  switch (def->kind) {
    case LOOM_OP_INDEX_CAST:
      result = operands[0];
      break;
    case LOOM_OP_INDEX_ADD:
      result = operands[0] + operands[1];
      break;
    case LOOM_OP_INDEX_SUB:
      result = operands[0] - operands[1];
      break;
    case LOOM_OP_INDEX_MUL:
      result = operands[0] * operands[1];
      break;
    case LOOM_OP_INDEX_SCALE:
      result = operands[0] * operands[1];
      break;
    case LOOM_OP_INDEX_MADD:
      result = operands[0] * operands[1] + operands[2];
      break;
    case LOOM_OP_INDEX_DIV:
      if (operands[1] <= 0) return false;
      result = operands[0] / operands[1];
      break;
    case LOOM_OP_INDEX_REM:
      if (operands[1] <= 0) return false;
      result = operands[0] % operands[1];
      break;
    case LOOM_OP_INDEX_ANDI:
      result = operands[0] & operands[1];
      break;
    case LOOM_OP_INDEX_ORI:
      result = operands[0] | operands[1];
      break;
    case LOOM_OP_INDEX_XORI:
      result = operands[0] ^ operands[1];
      break;
    case LOOM_OP_INDEX_SHLI:
      if (operands[1] >= 31) return false;
      result = operands[0] << operands[1];
      break;
    case LOOM_OP_INDEX_SHRSI:
      if (operands[1] >= 31) return false;
      result = operands[0] >> operands[1];
      break;
    case LOOM_OP_INDEX_SHRUI:
      if (operands[1] >= 31) return false;
      result = operands[0] >> operands[1];
      break;
    case LOOM_OP_INDEX_ASSUME:
      result = operands[0];
      break;
    default:
      return false;
  }
  if (result < 0 || result > (1LL << 30)) {
    return false;
  }
  *out_value = result;
  return true;
}

static bool loom_wls_defined_before(const loom_module_t* module,
                                    loom_value_id_t value_id,
                                    const loom_op_t* anchor_op) {
  if (value_id == LOOM_VALUE_ID_INVALID || value_id >= module->values.count ||
      anchor_op == NULL || anchor_op->parent_block == NULL) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    // Entry block arguments dominate the top-level anchor in the same block.
    return loom_value_def_block(value) == anchor_op->parent_block;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL || def->parent_block != anchor_op->parent_block) {
    return false;
  }
  for (const loom_op_t* cursor = anchor_op->parent_block->first_op;
       cursor != NULL; cursor = cursor->next_op) {
    if (cursor == anchor_op) {
      return false;
    }
    if (cursor == def) {
      return true;
    }
  }
  return false;
}

// Returns true for pure address expressions that can be rebuilt at an earlier
// insertion point without changing memory effects or value semantics.
static bool loom_wls_index_op_supported(const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_INDEX_CONSTANT:
    case LOOM_OP_INDEX_CAST:
    case LOOM_OP_INDEX_ADD:
    case LOOM_OP_INDEX_SUB:
    case LOOM_OP_INDEX_MUL:
    case LOOM_OP_INDEX_SCALE:
    case LOOM_OP_INDEX_MADD:
    case LOOM_OP_INDEX_ANDI:
    case LOOM_OP_INDEX_ORI:
    case LOOM_OP_INDEX_XORI:
    case LOOM_OP_INDEX_SHLI:
    case LOOM_OP_INDEX_SHRUI:
    case LOOM_OP_INDEX_MAX:
    case LOOM_OP_INDEX_MIN:
    case LOOM_OP_INDEX_CMP:
      return true;
    default:
      return false;
  }
}

static bool loom_wls_value_can_materialize(const loom_module_t* module,
                                           loom_value_id_t value_id,
                                           const loom_op_t* anchor_op,
                                           uint32_t depth) {
  if (depth > 32) {
    return false;
  }
  if (loom_wls_defined_before(module, value_id, anchor_op)) {
    return true;
  }
  if (value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL || !loom_wls_index_op_supported(def)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (!loom_wls_value_can_materialize(module, operands[i], anchor_op,
                                        depth + 1)) {
      return false;
    }
  }
  return true;
}

typedef struct loom_wls_memo_t {
  loom_value_id_t source;
  loom_value_id_t target;
} loom_wls_memo_t;

typedef struct loom_wls_materializer_t {
  const loom_module_t* module;
  loom_builder_t* builder;
  const loom_op_t* anchor_op;
  loom_wls_memo_t memo[64];
  uint32_t memo_count;
} loom_wls_materializer_t;

static bool loom_wls_materialize_value(loom_wls_materializer_t* materializer,
                                       loom_value_id_t value_id,
                                       loom_value_id_t* out_value) {
  if (loom_wls_defined_before(materializer->module, value_id,
                              materializer->anchor_op)) {
    *out_value = value_id;
    return true;
  }
  for (uint32_t i = 0; i < materializer->memo_count; ++i) {
    if (materializer->memo[i].source == value_id) {
      *out_value = materializer->memo[i].target;
      return true;
    }
  }
  if (value_id >= materializer->module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(materializer->module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL || !loom_wls_index_op_supported(def)) {
    return false;
  }
  loom_builder_t* builder = materializer->builder;
  const loom_location_id_t location = def->location;
  loom_value_id_t result = LOOM_VALUE_ID_INVALID;
  const loom_value_id_t* operands = loom_op_const_operands(def);
  uint16_t materialized_count = 0;
  loom_value_id_t materialized[3] = {
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
  };
  if (def->operand_count > IREE_ARRAYSIZE(materialized)) {
    return false;
  }
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (!loom_wls_materialize_value(materializer, operands[i],
                                    &materialized[i])) {
      return false;
    }
    ++materialized_count;
  }
  const loom_type_t result_type =
      loom_module_value_type(materializer->module, value_id);
  loom_op_t* new_op = NULL;
  switch (def->kind) {
    case LOOM_OP_INDEX_CONSTANT: {
      if (iree_status_is_ok(loom_index_constant_build(
              builder, loom_index_constant_value(def), result_type, location,
              &new_op))) {
        result = loom_index_constant_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_CAST: {
      const loom_type_t input_type =
          loom_module_value_type(materializer->module, operands[0]);
      if (iree_status_is_ok(loom_index_cast_build(
              builder, materialized[0], input_type, result_type, location,
              &new_op))) {
        result = loom_index_cast_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_ADD: {
      if (iree_status_is_ok(loom_index_add_build(
              builder, materialized[0], materialized[1], result_type, location,
              &new_op))) {
        result = loom_index_add_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_SUB: {
      if (iree_status_is_ok(loom_index_sub_build(
              builder, materialized[0], materialized[1], result_type, location,
              &new_op))) {
        result = loom_index_sub_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_MUL: {
      if (iree_status_is_ok(loom_index_mul_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_mul_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_SCALE: {
      if (iree_status_is_ok(loom_index_scale_build(
              builder, materialized[0], materialized[1], result_type, location,
              &new_op))) {
        result = loom_index_scale_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_MADD: {
      if (iree_status_is_ok(loom_index_madd_build(
              builder, materialized[0], materialized[1], materialized[2],
              location, &new_op))) {
        result = loom_index_madd_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_ANDI: {
      if (iree_status_is_ok(loom_index_andi_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_andi_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_ORI: {
      if (iree_status_is_ok(loom_index_ori_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_ori_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_XORI: {
      if (iree_status_is_ok(loom_index_xori_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_xori_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_SHLI: {
      if (iree_status_is_ok(loom_index_shli_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_shli_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_SHRUI: {
      if (iree_status_is_ok(loom_index_shrui_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_shrui_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_MAX: {
      if (iree_status_is_ok(loom_index_max_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_max_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_MIN: {
      if (iree_status_is_ok(loom_index_min_build(
              builder, materialized[0], materialized[1], location, &new_op))) {
        result = loom_index_min_result(new_op);
      }
      break;
    }
    case LOOM_OP_INDEX_CMP: {
      if (iree_status_is_ok(loom_index_cmp_build(
              builder, loom_index_cmp_predicate(def), materialized[0],
              materialized[1], location, &new_op))) {
        result = loom_index_cmp_result(new_op);
      }
      break;
    }
    default:
      break;
  }
  if (new_op == NULL || result == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  if (materializer->memo_count < IREE_ARRAYSIZE(materializer->memo)) {
    materializer->memo[materializer->memo_count++] = (loom_wls_memo_t){
        .source = value_id,
        .target = result,
    };
  }
  *out_value = result;
  return true;
}

// Conservative check whether |value| may alias the function argument buffer
// |target_buffer|. Unknown view-producing operations are treated as aliasing.
static bool loom_wls_value_may_alias_buffer(const loom_module_t* module,
                                            loom_value_id_t value_id,
                                            loom_value_id_t target_buffer,
                                            uint32_t depth) {
  if (value_id == LOOM_VALUE_ID_INVALID || value_id >= module->values.count ||
      depth > 24) {
    return false;
  }
  if (value_id == target_buffer) {
    return true;
  }
  const loom_type_t type = loom_module_value_type(module, value_id);
  if (!loom_type_is_buffer(type) && !loom_type_is_view(type)) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def == NULL) {
    return false;
  }
  if (loom_buffer_alloca_isa(def) || loom_view_alloca_isa(def)) {
    return false;
  }
  if (loom_buffer_view_isa(def)) {
    return loom_wls_value_may_alias_buffer(
        module, loom_buffer_view_buffer(def), target_buffer, depth + 1);
  }
  if (loom_view_subview_isa(def)) {
    return loom_wls_value_may_alias_buffer(
        module, loom_view_subview_source(def), target_buffer, depth + 1);
  }
  const uint16_t result_index = loom_value_def_index(value);
  if ((loom_buffer_assume_alignment_isa(def) ||
       loom_buffer_assume_noalias_isa(def) ||
       loom_buffer_duplicate_isa(def)) &&
      result_index < def->operand_count) {
    return loom_wls_value_may_alias_buffer(
        module, loom_op_const_operands(def)[result_index], target_buffer,
        depth + 1);
  }
  if (loom_buffer_assume_same_root_isa(def)) {
    return loom_wls_value_may_alias_buffer(
               module, loom_buffer_assume_same_root_buffer(def), target_buffer,
               depth + 1) ||
           loom_wls_value_may_alias_buffer(
               module, loom_buffer_assume_same_root_root(def), target_buffer,
               depth + 1);
  }
  bool saw_memory_operand = false;
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    const loom_type_t operand_type =
        loom_module_value_type(module, operands[i]);
    if (!loom_type_is_buffer(operand_type) &&
        !loom_type_is_view(operand_type)) {
      continue;
    }
    saw_memory_operand = true;
    if (loom_wls_value_may_alias_buffer(module, operands[i], target_buffer,
                                        depth + 1)) {
      return true;
    }
  }
  return !saw_memory_operand;
}

typedef struct loom_wls_write_scan_t {
  const loom_module_t* module;
  loom_value_id_t target_buffer;
  bool writes;
} loom_wls_write_scan_t;

static iree_status_t loom_wls_write_scan_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_wls_write_scan_t* scan = (loom_wls_write_scan_t*)user_data;
  if (scan->writes || iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(scan->module, op);
  if (!loom_traits_may_write(traits)) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    if (loom_wls_value_may_alias_buffer(scan->module, operands[i],
                                        scan->target_buffer, 0)) {
      scan->writes = true;
      break;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_wls_function_writes_buffer(
    const loom_module_t* module, loom_func_like_t function,
    loom_value_id_t target_buffer, bool* out_writes) {
  loom_wls_write_scan_t scan = {
      .module = module,
      .target_buffer = target_buffer,
      .writes = false,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  IREE_RETURN_IF_ERROR(loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_wls_write_scan_callback,
          .user_data = &scan,
      },
      &walk_result));
  *out_writes = scan.writes;
  return iree_ok_status();
}

static bool loom_wls_is_f32_vector16(loom_type_t type) {
  return loom_type_is_vector(type) && loom_type_rank(type) == 1 &&
         !loom_type_dim_is_dynamic_at(type, 0) &&
         loom_type_dim_static_size_at(type, 0) ==
             LOOM_WORKGROUP_LOAD_STAGING_VECTOR_ELEMENTS &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_F32;
}

static const loom_op_t* loom_wls_top_level_op(const loom_op_t* op,
                                              const loom_op_t* function_op) {
  const loom_op_t* current = op;
  while (current != NULL && current->parent_op != NULL &&
         current->parent_op != function_op) {
    current = current->parent_op;
  }
  if (current == NULL || current->parent_op != function_op) {
    return NULL;
  }
  return current;
}

static loom_value_id_t loom_wls_resolve_buffer_root(
    const loom_module_t* module, loom_value_id_t value_id) {
  for (uint32_t depth = 0; depth < 16; ++depth) {
    if (value_id == LOOM_VALUE_ID_INVALID || value_id >= module->values.count) {
      return LOOM_VALUE_ID_INVALID;
    }
    const loom_value_t* value = loom_module_value(module, value_id);
    if (loom_value_is_block_arg(value)) {
      return loom_type_is_buffer(value->type) ? value_id
                                              : LOOM_VALUE_ID_INVALID;
    }
    const loom_op_t* def = loom_value_def_op(value);
    if (def == NULL) {
      return LOOM_VALUE_ID_INVALID;
    }
    if (loom_buffer_assume_memory_space_isa(def)) {
      value_id = loom_buffer_assume_memory_space_buffer(def);
      continue;
    }
    const uint16_t result_index = loom_value_def_index(value);
    if ((loom_buffer_assume_alignment_isa(def) ||
         loom_buffer_assume_noalias_isa(def) ||
         loom_buffer_duplicate_isa(def)) &&
        result_index < def->operand_count) {
      value_id = loom_op_const_operands(def)[result_index];
      continue;
    }
    if (loom_buffer_assume_same_root_isa(def)) {
      value_id = loom_buffer_assume_same_root_buffer(def);
      continue;
    }
    return LOOM_VALUE_ID_INVALID;
  }
  return LOOM_VALUE_ID_INVALID;
}

static bool loom_wls_match_loop(loom_wls_collector_t* collector,
                                loom_op_t* loop_op) {
  const loom_module_t* module = collector->module;
  const loom_region_t* body = loom_scf_for_body(loop_op);
  if (body == NULL || body->block_count != 1) {
    return false;
  }
  const loom_block_t* block = loom_region_const_entry_block(body);
  if (block == NULL || block->arg_count == 0) {
    return false;
  }
  const loom_op_t* top_op =
      loom_wls_top_level_op(loop_op, collector->function.op);
  if (top_op == NULL || top_op->parent_block != collector->entry_block ||
      top_op->parent_op != collector->function.op) {
    return false;
  }

  loom_value_id_t source_buffer = LOOM_VALUE_ID_INVALID;
  loom_value_id_t source_view = LOOM_VALUE_ID_INVALID;
  loom_value_id_t row_value = LOOM_VALUE_ID_INVALID;
  loom_value_id_t block_value = LOOM_VALUE_ID_INVALID;
  loom_value_id_t blocks_value = LOOM_VALUE_ID_INVALID;
  int64_t blocks_static = 0;
  int64_t blocks_constant = 0;
  loom_value_id_t outer_dim_value = LOOM_VALUE_ID_INVALID;
  bool outer_dim_dynamic = false;
  int64_t outer_dim_static = 0;
  loom_wls_load_t loads[16];
  uint16_t load_count = 0;
  bool has_col0 = false;
  bool has_col16 = false;

  for (const loom_op_t* op = block->first_op; op != NULL; op = op->next_op) {
    if (!loom_vector_load_isa(op) ||
        iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    const loom_value_id_t view_value = loom_vector_load_view(op);
    const loom_type_t view_type = loom_module_value_type(module, view_value);
    if (!loom_type_is_view(view_type) || loom_type_rank(view_type) != 3 ||
        loom_type_has_encoding(view_type) ||
        loom_type_has_reference_element(view_type) ||
        loom_type_element_type(view_type) != LOOM_SCALAR_TYPE_F32 ||
        loom_type_dim_is_dynamic_at(view_type, 2) ||
        loom_type_dim_static_size_at(view_type, 2) !=
            LOOM_WORKGROUP_LOAD_STAGING_BLOCK_ELEMENTS) {
      continue;
    }
    const bool candidate_blocks_dynamic =
        loom_type_dim_is_dynamic_at(view_type, 1);
    const loom_value_id_t candidate_blocks =
        candidate_blocks_dynamic ? loom_type_dim_value_id_at(view_type, 1)
                                 : LOOM_VALUE_ID_INVALID;
    const int64_t candidate_blocks_static =
        candidate_blocks_dynamic ? 0 : loom_type_dim_static_size_at(view_type, 1);
    if (!candidate_blocks_dynamic && candidate_blocks_static <= 0) {
      continue;
    }
    int64_t candidate_blocks_constant = candidate_blocks_static;
    if (candidate_blocks_dynamic &&
        (!loom_wls_eval_constant_i64(module, candidate_blocks, 0,
                                     &candidate_blocks_constant) ||
         candidate_blocks_constant <= 0)) {
      candidate_blocks_constant = 0;
    }
    // A statically wider row can never fit the staging cap; keep the original
    // global loads without reserving an unused workgroup buffer.
    if (candidate_blocks_constant >
        LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS) {
      continue;
    }
    const bool candidate_outer_dynamic =
        loom_type_dim_is_dynamic_at(view_type, 0);
    const int64_t candidate_outer_static =
        candidate_outer_dynamic ? 0 : loom_type_dim_static_size_at(view_type, 0);
    const loom_value_id_t candidate_outer_value =
        candidate_outer_dynamic ? loom_type_dim_value_id_at(view_type, 0)
                                : LOOM_VALUE_ID_INVALID;
    if (candidate_outer_static <= 0 && !candidate_outer_dynamic) {
      continue;
    }
    const loom_value_t* view = loom_module_value(module, view_value);
    if (loom_value_is_block_arg(view)) {
      continue;
    }
    const loom_op_t* view_op = loom_value_def_op(view);
    if (view_op == NULL || !loom_buffer_view_isa(view_op)) {
      continue;
    }
    const loom_value_id_t raw_source = loom_buffer_view_buffer(view_op);
    int64_t byte_offset = 0;
    if (!loom_wls_constant_i64(module, loom_buffer_view_byte_offset(view_op),
                               &byte_offset) ||
        byte_offset != 0) {
      continue;
    }
    const loom_value_id_t candidate_source =
        loom_wls_resolve_buffer_root(module, raw_source);
    if (candidate_source == LOOM_VALUE_ID_INVALID ||
        candidate_source >= module->values.count) {
      continue;
    }
    const loom_value_t* source_value =
        loom_module_value(module, candidate_source);
    if (!loom_value_is_block_arg(source_value) ||
        loom_value_def_block(source_value) != collector->entry_block ||
        !loom_type_is_buffer(loom_module_value_type(module, candidate_source))) {
      continue;
    }
    const loom_attribute_t static_attr =
        loom_vector_load_static_indices(op);
    const loom_value_slice_t dynamic = loom_vector_load_indices(op);
    if (static_attr.kind != LOOM_ATTR_I64_ARRAY || static_attr.count != 3 ||
        static_attr.i64_array == NULL || dynamic.count != 2 ||
        static_attr.i64_array[0] != INT64_MIN ||
        static_attr.i64_array[1] != INT64_MIN) {
      continue;
    }
    const int64_t column = static_attr.i64_array[2];
    if (column != 0 && column != 16) {
      continue;
    }
    if (!loom_wls_is_f32_vector16(
            loom_module_value_type(module, loom_vector_load_result(op)))) {
      continue;
    }
    if (!loom_attr_is_absent(loom_op_const_attrs(op)[0]) ||
        !loom_attr_is_absent(loom_op_const_attrs(op)[1])) {
      continue;
    }
    if (load_count == 0) {
      source_buffer = candidate_source;
      source_view = view_value;
      row_value = dynamic.values[0];
      block_value = dynamic.values[1];
      blocks_value = candidate_blocks;
      blocks_static = candidate_blocks_static;
      blocks_constant = candidate_blocks_constant;
      outer_dim_dynamic = candidate_outer_dynamic;
      outer_dim_static = candidate_outer_static;
      outer_dim_value = candidate_outer_value;
    } else if (source_buffer != candidate_source ||
               source_view != view_value || row_value != dynamic.values[0] ||
               block_value != dynamic.values[1] ||
               blocks_value != candidate_blocks ||
               blocks_static != candidate_blocks_static ||
               blocks_constant != candidate_blocks_constant ||
               outer_dim_dynamic != candidate_outer_dynamic ||
               outer_dim_static != candidate_outer_static ||
               outer_dim_value != candidate_outer_value) {
      continue;
    }
    if (load_count >= IREE_ARRAYSIZE(loads)) {
      return false;
    }
    loads[load_count++] = (loom_wls_load_t){
        .op = (loom_op_t*)op,
        .column = column,
    };
    has_col0 |= column == 0;
    has_col16 |= column == 16;
  }
  if (load_count == 0 || !has_col0 || !has_col16) {
    return false;
  }

  // The row selector must be identical for every invocation in the workgroup;
  // otherwise staging one row cannot serve the loaded lanes.
  if (collector->facts == NULL ||
      !loom_value_facts_is_workgroup_uniform(
          loom_value_fact_table_lookup(collector->facts, row_value))) {
    return false;
  }
  if ((blocks_value != LOOM_VALUE_ID_INVALID &&
       !loom_wls_value_can_materialize(module, blocks_value, top_op, 0)) ||
      !loom_wls_value_can_materialize(module, row_value, top_op, 0) ||
      (outer_dim_dynamic &&
       !loom_wls_value_can_materialize(module, outer_dim_value, top_op, 0))) {
    return false;
  }
  bool writes = false;
  iree_status_t write_status = loom_wls_function_writes_buffer(
      module, collector->function, source_buffer, &writes);
  if (!iree_status_is_ok(write_status)) {
    iree_status_ignore(write_status);
    return false;
  }
  if (writes) {
    return false;
  }

  loom_wls_load_t* load_storage = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          collector->arena, load_count, sizeof(*load_storage),
          (void**)&load_storage))) {
    return false;
  }
  memcpy(load_storage, loads, load_count * sizeof(*load_storage));
  if (collector->candidate_count == collector->candidate_capacity) {
    const iree_host_size_t new_capacity =
        collector->candidate_capacity == 0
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
      (loom_wls_candidate_t){
          .loop_op = loop_op,
          .top_op = (loom_op_t*)top_op,
          .source_buffer = source_buffer,
          .source_view = source_view,
          .row_value = row_value,
          .block_value = block_value,
          .blocks_value = blocks_value,
          .blocks_static = blocks_static,
          .blocks_constant = blocks_constant,
          .outer_dim_value = outer_dim_value,
          .outer_dim_dynamic = outer_dim_dynamic,
          .outer_dim_static = outer_dim_static,
          .workgroup_threads = collector->workgroup_threads,
          .loads = load_storage,
          .load_count = load_count,
      };
  return true;
}

static iree_status_t loom_wls_collect_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_wls_collector_t* collector = (loom_wls_collector_t*)user_data;
  if (!loom_scf_for_isa(op) || collector->workgroup_threads == 0) {
    return iree_ok_status();
  }
  loom_wls_match_loop(collector, op);
  return iree_ok_status();
}

static iree_status_t loom_wls_build_index_constant(
    loom_builder_t* builder, int64_t value, loom_scalar_type_t scalar_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(value), loom_type_scalar(scalar_type), location,
      &op));
  *out_value = loom_index_constant_result(op);
  return iree_ok_status();
}

static iree_status_t loom_wls_build_index_assume(
    loom_builder_t* builder, loom_value_id_t value,
    const loom_predicate_t* predicates, iree_host_size_t predicate_count,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_type_t value_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* assume = NULL;
  IREE_RETURN_IF_ERROR(loom_index_assume_build(
      builder, &value, 1, predicates, predicate_count, &value_type, 1,
      location, &assume));
  *out_value = loom_index_assume_results(assume).values[0];
  return iree_ok_status();
}

typedef struct loom_wls_stage_t {
  loom_value_id_t stage_view;
  loom_value_id_t use_staged;
  loom_value_id_t blocks;
  loom_value_id_t row_guard;
  uint32_t workgroup_threads;
  uint32_t stage_rows;
} loom_wls_stage_t;

static iree_status_t loom_wls_build_stage(
    loom_wls_collector_t* collector, loom_rewriter_t* rewriter,
    const loom_wls_candidate_t* candidate, loom_wls_stage_t* out_stage) {
  const loom_module_t* module = collector->module;
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = candidate->loop_op->location;
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);

  loom_builder_set_before(builder, candidate->top_op);
  loom_wls_materializer_t materializer = {
      .module = module,
      .builder = builder,
      .anchor_op = candidate->top_op,
  };
  loom_value_id_t blocks = LOOM_VALUE_ID_INVALID;
  loom_value_id_t row = LOOM_VALUE_ID_INVALID;
  loom_value_id_t outer_dim = LOOM_VALUE_ID_INVALID;
  if (candidate->blocks_value == LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
        builder, candidate->blocks_static, LOOM_SCALAR_TYPE_INDEX, location,
        &blocks));
  } else if (!loom_wls_materialize_value(&materializer,
                                         candidate->blocks_value, &blocks)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "workgroup load staging lost its block count");
  }
  if (!loom_wls_materialize_value(&materializer, candidate->row_value,
                                  &row)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "workgroup load staging lost a materializable "
                            "index expression");
  }
  if (candidate->outer_dim_dynamic &&
      !loom_wls_materialize_value(&materializer, candidate->outer_dim_value,
                                  &outer_dim)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "workgroup load staging lost its outer dimension");
  }

  loom_value_id_t c32 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
      builder, LOOM_WORKGROUP_LOAD_STAGING_BLOCK_ELEMENTS,
      LOOM_SCALAR_TYPE_INDEX, location, &c32));
  loom_value_id_t xlen = LOOM_VALUE_ID_INVALID;
  {
    loom_op_t* mul = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_mul_build(builder, blocks, c32, location, &mul));
    xlen = loom_index_mul_result(mul);
  }

  // Row byte offset into the source buffer.
  loom_value_id_t zero_offset = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
      builder, 0, LOOM_SCALAR_TYPE_OFFSET, location, &zero_offset));
  loom_value_id_t row_byte_offset = zero_offset;
  int64_t row_constant = 0;
  bool row_is_zero =
      loom_wls_constant_i64(module, candidate->row_value, &row_constant) &&
      row_constant == 0;
  if (!row_is_zero) {
    loom_value_id_t row_elements = LOOM_VALUE_ID_INVALID;
    {
      loom_op_t* mul = NULL;
      IREE_RETURN_IF_ERROR(
          loom_index_mul_build(builder, row, xlen, location, &mul));
      row_elements = loom_index_mul_result(mul);
    }
    loom_value_id_t element_bytes = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
        builder, LOOM_WORKGROUP_LOAD_STAGING_ELEMENT_BYTES,
        LOOM_SCALAR_TYPE_OFFSET, location, &element_bytes));
    loom_op_t* scale = NULL;
    IREE_RETURN_IF_ERROR(loom_index_scale_build(
        builder, row_elements, element_bytes, offset_type, location, &scale));
    row_byte_offset = loom_index_scale_result(scale);
  }

  loom_type_t flat_view_type = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32, loom_dim_pack_dynamic(xlen), 0);
  loom_op_t* flat_view_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(
      builder, candidate->source_buffer, row_byte_offset, flat_view_type,
      location, &flat_view_op));
  loom_value_id_t flat_view = loom_buffer_view_result(flat_view_op);

  // Workgroup allocation and padded rank-2 view. A compile-time block count
  // sizes the padded buffer exactly, dropping the unused slack below the
  // 16 KiB four-wave residency boundary for common 3072-wide rows.
  const bool blocks_known =
      candidate->blocks_constant > 0 &&
      candidate->blocks_constant <= LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS;
  const uint32_t stage_rows =
      blocks_known ? (uint32_t)candidate->blocks_constant
                   : LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS;
  const int64_t stage_byte_count =
      (int64_t)stage_rows * LOOM_WORKGROUP_LOAD_STAGING_STAGE_STRIDE *
      LOOM_WORKGROUP_LOAD_STAGING_ELEMENT_BYTES;
  loom_value_id_t byte_count = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
      builder, stage_byte_count, LOOM_SCALAR_TYPE_OFFSET, location,
      &byte_count));
  loom_op_t* alloca_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_alloca_build(
      builder, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, 16, byte_count, loom_type_buffer(), location,
      &alloca_op));
  loom_value_id_t stage_buffer = loom_buffer_alloca_result(alloca_op);
  loom_type_t stage_view_type = loom_type_shaped_2d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32,
      loom_dim_pack_static(stage_rows),
      loom_dim_pack_static(LOOM_WORKGROUP_LOAD_STAGING_STAGE_STRIDE), 0);
  loom_op_t* stage_view_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(
      builder, stage_buffer, zero_offset, stage_view_type, location,
      &stage_view_op));
  loom_value_id_t stage_view = loom_buffer_view_result(stage_view_op);

  loom_value_id_t row_guard = LOOM_VALUE_ID_INVALID;
  bool needs_row_guard = true;
  if (!candidate->outer_dim_dynamic) {
    int64_t row_constant_check = 0;
    if (loom_wls_constant_i64(module, candidate->row_value,
                              &row_constant_check) &&
        row_constant_check >= 0 &&
        row_constant_check < candidate->outer_dim_static) {
      needs_row_guard = false;
    }
  }
  if (needs_row_guard) {
    loom_value_id_t row_limit = outer_dim;
    if (!candidate->outer_dim_dynamic) {
      IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
          builder, candidate->outer_dim_static, LOOM_SCALAR_TYPE_INDEX,
          location, &row_limit));
    }
    loom_op_t* guard_cmp = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cmp_build(
        builder, LOOM_INDEX_CMP_PREDICATE_ULT, row, row_limit, location,
        &guard_cmp));
    row_guard = loom_index_cmp_result(guard_cmp);
  }

  loom_value_id_t fits = LOOM_VALUE_ID_INVALID;
  loom_value_id_t c128 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t copy_rows = blocks;
  loom_value_id_t use_staged = row_guard;
  if (!blocks_known) {
    IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
        builder, LOOM_WORKGROUP_LOAD_STAGING_STAGE_ROWS,
        LOOM_SCALAR_TYPE_INDEX, location, &c128));
    loom_op_t* fits_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cmp_build(
        builder, LOOM_INDEX_CMP_PREDICATE_ULE, blocks, c128, location,
        &fits_op));
    fits = loom_index_cmp_result(fits_op);
    if (row_guard != LOOM_VALUE_ID_INVALID) {
      loom_op_t* and_op = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_andi_build(
          builder, fits, row_guard, loom_type_scalar(LOOM_SCALAR_TYPE_I1),
          location, &and_op));
      use_staged = loom_scalar_andi_result(and_op);
    } else {
      use_staged = fits;
    }
    loom_op_t* select = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_select_build(
        builder, fits, blocks, c128, index_type, location, &select));
    copy_rows = loom_scf_select_result(select);
  } else if (row_guard == LOOM_VALUE_ID_INVALID) {
    loom_op_t* always_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_bool(true),
        loom_type_scalar(LOOM_SCALAR_TYPE_I1), location, &always_op));
    use_staged = loom_scalar_constant_result(always_op);
  }
  (void)fits;
  loom_value_id_t copy_limit = LOOM_VALUE_ID_INVALID;
  {
    loom_op_t* mul = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_mul_build(builder, copy_rows, c32, location, &mul));
    copy_limit = loom_index_mul_result(mul);
  }

  loom_op_t* copy_guard_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      builder, /*build_flags=*/0, use_staged, NULL, 0, NULL, 0, location,
      &copy_guard_op));
  const loom_builder_ip_t outer_ip = loom_builder_save(builder);
  loom_builder_enter_region(builder, copy_guard_op,
                            loom_scf_if_then_region(copy_guard_op));
  const loom_builder_ip_t copy_ip = loom_builder_save(builder);
  {
    loom_op_t* tid_op = NULL;
    IREE_RETURN_IF_ERROR(loom_kernel_workitem_id_build(
        builder, LOOM_KERNEL_DIMENSION_X, index_type, location, &tid_op));
    const loom_value_id_t tid = loom_kernel_workitem_id_result(tid_op);
    loom_value_id_t c4 = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
        builder, LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS,
        LOOM_SCALAR_TYPE_INDEX, location, &c4));
    loom_value_id_t tid_start = LOOM_VALUE_ID_INVALID;
    {
      loom_op_t* mul = NULL;
      IREE_RETURN_IF_ERROR(
          loom_index_mul_build(builder, tid, c4, location, &mul));
      tid_start = loom_index_mul_result(mul);
    }
    loom_value_id_t xlen_safe_origin = LOOM_VALUE_ID_INVALID;
    {
      loom_op_t* sub = NULL;
      IREE_RETURN_IF_ERROR(
          loom_index_sub_build(builder, xlen, c4, index_type, location, &sub));
      xlen_safe_origin = loom_index_sub_result(sub);
    }
    loom_value_id_t stride = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
        builder,
        (int64_t)candidate->workgroup_threads *
            LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS,
        LOOM_SCALAR_TYPE_INDEX, location, &stride));
    loom_op_t* loop = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_for_build(
        builder, /*build_flags=*/0, tid_start, copy_limit, stride, NULL, 0,
        NULL, NULL, 0, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, 0, 0,
        location, &loop));
    loom_region_t* loop_body = loom_scf_for_body(loop);
    loom_builder_enter_region(builder, loop, loop_body);
    {
      const loom_block_t* loop_block = loom_region_entry_block(loop_body);
      const loom_value_id_t iv = loom_block_arg_id(loop_block, 0);
      const loom_predicate_t iv_predicates[] = {
          {
              .kind = LOOM_PREDICATE_RANGE,
              .arg_count = 3,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                           LOOM_PRED_ARG_CONST},
              .args = {iv, 0,
                       (int64_t)stage_rows *
                               LOOM_WORKGROUP_LOAD_STAGING_BLOCK_ELEMENTS -
                           1},
          },
          {
              .kind = LOOM_PREDICATE_MULTIPLE_OF,
              .arg_count = 2,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                           LOOM_PRED_ARG_NONE},
              .args = {iv, LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS, 0},
          },
          {
              .kind = LOOM_PREDICATE_LE,
              .arg_count = 2,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE,
                           LOOM_PRED_ARG_NONE},
              .args = {iv, xlen_safe_origin, 0},
          },
      };
      loom_value_id_t off = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_wls_build_index_assume(
          builder, iv, iv_predicates, IREE_ARRAYSIZE(iv_predicates), location,
          &off));
      loom_value_id_t c5 = LOOM_VALUE_ID_INVALID;
      loom_value_id_t c31 = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
          builder, 5, LOOM_SCALAR_TYPE_INDEX, location, &c5));
      IREE_RETURN_IF_ERROR(loom_wls_build_index_constant(
          builder, 31, LOOM_SCALAR_TYPE_INDEX, location, &c31));
      loom_value_id_t block_raw = LOOM_VALUE_ID_INVALID;
      {
        loom_op_t* shift = NULL;
        IREE_RETURN_IF_ERROR(
            loom_index_shrui_build(builder, off, c5, location, &shift));
        block_raw = loom_index_shrui_result(shift);
      }
      const loom_predicate_t block_predicates[] = {
          {
              .kind = LOOM_PREDICATE_RANGE,
              .arg_count = 3,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                           LOOM_PRED_ARG_CONST},
              .args = {block_raw, 0, (int64_t)stage_rows - 1},
          },
          {
              .kind = LOOM_PREDICATE_LT,
              .arg_count = 2,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE,
                           LOOM_PRED_ARG_NONE},
              .args = {block_raw, blocks, 0},
          },
      };
      loom_value_id_t stage_block = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_wls_build_index_assume(
          builder, block_raw, block_predicates,
          IREE_ARRAYSIZE(block_predicates), location, &stage_block));
      loom_value_id_t col_raw = LOOM_VALUE_ID_INVALID;
      {
        loom_op_t* and_op = NULL;
        IREE_RETURN_IF_ERROR(
            loom_index_andi_build(builder, off, c31, location, &and_op));
        col_raw = loom_index_andi_result(and_op);
      }
      const loom_predicate_t col_predicates[] = {
          {
              .kind = LOOM_PREDICATE_RANGE,
              .arg_count = 3,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                           LOOM_PRED_ARG_CONST},
              .args = {col_raw, 0,
                       LOOM_WORKGROUP_LOAD_STAGING_BLOCK_ELEMENTS -
                           LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS},
          },
          {
              .kind = LOOM_PREDICATE_MULTIPLE_OF,
              .arg_count = 2,
              .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                           LOOM_PRED_ARG_NONE},
              .args = {col_raw, LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS, 0},
          },
      };
      loom_value_id_t col = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_wls_build_index_assume(
          builder, col_raw, col_predicates, IREE_ARRAYSIZE(col_predicates),
          location, &col));
      const loom_type_t copy_vector_type = loom_type_shaped_1d(
          LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32,
          LOOM_WORKGROUP_LOAD_STAGING_COPY_ELEMENTS, 0);
      const int64_t flat_static_index = INT64_MIN;
      loom_op_t* load_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_load_build(
          builder, /*build_flags=*/0, /*instance_flags=*/0, flat_view, &off, 1,
          &flat_static_index, 1, /*cache_scope=*/0, /*cache_temporal=*/0,
          copy_vector_type, location, &load_op));
      const int64_t stage_static_indices[2] = {INT64_MIN, INT64_MIN};
      const loom_value_id_t stage_indices[2] = {stage_block, col};
      loom_op_t* store_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_store_build(
          builder, /*build_flags=*/0, /*instance_flags=*/0,
          loom_vector_load_result(load_op), stage_view, stage_indices, 2,
          stage_static_indices, 2, /*cache_scope=*/0, /*cache_temporal=*/0,
          location, &store_op));
      loom_op_t* yield_op = NULL;
      IREE_RETURN_IF_ERROR(loom_scf_yield_build(builder, NULL, 0, location,
                                                &yield_op));
    }
    loom_builder_restore(builder, copy_ip);
  }
  loom_op_t* guard_yield = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(
      builder, NULL, 0, copy_guard_op->location, &guard_yield));
  loom_builder_restore(builder, outer_ip);

  loom_op_t* barrier = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_barrier_build(
      builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL, location,
      &barrier));

  *out_stage = (loom_wls_stage_t){
      .stage_view = stage_view,
      .use_staged = use_staged,
      .blocks = blocks,
      .row_guard = row_guard,
      .workgroup_threads = candidate->workgroup_threads,
      .stage_rows = stage_rows,
  };
  return iree_ok_status();
}

static iree_status_t loom_wls_rewrite_load(
    loom_module_t* module, loom_rewriter_t* rewriter,
    const loom_wls_stage_t* stage, loom_wls_load_t* load) {
  loom_op_t* old_load = load->op;
  if (iree_any_bit_set(old_load->flags, LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = old_load->location;
  const loom_type_t result_type = loom_module_value_type(
      module, loom_vector_load_result(old_load));
  const loom_value_id_t view = loom_vector_load_view(old_load);
  const loom_value_slice_t dynamic = loom_vector_load_indices(old_load);
  const loom_attribute_t static_attr =
      loom_vector_load_static_indices(old_load);
  const uint8_t memory_flags = loom_vector_load_memory_flags(old_load);

  loom_builder_set_before(builder, old_load);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* branch = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION, stage->use_staged,
      &result_type, 1, NULL, 0, location, &branch));
  const loom_builder_ip_t saved_ip = loom_builder_save(builder);

  // Staged path: read the padded workgroup copy.
  loom_builder_enter_region(builder, branch, loom_scf_if_then_region(branch));
  {
    const loom_value_id_t block_value = dynamic.values[1];
    const loom_predicate_t block_predicates[] = {
        {
            .kind = LOOM_PREDICATE_RANGE,
            .arg_count = 3,
            .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                         LOOM_PRED_ARG_CONST},
            .args = {block_value, 0, (int64_t)stage->stage_rows - 1},
        },
    };
    loom_value_id_t safe_block = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_wls_build_index_assume(
        builder, block_value, block_predicates,
        IREE_ARRAYSIZE(block_predicates), location, &safe_block));
    const int64_t staged_static_indices[2] = {INT64_MIN, load->column};
    loom_op_t* staged_load = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_load_build(
        builder, /*build_flags=*/0, memory_flags, stage->stage_view,
        &safe_block, 1, staged_static_indices, 2, /*cache_scope=*/0,
        /*cache_temporal=*/0, result_type, location, &staged_load));
    loom_value_id_t staged_value = loom_vector_load_result(staged_load);
    loom_op_t* yield = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_yield_build(
        builder, &staged_value, 1, location, &yield));
  }

  // Fallback path: preserve the original global load for larger rows.
  loom_builder_enter_region(builder, branch, loom_scf_if_else_region(branch));
  {
    loom_op_t* fallback_load = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_load_build(
        builder, /*build_flags=*/0, memory_flags, view, dynamic.values,
        dynamic.count, static_attr.i64_array, static_attr.count,
        /*cache_scope=*/0, /*cache_temporal=*/0, result_type, location,
        &fallback_load));
    loom_value_id_t fallback_value = loom_vector_load_result(fallback_load);
    loom_op_t* yield = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_yield_build(
        builder, &fallback_value, 1, location, &yield));
  }
  loom_builder_restore(builder, saved_ip);

  const loom_value_slice_t branch_results = loom_scf_if_results(branch);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, old_load, branch_results.values, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, old_load, branch_results.values, 1));
  return iree_ok_status();
}

iree_status_t loom_workgroup_load_staging_run(loom_pass_t* pass,
                                              loom_module_t* module,
                                              loom_func_like_t function) {
  if (!loom_kernel_def_isa(function.op) || !loom_func_like_body(function)) {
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
  const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
  const uint32_t subgroup_size =
      bundle && bundle->snapshot ? bundle->snapshot->subgroup_size : 0;
  if (subgroup_size == 0) {
    return iree_ok_status();
  }
  const loom_region_t* body = loom_func_like_body(function);
  if (body == NULL || body->block_count != 1) {
    return iree_ok_status();
  }
  const loom_block_t* entry_block = loom_region_const_entry_block(body);

  loom_pass_value_fact_scope_t fact_scope =
      loom_pass_value_fact_scope_function_for_target(function, target_facts);
  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_value_facts_acquire(pass, module, fact_scope, &facts));
  loom_target_workgroup_size_t workgroup_size = {0};
  if (!loom_kernel_def_static_workgroup_size_from_facts(
          module, function.op, facts, &workgroup_size) ||
      workgroup_size.y != 1 || workgroup_size.z != 1 ||
      workgroup_size.x <= subgroup_size) {
    return iree_ok_status();
  }

  iree_arena_allocator_t scratch_arena = {0};
  iree_arena_initialize(pass->arena->block_pool, &scratch_arena);
  loom_wls_collector_t collector = {
      .module = module,
      .function = function,
      .entry_block = entry_block,
      .facts = facts,
      .arena = &scratch_arena,
      .workgroup_threads = workgroup_size.x,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_wls_collect_callback,
          .user_data = &collector,
      },
      &walk_result);
  bool changed = false;
  if (iree_status_is_ok(status) && collector.candidate_count != 0) {
    loom_rewriter_t rewriter;
    loom_rewriter_initialize(&rewriter, module, pass->arena);
    for (iree_host_size_t i = 0; i < collector.candidate_count; ++i) {
      const loom_wls_candidate_t* candidate = &collector.candidates[i];
      if (iree_any_bit_set(candidate->loop_op->flags, LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      loom_wls_candidate_t mutable_candidate = *candidate;
      loom_wls_stage_t stage = {0};
      iree_status_t stage_status = loom_wls_build_stage(
          &collector, &rewriter, &mutable_candidate, &stage);
      if (!iree_status_is_ok(stage_status)) {
        status = stage_status;
        break;
      }
      for (uint16_t j = 0; j < mutable_candidate.load_count; ++j) {
        status = loom_wls_rewrite_load(module, &rewriter, &stage,
                                       &mutable_candidate.loads[j]);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      changed = true;
    }
    loom_rewriter_deinitialize(&rewriter);
  }
  iree_arena_deinitialize(&scratch_arena);
  if (changed) {
    if (pass->value_facts) {
      loom_pass_value_fact_owner_invalidate(pass->value_facts);
    }
    loom_pass_mark_changed(pass);
  }
  return status;
}
