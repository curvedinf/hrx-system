// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/workgroup_fragment_init.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/types.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/pass_environment.h"
#include "loom/util/walk.h"

#define LOOM_WFI_MAX_CELLS 8192u
#define LOOM_WFI_WORDS ((LOOM_WFI_MAX_CELLS + 63u) / 64u)
#define LOOM_WFI_MAX_OFFSETS 8u
#define LOOM_WFI_MAX_THREADS 1024u
#define LOOM_WFI_MAX_ENV_VARS 4u
#define LOOM_WFI_MAX_LOOP_ITERS 512u
#define LOOM_WFI_MAX_OVERWRITE_ITERS 64u
#define LOOM_WFI_MAX_CANDIDATES 64u

static const loom_pass_info_t kWorkgroupFragmentInitPassInfo = {
    .name = IREE_SVL("workgroup-fragment-init"),
    .description = IREE_SVL(
        "Fold fragment accumulator loads from zero-initialized workgroup "
        "tiles."),
    .kind = LOOM_PASS_FUNCTION,
};

const loom_pass_info_t* loom_workgroup_fragment_init_pass_info(void) {
  return &kWorkgroupFragmentInitPassInfo;
}

typedef struct loom_wfi_env_t {
  int64_t tid;
  int64_t subgroup_size;
  int64_t threads;
  uint32_t var_count;
  loom_value_id_t var_ids[LOOM_WFI_MAX_ENV_VARS];
  int64_t var_values[LOOM_WFI_MAX_ENV_VARS];
} loom_wfi_env_t;

typedef struct loom_wfi_bits_t {
  uint64_t words[LOOM_WFI_WORDS];
} loom_wfi_bits_t;

typedef struct loom_wfi_coverage_t {
  uint32_t group_count;
  int64_t offsets[LOOM_WFI_MAX_OFFSETS];
  loom_wfi_bits_t bits[LOOM_WFI_MAX_OFFSETS];
} loom_wfi_coverage_t;

typedef struct loom_wfi_view_t {
  loom_value_id_t view_value;
  loom_op_t* view_op;
  loom_value_id_t alloca_value;
  loom_op_t* alloca_op;
  loom_value_id_t byte_offset;
  int64_t rows;
  int64_t cols;
  uint64_t cells;
} loom_wfi_view_t;

typedef struct loom_wfi_fill_t {
  loom_op_t* fill_op;
  loom_op_t* zero_store;
  loom_op_t* fill_view_op;
  bool is_loop;
} loom_wfi_fill_t;

typedef struct loom_wfi_candidate_t {
  loom_op_t* load_op;
  loom_op_t* fill_op;
  loom_op_t* zero_store;
  loom_op_t* fill_view_op;
  bool fill_is_loop;
  bool erase_fill;
  loom_op_t* erase_barrier;
  loom_op_t* insert_barrier_before;
} loom_wfi_candidate_t;

typedef struct loom_wfi_context_t {
  loom_module_t* module;
  loom_func_like_t function;
  int64_t subgroup_size;
  int64_t threads;
  iree_arena_allocator_t* arena;
  loom_wfi_candidate_t* candidates;
  iree_host_size_t candidate_count;
} loom_wfi_context_t;

static bool loom_wfi_env_bind(loom_wfi_env_t* env, loom_value_id_t variable,
                              int64_t value) {
  for (uint32_t i = 0; i < env->var_count; ++i) {
    if (env->var_ids[i] == variable) {
      env->var_values[i] = value;
      return true;
    }
  }
  if (env->var_count == LOOM_WFI_MAX_ENV_VARS) {
    return false;
  }
  env->var_ids[env->var_count] = variable;
  env->var_values[env->var_count] = value;
  ++env->var_count;
  return true;
}

static bool loom_wfi_env_lookup(const loom_wfi_env_t* env,
                                loom_value_id_t variable, int64_t* out_value) {
  for (uint32_t i = 0; i < env->var_count; ++i) {
    if (env->var_ids[i] == variable) {
      *out_value = env->var_values[i];
      return true;
    }
  }
  return false;
}

static bool loom_wfi_eval(loom_module_t* module, loom_value_id_t value_id,
                          const loom_wfi_env_t* env, int64_t* out_value,
                          uint32_t depth) {
  if (depth > 48 || value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return loom_wfi_env_lookup(env, value_id, out_value);
  }
  const loom_op_t* op = loom_value_def_op(value);
  if (op == NULL) {
    return false;
  }
  const uint16_t result_index = loom_value_def_index(value);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  switch (op->kind) {
    case LOOM_OP_INDEX_CONSTANT: {
      const loom_attribute_t attr = loom_index_constant_value(op);
      if (attr.kind != LOOM_ATTR_I64) {
        return false;
      }
      *out_value = loom_attr_as_i64(attr);
      return true;
    }
    case LOOM_OP_INDEX_CAST:
    case LOOM_OP_INDEX_ASSUME:
    case LOOM_OP_INDEX_DUPLICATE:
    case LOOM_OP_INDEX_CONSTEXPR: {
      if (op->kind == LOOM_OP_INDEX_ASSUME) {
        const loom_value_slice_t values = loom_index_assume_values(op);
        if (result_index >= values.count) {
          return false;
        }
        return loom_wfi_eval(module, values.values[result_index], env,
                             out_value, depth + 1);
      }
      if (op->operand_count == 0) {
        return false;
      }
      return loom_wfi_eval(module, operands[0], env, out_value, depth + 1);
    }
    case LOOM_OP_INDEX_ADD:
    case LOOM_OP_INDEX_SUB:
    case LOOM_OP_INDEX_MUL:
    case LOOM_OP_INDEX_SCALE:
    case LOOM_OP_INDEX_DIV:
    case LOOM_OP_INDEX_REM:
    case LOOM_OP_INDEX_DIVREM:
    case LOOM_OP_INDEX_MIN:
    case LOOM_OP_INDEX_MAX:
    case LOOM_OP_INDEX_ANDI:
    case LOOM_OP_INDEX_ORI:
    case LOOM_OP_INDEX_XORI:
    case LOOM_OP_INDEX_SHLI:
    case LOOM_OP_INDEX_SHRSI:
    case LOOM_OP_INDEX_SHRUI:
    case LOOM_OP_INDEX_ROTLI:
    case LOOM_OP_INDEX_ROTRI: {
      if (op->operand_count < 2) {
        return false;
      }
      int64_t lhs = 0;
      int64_t rhs = 0;
      if (!loom_wfi_eval(module, operands[0], env, &lhs, depth + 1) ||
          !loom_wfi_eval(module, operands[1], env, &rhs, depth + 1)) {
        return false;
      }
      switch (op->kind) {
        case LOOM_OP_INDEX_ADD:
          *out_value = lhs + rhs;
          return true;
        case LOOM_OP_INDEX_SUB:
          *out_value = lhs - rhs;
          return true;
        case LOOM_OP_INDEX_MUL:
        case LOOM_OP_INDEX_SCALE:
          *out_value = lhs * rhs;
          return true;
        case LOOM_OP_INDEX_DIV:
        case LOOM_OP_INDEX_DIVREM:
          if (rhs <= 0) return false;
          *out_value = result_index == 0 ? lhs / rhs : lhs % rhs;
          return true;
        case LOOM_OP_INDEX_REM:
          if (rhs <= 0) return false;
          *out_value = lhs % rhs;
          return true;
        case LOOM_OP_INDEX_MIN:
          *out_value = lhs < rhs ? lhs : rhs;
          return true;
        case LOOM_OP_INDEX_MAX:
          *out_value = lhs > rhs ? lhs : rhs;
          return true;
        case LOOM_OP_INDEX_ANDI:
          *out_value = lhs & rhs;
          return true;
        case LOOM_OP_INDEX_ORI:
          *out_value = lhs | rhs;
          return true;
        case LOOM_OP_INDEX_XORI:
          *out_value = lhs ^ rhs;
          return true;
        case LOOM_OP_INDEX_SHLI:
          if (rhs < 0 || rhs > 63) return false;
          *out_value = (int64_t)((uint64_t)lhs << rhs);
          return true;
        case LOOM_OP_INDEX_SHRSI:
          if (rhs < 0 || rhs > 63) return false;
          *out_value = lhs >> rhs;
          return true;
        case LOOM_OP_INDEX_SHRUI:
          if (rhs < 0 || rhs > 63) return false;
          *out_value = (int64_t)((uint64_t)lhs >> rhs);
          return true;
        case LOOM_OP_INDEX_ROTLI:
        case LOOM_OP_INDEX_ROTRI:
          if (rhs < 0 || rhs > 63) return false;
          if (op->kind == LOOM_OP_INDEX_ROTLI) {
            uint64_t bits = (uint64_t)lhs;
            *out_value = (int64_t)((bits << rhs) | (bits >> (64 - rhs)));
          } else {
            uint64_t bits = (uint64_t)lhs;
            *out_value = (int64_t)((bits >> rhs) | (bits << (64 - rhs)));
          }
          return true;
        default:
          return false;
      }
    }
    case LOOM_OP_INDEX_MADD: {
      if (op->operand_count != 3) return false;
      int64_t a = 0, b = 0, c = 0;
      if (!loom_wfi_eval(module, operands[0], env, &a, depth + 1) ||
          !loom_wfi_eval(module, operands[1], env, &b, depth + 1) ||
          !loom_wfi_eval(module, operands[2], env, &c, depth + 1)) {
        return false;
      }
      *out_value = a * b + c;
      return true;
    }
    case LOOM_OP_INDEX_CMP: {
      if (op->operand_count != 2) return false;
      int64_t lhs = 0, rhs = 0;
      if (!loom_wfi_eval(module, operands[0], env, &lhs, depth + 1) ||
          !loom_wfi_eval(module, operands[1], env, &rhs, depth + 1)) {
        return false;
      }
      bool result = false;
      switch (loom_index_cmp_predicate(op)) {
        case LOOM_INDEX_CMP_PREDICATE_EQ: result = lhs == rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_NE: result = lhs != rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_SLT: result = lhs < rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_SLE: result = lhs <= rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_SGT: result = lhs > rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_SGE: result = lhs >= rhs; break;
        case LOOM_INDEX_CMP_PREDICATE_ULT:
          result = (uint64_t)lhs < (uint64_t)rhs;
          break;
        case LOOM_INDEX_CMP_PREDICATE_ULE:
          result = (uint64_t)lhs <= (uint64_t)rhs;
          break;
        case LOOM_INDEX_CMP_PREDICATE_UGT:
          result = (uint64_t)lhs > (uint64_t)rhs;
          break;
        case LOOM_INDEX_CMP_PREDICATE_UGE:
          result = (uint64_t)lhs >= (uint64_t)rhs;
          break;
        default:
          return false;
      }
      *out_value = result ? 1 : 0;
      return true;
    }
    case LOOM_OP_KERNEL_WORKITEM_ID: {
      switch (loom_kernel_workitem_id_dimension(op)) {
        case LOOM_KERNEL_DIMENSION_X: *out_value = env->tid; return true;
        case LOOM_KERNEL_DIMENSION_Y:
        case LOOM_KERNEL_DIMENSION_Z: *out_value = 0; return true;
        default: return false;
      }
    }
    case LOOM_OP_KERNEL_WORKGROUP_ID: {
      *out_value = 0;
      return true;
    }
    case LOOM_OP_KERNEL_SUBGROUP_ID: {
      if (env->subgroup_size <= 0) return false;
      *out_value = env->tid / env->subgroup_size;
      return true;
    }
    case LOOM_OP_KERNEL_SUBGROUP_LANE_ID: {
      if (env->subgroup_size <= 0) return false;
      *out_value = env->tid % env->subgroup_size;
      return true;
    }
    case LOOM_OP_KERNEL_SUBGROUP_SIZE:
    case LOOM_OP_TARGET_SUBGROUP_SIZE: {
      *out_value = env->subgroup_size;
      return true;
    }
    case LOOM_OP_SCALAR_CONSTANT: {
      const loom_attribute_t attr = loom_scalar_constant_value(op);
      switch (attr.kind) {
        case LOOM_ATTR_I64: *out_value = loom_attr_as_i64(attr); return true;
        case LOOM_ATTR_F64:
          *out_value = (int64_t)loom_attr_as_f64(attr);
          return true;
        case LOOM_ATTR_BOOL:
          *out_value = loom_attr_as_bool(attr) ? 1 : 0;
          return true;
        default:
          return false;
      }
    }
    case LOOM_OP_SCALAR_CMPI: {
      if (op->operand_count != 2) return false;
      int64_t lhs = 0, rhs = 0;
      if (!loom_wfi_eval(module, operands[0], env, &lhs, depth + 1) ||
          !loom_wfi_eval(module, operands[1], env, &rhs, depth + 1)) {
        return false;
      }
      bool result = false;
      switch (loom_scalar_cmpi_predicate(op)) {
        case LOOM_SCALAR_CMPI_PREDICATE_EQ: result = lhs == rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_NE: result = lhs != rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_SLT: result = lhs < rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_SLE: result = lhs <= rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_SGT: result = lhs > rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_SGE: result = lhs >= rhs; break;
        case LOOM_SCALAR_CMPI_PREDICATE_ULT:
          result = (uint64_t)lhs < (uint64_t)rhs;
          break;
        case LOOM_SCALAR_CMPI_PREDICATE_ULE:
          result = (uint64_t)lhs <= (uint64_t)rhs;
          break;
        case LOOM_SCALAR_CMPI_PREDICATE_UGT:
          result = (uint64_t)lhs > (uint64_t)rhs;
          break;
        case LOOM_SCALAR_CMPI_PREDICATE_UGE:
          result = (uint64_t)lhs >= (uint64_t)rhs;
          break;
        default:
          return false;
      }
      *out_value = result ? 1 : 0;
      return true;
    }
    case LOOM_OP_SCALAR_ANDI:
    case LOOM_OP_SCALAR_ORI:
    case LOOM_OP_SCALAR_XORI: {
      if (op->operand_count != 2) return false;
      int64_t lhs = 0, rhs = 0;
      if (!loom_wfi_eval(module, operands[0], env, &lhs, depth + 1) ||
          !loom_wfi_eval(module, operands[1], env, &rhs, depth + 1)) {
        return false;
      }
      if (op->kind == LOOM_OP_SCALAR_ANDI) {
        *out_value = (lhs != 0) && (rhs != 0);
      } else if (op->kind == LOOM_OP_SCALAR_ORI) {
        *out_value = (lhs != 0) || (rhs != 0);
      } else {
        *out_value = (lhs != 0) != (rhs != 0);
      }
      return true;
    }
    default:
      break;
  }
  if (loom_type_is_vector(loom_module_value_type(module, value_id))) {
    return false;
  }
  return false;
}

static bool loom_wfi_eval_i64(loom_module_t* module, loom_value_id_t value_id,
                              const loom_wfi_env_t* env, int64_t* out_value) {
  return loom_wfi_eval(module, value_id, env, out_value, 0);
}

static bool loom_wfi_value_is_zero(loom_module_t* module,
                                   loom_value_id_t value_id, uint32_t depth) {
  if (depth > 16 || value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* op = loom_value_def_op(value);
  if (op == NULL) {
    return false;
  }
  switch (op->kind) {
    case LOOM_OP_SCALAR_CONSTANT: {
      const loom_attribute_t attr = loom_scalar_constant_value(op);
      if (attr.kind == LOOM_ATTR_F64) {
        return loom_attr_as_f64(attr) == 0.0;
      }
      if (attr.kind == LOOM_ATTR_I64) {
        return loom_attr_as_i64(attr) == 0;
      }
      return false;
    }
    case LOOM_OP_VECTOR_SPLATF:
      return loom_vector_splatf_value(op) == 0.0;
    case LOOM_OP_VECTOR_SPLATI:
      return loom_vector_splati_value(op) == 0;
    case LOOM_OP_VECTOR_SPLAT: {
      const loom_value_id_t* operands = loom_op_const_operands(op);
      return op->operand_count == 1 &&
             loom_wfi_value_is_zero(module, operands[0], depth + 1);
    }
    default:
      return false;
  }
}

static bool loom_wfi_resolve_alloca(const loom_module_t* module,
                                    loom_value_id_t value_id,
                                    loom_op_t** out_alloca_op,
                                    loom_value_id_t* out_alloca_value) {
  for (uint32_t depth = 0; depth < 24; ++depth) {
    if (value_id == LOOM_VALUE_ID_INVALID ||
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
    if (loom_buffer_alloca_isa(def)) {
      *out_alloca_op = (loom_op_t*)def;
      *out_alloca_value = loom_buffer_alloca_result(def);
      return true;
    }
    const uint16_t result_index = loom_value_def_index(value);
    const loom_value_id_t* operands = loom_op_const_operands(def);
    if (loom_buffer_assume_memory_space_isa(def)) {
      value_id = loom_buffer_assume_memory_space_buffer(def);
      continue;
    }
    if ((loom_buffer_assume_alignment_isa(def) ||
         loom_buffer_assume_noalias_isa(def) ||
         loom_buffer_duplicate_isa(def)) &&
        result_index < def->operand_count) {
      value_id = operands[result_index];
      continue;
    }
    if (loom_buffer_assume_same_root_isa(def)) {
      value_id = loom_buffer_assume_same_root_buffer(def);
      continue;
    }
    return false;
  }
  return false;
}

static bool loom_wfi_value_derives_from_alloca(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_value_id_t alloca_value, uint32_t depth) {
  if (value_id == alloca_value) {
    return true;
  }
  if (depth > 32 || value_id == LOOM_VALUE_ID_INVALID ||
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
  if (loom_buffer_alloca_isa(def)) {
    return false;
  }
  if (loom_buffer_view_isa(def)) {
    return loom_wfi_value_derives_from_alloca(
        module, loom_buffer_view_buffer(def), alloca_value, depth + 1);
  }
  if (loom_view_subview_isa(def)) {
    return loom_wfi_value_derives_from_alloca(
        module, loom_view_subview_source(def), alloca_value, depth + 1);
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    const loom_type_t type = loom_module_value_type(module, operands[i]);
    if (!loom_type_is_buffer(type) && !loom_type_is_view(type)) {
      continue;
    }
    if (loom_wfi_value_derives_from_alloca(module, operands[i], alloca_value,
                                           depth + 1)) {
      return true;
    }
  }
  return false;
}

static bool loom_wfi_op_touches_alloca_depth(const loom_module_t* module,
                                             const loom_op_t* op,
                                             loom_value_id_t alloca_value,
                                             uint32_t depth) {
  if (op == NULL || depth > 16) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (loom_traits_may_read(traits) || loom_traits_may_write(traits)) {
    const loom_value_id_t* operands = loom_op_const_operands(op);
    for (uint16_t i = 0; i < op->operand_count; ++i) {
      const loom_type_t type = loom_module_value_type(module, operands[i]);
      if (!loom_type_is_buffer(type) && !loom_type_is_view(type)) {
        continue;
      }
      if (loom_wfi_value_derives_from_alloca(module, operands[i], alloca_value,
                                             0)) {
        return true;
      }
    }
  }
  for (uint8_t r = 0; r < op->region_count; ++r) {
    const loom_region_t* region = loom_op_regions(op)[r];
    if (region == NULL) continue;
    for (uint16_t b = 0; b < region->block_count; ++b) {
      const loom_block_t* block = loom_region_const_block(region, b);
      for (const loom_op_t* child = block->first_op; child != NULL;
           child = child->next_op) {
        if (loom_wfi_op_touches_alloca_depth(module, child, alloca_value,
                                             depth + 1)) {
          return true;
        }
      }
    }
  }
  return false;
}

static bool loom_wfi_op_touches_alloca(const loom_module_t* module,
                                       const loom_op_t* op,
                                       loom_value_id_t alloca_value) {
  return loom_wfi_op_touches_alloca_depth(module, op, alloca_value, 0);
}

static void loom_wfi_coverage_reset(loom_wfi_coverage_t* coverage) {
  coverage->group_count = 0;
  memset(coverage->offsets, 0, sizeof(coverage->offsets));
  memset(coverage->bits, 0, sizeof(coverage->bits));
}

static loom_wfi_bits_t* loom_wfi_coverage_group(
    loom_wfi_coverage_t* coverage, int64_t offset) {
  for (uint32_t i = 0; i < coverage->group_count; ++i) {
    if (coverage->offsets[i] == offset) {
      return &coverage->bits[i];
    }
  }
  if (coverage->group_count == LOOM_WFI_MAX_OFFSETS) {
    return NULL;
  }
  const uint32_t index = coverage->group_count++;
  coverage->offsets[index] = offset;
  memset(&coverage->bits[index], 0, sizeof(coverage->bits[index]));
  return &coverage->bits[index];
}

static void loom_wfi_bits_set(loom_wfi_bits_t* bits, uint32_t cell) {
  bits->words[cell >> 6] |= (uint64_t)1u << (cell & 63u);
}

static bool loom_wfi_bits_full(const loom_wfi_bits_t* bits,
                               uint64_t cell_count) {
  const uint64_t full_words = cell_count >> 6;
  for (uint64_t i = 0; i < full_words; ++i) {
    if (bits->words[i] != ~(uint64_t)0) {
      return false;
    }
  }
  const uint32_t remaining = (uint32_t)(cell_count & 63u);
  if (remaining != 0) {
    const uint64_t mask = ((uint64_t)1u << remaining) - 1u;
    if ((bits->words[full_words] & mask) != mask) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_coverage_full(const loom_wfi_coverage_t* coverage,
                                   uint64_t cell_count) {
  if (coverage->group_count == 0) {
    return false;
  }
  for (uint32_t i = 0; i < coverage->group_count; ++i) {
    if (!loom_wfi_bits_full(&coverage->bits[i], cell_count)) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_get_view(loom_module_t* module, loom_value_id_t view_id,
                              loom_wfi_view_t* out_view) {
  if (view_id == LOOM_VALUE_ID_INVALID || view_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, view_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  loom_op_t* view_op = (loom_op_t*)loom_value_def_op(value);
  if (view_op == NULL || !loom_buffer_view_isa(view_op)) {
    return false;
  }
  const loom_type_t view_type = loom_module_value_type(module, view_id);
  if (!loom_type_is_view(view_type) || loom_type_rank(view_type) != 2 ||
      loom_type_has_encoding(view_type) ||
      loom_type_element_type(view_type) != LOOM_SCALAR_TYPE_F32 ||
      loom_type_dim_is_dynamic_at(view_type, 0) ||
      loom_type_dim_is_dynamic_at(view_type, 1)) {
    return false;
  }
  const int64_t rows = loom_type_dim_static_size_at(view_type, 0);
  const int64_t cols = loom_type_dim_static_size_at(view_type, 1);
  if (rows <= 0 || cols <= 0 ||
      (uint64_t)rows * (uint64_t)cols > LOOM_WFI_MAX_CELLS) {
    return false;
  }
  loom_op_t* alloca_op = NULL;
  loom_value_id_t alloca_value = LOOM_VALUE_ID_INVALID;
  if (!loom_wfi_resolve_alloca(module, loom_buffer_view_buffer(view_op),
                               &alloca_op, &alloca_value)) {
    return false;
  }
  if (loom_buffer_alloca_memory_space(alloca_op) !=
      LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    return false;
  }
  *out_view = (loom_wfi_view_t){
      .view_value = view_id,
      .view_op = view_op,
      .alloca_value = alloca_value,
      .alloca_op = alloca_op,
      .byte_offset = loom_buffer_view_byte_offset(view_op),
      .rows = rows,
      .cols = cols,
      .cells = (uint64_t)rows * (uint64_t)cols,
  };
  return true;
}

static bool loom_wfi_view_offset(loom_module_t* module,
                                 const loom_wfi_view_t* view,
                                 const loom_wfi_env_t* env,
                                 int64_t* out_offset) {
  return loom_wfi_eval_i64(module, view->byte_offset, env, out_offset);
}

static bool loom_wfi_eval_indices(loom_module_t* module, const loom_op_t* op,
                                  bool fragment_store, const loom_wfi_env_t* env,
                                  int64_t* out_indices,
                                  uint16_t expected_count) {
  loom_attribute_t static_attr;
  loom_value_slice_t dynamic;
  if (fragment_store) {
    static_attr = loom_vector_fragment_store_static_indices(op);
    dynamic = loom_vector_fragment_store_indices(op);
  } else if (loom_vector_store_isa(op)) {
    static_attr = loom_vector_store_static_indices(op);
    dynamic = loom_vector_store_indices(op);
  } else {
    static_attr = loom_view_store_static_indices(op);
    dynamic = loom_view_store_indices(op);
  }
  uint16_t dynamic_index = 0;
  const int64_t* static_values = NULL;
  iree_host_size_t static_count = 0;
  if (static_attr.kind == LOOM_ATTR_I64_ARRAY &&
      static_attr.i64_array != NULL) {
    static_values = static_attr.i64_array;
    static_count = static_attr.count;
  }
  for (uint16_t i = 0; i < expected_count; ++i) {
    if (static_values != NULL && i < static_count &&
        static_values[i] != INT64_MIN) {
      out_indices[i] = static_values[i];
      continue;
    }
    if (dynamic_index >= dynamic.count) {
      return false;
    }
    int64_t evaluated = 0;
    if (!loom_wfi_eval_i64(module, dynamic.values[dynamic_index], env,
                           &evaluated)) {
      return false;
    }
    ++dynamic_index;
    out_indices[i] = evaluated;
  }
  return true;
}

static bool loom_wfi_mark_store_cells(loom_module_t* module,
                                      const loom_wfi_view_t* view,
                                      const loom_wfi_env_t* env, int64_t row,
                                      int64_t col, int64_t vector_elements,
                                      loom_wfi_coverage_t* coverage) {
  if (vector_elements <= 0 || row < 0 || row >= view->rows || col < 0 ||
      col + vector_elements > view->cols) {
    return false;
  }
  int64_t offset = 0;
  if (!loom_wfi_view_offset(module, view, env, &offset)) {
    return false;
  }
  loom_wfi_bits_t* bits = loom_wfi_coverage_group(coverage, offset);
  if (bits == NULL) {
    return false;
  }
  for (int64_t i = 0; i < vector_elements; ++i) {
    const uint32_t cell =
        (uint32_t)(row * view->cols + col + i);
    loom_wfi_bits_set(bits, cell);
  }
  return true;
}

static bool loom_wfi_store_is_simple(const loom_op_t* op,
                                     loom_value_id_t view_value,
                                     loom_module_t* module) {
  if (loom_vector_store_isa(op)) {
    if (loom_vector_store_view(op) != view_value) {
      return false;
    }
    if (!loom_wfi_value_is_zero(module, loom_vector_store_value(op), 0)) {
      return false;
    }
    return true;
  }
  if (loom_view_store_isa(op)) {
    if (loom_view_store_view(op) != view_value) {
      return false;
    }
    if (!loom_wfi_value_is_zero(module, loom_view_store_value(op), 0)) {
      return false;
    }
    return true;
  }
  return false;
}

static bool loom_wfi_simulate_zero_store(loom_module_t* module,
                                         const loom_op_t* store_op,
                                         const loom_wfi_view_t* view,
                                         const loom_wfi_env_t* env,
                                         loom_wfi_coverage_t* coverage) {
  int64_t indices[2] = {0, 0};
  if (!loom_wfi_eval_indices(module, store_op, false, env, indices, 2)) {
    return false;
  }
  int64_t elements = 1;
  if (loom_vector_store_isa(store_op)) {
    const loom_type_t value_type =
        loom_module_value_type(module, loom_vector_store_value(store_op));
    if (!loom_type_is_vector(value_type) || loom_type_rank(value_type) != 1 ||
        loom_type_dim_is_dynamic_at(value_type, 0)) {
      return false;
    }
    elements = loom_type_dim_static_size_at(value_type, 0);
  }
  return loom_wfi_mark_store_cells(module, view, env, indices[0], indices[1],
                                   elements, coverage);
}

static bool loom_wfi_fill_loop(loom_module_t* module,
                               const loom_op_t* loop_op,
                               const loom_wfi_view_t* view,
                               const loom_wfi_env_t* base_env,
                               loom_wfi_fill_t* out_fill,
                               loom_wfi_coverage_t* coverage) {
  if (!loom_scf_for_isa(loop_op) || loop_op->result_count != 0) {
    return false;
  }
  const loom_region_t* body = loom_scf_for_body(loop_op);
  if (body == NULL || body->block_count != 1) {
    return false;
  }
  const loom_block_t* block = loom_region_const_entry_block(body);
  if (block == NULL || block->arg_count == 0) {
    return false;
  }
  const loom_value_id_t induction = loom_block_arg_id(block, 0);
  const loom_op_t* zero_store = NULL;
  for (const loom_op_t* op = block->first_op; op != NULL; op = op->next_op) {
    if (loom_scf_yield_isa(op)) {
      if (op->operand_count != 0) {
        return false;
      }
      continue;
    }
    if (loom_wfi_store_is_simple(op, view->view_value, module)) {
      if (zero_store != NULL) {
        return false;
      }
      zero_store = op;
      continue;
    }
    const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
    if (loom_traits_may_read(traits) || loom_traits_may_write(traits) ||
        loom_scf_for_isa(op) || loom_scf_if_isa(op) ||
        loom_kernel_barrier_isa(op)) {
      return false;
    }
  }
  if (zero_store == NULL) {
    return false;
  }
  const loom_value_id_t lower_value = loom_scf_for_lower_bound(loop_op);
  const loom_value_id_t upper_value = loom_scf_for_upper_bound(loop_op);
  const loom_value_id_t step_value = loom_scf_for_step(loop_op);
  for (int64_t tid = 0; tid < base_env->threads; ++tid) {
    loom_wfi_env_t env = *base_env;
    env.tid = tid;
    env.var_count = 0;
    int64_t lower = 0, upper = 0, step = 0;
    if (!loom_wfi_eval_i64(module, lower_value, &env, &lower) ||
        !loom_wfi_eval_i64(module, upper_value, &env, &upper) ||
        !loom_wfi_eval_i64(module, step_value, &env, &step) ||
        step <= 0) {
      return false;
    }
    uint32_t iterations = 0;
    for (int64_t i = lower; i < upper; i += step) {
      if (++iterations > LOOM_WFI_MAX_LOOP_ITERS) {
        return false;
      }
      env.var_count = 0;
      if (!loom_wfi_env_bind(&env, induction, i)) {
        return false;
      }
      if (!loom_wfi_simulate_zero_store(module, zero_store, view, &env,
                                        coverage)) {
        return false;
      }
    }
  }
  *out_fill = (loom_wfi_fill_t){
      .fill_op = (loom_op_t*)loop_op,
      .zero_store = (loom_op_t*)zero_store,
      .fill_view_op = view->view_op,
      .is_loop = true,
  };
  return true;
}

static bool loom_wfi_simulate_fill_region(
    loom_module_t* module, const loom_block_t* block,
    const loom_wfi_view_t* view, const loom_wfi_env_t* env,
    loom_wfi_coverage_t* coverage, bool* out_saw_store) {
  *out_saw_store = false;
  for (const loom_op_t* op = block->first_op; op != NULL; op = op->next_op) {
    if (loom_scf_yield_isa(op)) {
      continue;
    }
    if (loom_wfi_store_is_simple(op, view->view_value, module)) {
      if (*out_saw_store) {
        return false;
      }
      if (!loom_wfi_simulate_zero_store(module, op, view, env, coverage)) {
        return false;
      }
      *out_saw_store = true;
      continue;
    }
    const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
    if (loom_traits_may_read(traits) || loom_traits_may_write(traits) ||
        loom_scf_for_isa(op) || loom_scf_if_isa(op) ||
        loom_kernel_barrier_isa(op)) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_fill_if(loom_module_t* module,
                             const loom_op_t* if_op,
                             const loom_wfi_view_t* view,
                             const loom_wfi_env_t* base_env,
                             loom_wfi_fill_t* out_fill,
                             loom_wfi_coverage_t* coverage) {
  if (!loom_scf_if_isa(if_op) || if_op->result_count != 0) {
    return false;
  }
  const loom_region_t* then_region = loom_scf_if_then_region(if_op);
  if (then_region == NULL || then_region->block_count != 1) {
    return false;
  }
  const loom_block_t* then_block =
      loom_region_const_entry_block(then_region);
  const loom_region_t* else_region = loom_scf_if_else_region(if_op);
  const loom_block_t* else_block = NULL;
  if (else_region != NULL) {
    if (else_region->block_count != 1) {
      return false;
    }
    else_block = loom_region_const_entry_block(else_region);
  }
  bool any_store = false;
  for (int64_t tid = 0; tid < base_env->threads; ++tid) {
    loom_wfi_env_t env = *base_env;
    env.tid = tid;
    env.var_count = 0;
    int64_t condition = 0;
    if (!loom_wfi_eval_i64(module, loom_scf_if_condition(if_op), &env,
                           &condition)) {
      return false;
    }
    const loom_block_t* chosen = condition != 0 ? then_block : else_block;
    if (chosen == NULL) {
      continue;
    }
    bool saw_store = false;
    if (!loom_wfi_simulate_fill_region(module, chosen, view, &env, coverage,
                                       &saw_store)) {
      return false;
    }
    any_store |= saw_store;
  }
  if (!any_store) {
    return false;
  }
  *out_fill = (loom_wfi_fill_t){
      .fill_op = (loom_op_t*)if_op,
      .zero_store = NULL,
      .fill_view_op = view->view_op,
      .is_loop = false,
  };
  return true;
}

static bool loom_wfi_recognize_fill(loom_module_t* module,
                                    loom_op_t* candidate_op,
                                    const loom_wfi_view_t* view,
                                    const loom_wfi_env_t* base_env,
                                    loom_wfi_fill_t* out_fill,
                                    loom_wfi_coverage_t* coverage) {
  loom_wfi_coverage_reset(coverage);
  if (loom_scf_for_isa(candidate_op)) {
    return loom_wfi_fill_loop(module, candidate_op, view, base_env, out_fill,
                              coverage);
  }
  if (loom_scf_if_isa(candidate_op)) {
    return loom_wfi_fill_if(module, candidate_op, view, base_env, out_fill,
                            coverage);
  }
  if (!loom_wfi_store_is_simple(candidate_op, view->view_value, module)) {
    return false;
  }
  for (int64_t tid = 0; tid < base_env->threads; ++tid) {
    loom_wfi_env_t env = *base_env;
    env.tid = tid;
    env.var_count = 0;
    if (!loom_wfi_simulate_zero_store(module, candidate_op, view, &env,
                                      coverage)) {
      return false;
    }
  }
  *out_fill = (loom_wfi_fill_t){
      .fill_op = candidate_op,
      .zero_store = candidate_op,
      .fill_view_op = view->view_op,
      .is_loop = false,
  };
  return true;
}

static bool loom_wfi_is_folded_load(const loom_wfi_context_t* context,
                                    const loom_op_t* op,
                                    const loom_wfi_view_t* view) {
  if (!loom_vector_fragment_load_isa(op) ||
      loom_vector_fragment_load_role(op) != LOOM_VECTOR_ROLE_INIT ||
      loom_vector_fragment_load_view(op) != view->view_value) {
    return false;
  }
  for (iree_host_size_t i = 0; i < context->candidate_count; ++i) {
    if (context->candidates[i].load_op == op) {
      return true;
    }
  }
  return false;
}

static bool loom_wfi_eval_fragment_origin(
    loom_module_t* module, const loom_op_t* store_op,
    const loom_wfi_env_t* env, int64_t* out_row, int64_t* out_col,
    int64_t* out_rows, int64_t* out_cols) {
  int64_t indices[2] = {0, 0};
  if (!loom_wfi_eval_indices(module, store_op, true, env, indices, 2)) {
    return false;
  }
  if (loom_vector_fragment_store_blocks_is_present(store_op)) {
    return false;
  }
  int64_t rows = 0, cols = 0;
  if (!loom_wfi_eval_i64(module, loom_vector_fragment_store_rows(store_op),
                         env, &rows) ||
      !loom_wfi_eval_i64(module, loom_vector_fragment_store_columns(store_op),
                         env, &cols) ||
      rows <= 0 || cols <= 0) {
    return false;
  }
  *out_row = indices[0];
  *out_col = indices[1];
  *out_rows = rows;
  *out_cols = cols;
  return true;
}

static bool loom_wfi_fragment_store_covers_full_view(
    loom_module_t* module, const loom_op_t* op, const loom_wfi_view_t* view,
    const loom_wfi_env_t* base_env) {
  if (!loom_vector_fragment_store_isa(op) ||
      loom_vector_fragment_store_role(op) != LOOM_VECTOR_ROLE_RESULT ||
      loom_vector_fragment_store_view(op) != view->view_value) {
    return false;
  }
  if (!loom_type_is_vector(
          loom_module_value_type(module, loom_vector_fragment_store_value(op))) ||
      loom_type_element_type(
          loom_module_value_type(module, loom_vector_fragment_store_value(op))) !=
          LOOM_SCALAR_TYPE_F32) {
    return false;
  }
  for (int64_t tid = 0; tid < base_env->threads; ++tid) {
    loom_wfi_env_t env = *base_env;
    env.tid = tid;
    env.var_count = 0;
    int64_t row = 0, col = 0, rows = 0, cols = 0;
    if (!loom_wfi_eval_fragment_origin(module, op, &env, &row, &col, &rows,
                                       &cols) ||
        row != 0 || col != 0 || rows != view->rows || cols != view->cols) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_fragment_store_marks_coverage(
    loom_module_t* module, const loom_op_t* op, const loom_wfi_view_t* view,
    const loom_wfi_env_t* env, loom_wfi_coverage_t* coverage) {
  if (!loom_vector_fragment_store_isa(op) ||
      loom_vector_fragment_store_role(op) != LOOM_VECTOR_ROLE_RESULT ||
      loom_vector_fragment_store_view(op) != view->view_value) {
    return false;
  }
  int64_t row = 0, col = 0, rows = 0, cols = 0;
  if (!loom_wfi_eval_fragment_origin(module, op, env, &row, &col, &rows,
                                     &cols)) {
    return false;
  }
  int64_t offset = 0;
  if (!loom_wfi_view_offset(module, view, env, &offset) || row < 0 ||
      col < 0 || row + rows > view->rows || col + cols > view->cols) {
    return false;
  }
  loom_wfi_bits_t* bits = loom_wfi_coverage_group(coverage, offset);
  if (bits == NULL) {
    return false;
  }
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      loom_wfi_bits_set(
          bits, (uint32_t)((row + r) * view->cols + (col + c)));
    }
  }
  return true;
}

static bool loom_wfi_op_reads_alloca(const loom_module_t* module,
                                     const loom_op_t* op,
                                     loom_value_id_t alloca_value) {
  if (!loom_wfi_op_touches_alloca(module, op, alloca_value)) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (loom_traits_may_write(traits) &&
      (loom_view_store_isa(op) || loom_vector_store_isa(op) ||
       loom_vector_fragment_store_isa(op))) {
    return false;
  }
  return loom_traits_may_read(traits);
}

static bool loom_wfi_condition_subgroup_uniform(
    loom_module_t* module, loom_value_id_t condition,
    const loom_wfi_env_t* env) {
  if (env->subgroup_size <= 0) {
    return false;
  }
  const int64_t subgroup = env->tid / env->subgroup_size;
  const int64_t first = subgroup * env->subgroup_size;
  const int64_t end = first + env->subgroup_size;
  if (first < 0 || end > env->threads) {
    return false;
  }
  int64_t expected = 0;
  for (int64_t tid = first; tid < end; ++tid) {
    loom_wfi_env_t peer = *env;
    peer.tid = tid;
    int64_t value = 0;
    if (!loom_wfi_eval_i64(module, condition, &peer, &value)) {
      return false;
    }
    if (tid == first) {
      expected = value;
    } else if ((value != 0) != (expected != 0)) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_simulate_overwrite_ops(
    loom_module_t* module, const loom_block_t* block, const loom_op_t* stop_op,
    const loom_wfi_view_t* view, const loom_wfi_env_t* env,
    loom_wfi_coverage_t* coverage, bool* out_saw_barrier) {
  for (const loom_op_t* op = block->first_op; op != NULL && op != stop_op;
       op = op->next_op) {
    if (loom_kernel_barrier_isa(op)) {
      *out_saw_barrier = true;
      return true;
    }
    if (loom_scf_if_isa(op) && op->result_count == 0) {
      int64_t condition = 0;
      if (!loom_wfi_condition_subgroup_uniform(
              module, loom_scf_if_condition(op), env) ||
          !loom_wfi_eval_i64(module, loom_scf_if_condition(op), env,
                             &condition)) {
        return false;
      }
      if (condition != 0) {
        const loom_region_t* region = loom_scf_if_then_region(op);
        if (region == NULL || region->block_count != 1) {
          return false;
        }
        bool barrier = false;
        if (!loom_wfi_simulate_overwrite_ops(
                module, loom_region_const_entry_block(region), NULL, view, env,
                coverage, &barrier)) {
          return false;
        }
        if (barrier) {
          return false;
        }
      } else if (loom_scf_if_else_region(op) != NULL) {
        const loom_region_t* region = loom_scf_if_else_region(op);
        if (region->block_count != 1) {
          return false;
        }
        bool barrier = false;
        if (!loom_wfi_simulate_overwrite_ops(
                module, loom_region_const_entry_block(region), NULL, view, env,
                coverage, &barrier)) {
          return false;
        }
        if (barrier) {
          return false;
        }
      }
      continue;
    }
    if (loom_scf_for_isa(op) || loom_kernel_barrier_isa(op)) {
      return false;
    }
    if (!loom_wfi_op_touches_alloca(module, op, view->alloca_value)) {
      continue;
    }
    if (loom_vector_fragment_store_isa(op)) {
      if (!loom_wfi_fragment_store_marks_coverage(module, op, view, env,
                                                  coverage)) {
        return false;
      }
      continue;
    }
    if (loom_vector_store_isa(op) || loom_view_store_isa(op)) {
      if ((loom_vector_store_isa(op) &&
           loom_vector_store_view(op) != view->view_value) ||
          (loom_view_store_isa(op) &&
           loom_view_store_view(op) != view->view_value)) {
        return false;
      }
      int64_t indices[2] = {0, 0};
      if (!loom_wfi_eval_indices(module, op, false, env, indices, 2)) {
        return false;
      }
      int64_t elements = 1;
      if (loom_vector_store_isa(op)) {
        const loom_type_t value_type = loom_module_value_type(
            module, loom_vector_store_value(op));
        if (!loom_type_is_vector(value_type) ||
            loom_type_rank(value_type) != 1 ||
            loom_type_dim_is_dynamic_at(value_type, 0)) {
          return false;
        }
        elements = loom_type_dim_static_size_at(value_type, 0);
      }
      if (!loom_wfi_mark_store_cells(module, view, env, indices[0], indices[1],
                                     elements, coverage)) {
        return false;
      }
      continue;
    }
    // Any other access to the target before full coverage is unknown.
    return false;
  }
  return true;
}

static bool loom_wfi_loop_overwrite_safe(loom_module_t* module,
                                         const loom_op_t* loop_op,
                                         const loom_wfi_view_t* view,
                                         const loom_wfi_env_t* base_env) {
  if (!loom_scf_for_isa(loop_op) || loop_op->result_count != 0) {
    return false;
  }
  const loom_region_t* body = loom_scf_for_body(loop_op);
  if (body == NULL || body->block_count != 1) {
    return false;
  }
  const loom_block_t* body_block = loom_region_const_entry_block(body);
  if (body_block == NULL) {
    return false;
  }
  const loom_value_id_t induction =
      body_block->arg_count > 0 ? loom_block_arg_id(body_block, 0)
                                : LOOM_VALUE_ID_INVALID;
  if (induction == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_id_t lower_value = loom_scf_for_lower_bound(loop_op);
  const loom_value_id_t upper_value = loom_scf_for_upper_bound(loop_op);
  const loom_value_id_t step_value = loom_scf_for_step(loop_op);
  int64_t lower = 0, upper = 0, step = 0;
  for (int64_t tid = 0; tid < base_env->threads; ++tid) {
    loom_wfi_env_t env = *base_env;
    env.tid = tid;
    env.var_count = 0;
    int64_t l = 0, u = 0, s = 0;
    if (!loom_wfi_eval_i64(module, lower_value, &env, &l) ||
        !loom_wfi_eval_i64(module, upper_value, &env, &u) ||
        !loom_wfi_eval_i64(module, step_value, &env, &s) || s <= 0) {
      return false;
    }
    if (tid == 0) {
      lower = l;
      upper = u;
      step = s;
    } else if (l != lower || u != upper || s != step) {
      return false;
    }
  }
  if (lower >= upper) {
    return false;
  }
  uint32_t iteration = 0;
  for (int64_t value = lower; value < upper; value += step) {
    if (++iteration > LOOM_WFI_MAX_OVERWRITE_ITERS) {
      return false;
    }
    loom_wfi_coverage_t coverage;
    loom_wfi_coverage_reset(&coverage);
    for (int64_t tid = 0; tid < base_env->threads; ++tid) {
      loom_wfi_env_t env = *base_env;
      env.tid = tid;
      env.var_count = 0;
      if (!loom_wfi_env_bind(&env, induction, value)) {
        return false;
      }
      bool saw_barrier = false;
      if (!loom_wfi_simulate_overwrite_ops(module, body_block, NULL, view,
                                            &env, &coverage, &saw_barrier) ||
          !saw_barrier) {
        return false;
      }
    }
    if (!loom_wfi_coverage_full(&coverage, view->cells)) {
      return false;
    }
  }
  return true;
}

static bool loom_wfi_fill_is_dead_after_fold(
    loom_wfi_context_t* context, const loom_wfi_view_t* view,
    loom_op_t* fill_op, const loom_wfi_env_t* base_env,
    loom_op_t** out_insert_barrier_before) {
  *out_insert_barrier_before = NULL;
  loom_module_t* module = context->module;
  for (loom_op_t* op = fill_op->next_op; op != NULL; op = op->next_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    if (loom_wfi_is_folded_load(context, op, view)) {
      continue;
    }
    if (loom_kernel_barrier_isa(op)) {
      continue;
    }
    if (loom_scf_if_isa(op) && !loom_wfi_op_touches_alloca(
                                   module, op, view->alloca_value)) {
      continue;
    }
    if (loom_scf_for_isa(op)) {
      if (!loom_wfi_op_touches_alloca(module, op, view->alloca_value)) {
        // Structured loops do not carry memory effects; inspect operands only
        // through target accesses inside their regions below.
        bool touches = false;
        // Conservatively check whether the loop contains any target access by
        // scanning its body directly.
        const loom_region_t* region = loom_scf_for_body(op);
        if (region != NULL && region->block_count == 1) {
          const loom_block_t* block = loom_region_const_entry_block(region);
          for (const loom_op_t* child = block->first_op; child != NULL;
               child = child->next_op) {
            if (loom_wfi_op_touches_alloca(module, child,
                                           view->alloca_value) ||
                (loom_scf_if_isa(child) &&
                 loom_wfi_op_touches_alloca(module, child,
                                            view->alloca_value))) {
              touches = true;
              break;
            }
          }
        }
        if (!touches) {
          continue;
        }
      }
      if (loom_wfi_loop_overwrite_safe(module, op, view, base_env)) {
        *out_insert_barrier_before = op;
        return true;
      }
      return false;
    }
    if (!loom_wfi_op_touches_alloca(module, op, view->alloca_value)) {
      continue;
    }
    if (loom_vector_fragment_store_isa(op)) {
      if (loom_wfi_fragment_store_covers_full_view(module, op, view,
                                                   base_env)) {
        // Once the whole view is overwritten, later reads observe the new
        // values. Require synchronization before any subsequent target read.
        bool saw_barrier = false;
        for (loom_op_t* after = op->next_op; after != NULL;
             after = after->next_op) {
          if (loom_kernel_barrier_isa(after)) {
            saw_barrier = true;
            return true;
          }
          if (loom_wfi_op_reads_alloca(module, after, view->alloca_value)) {
            return saw_barrier;
          }
          if (loom_scf_for_isa(after) || loom_scf_if_isa(after)) {
            // A read inside structure before a barrier is not ordered.
            if (loom_wfi_op_touches_alloca(module, after, view->alloca_value)) {
              return false;
            }
          }
        }
        // No later target read found.
        return true;
      }
      return false;
    }
    if (loom_wfi_op_reads_alloca(module, op, view->alloca_value)) {
      return false;
    }
    return false;
  }
  // Fill has no remaining accesses at all.
  return true;
}

static bool loom_wfi_op_may_write_recursive(const loom_module_t* module,
                                            const loom_op_t* op,
                                            uint32_t depth) {
  if (depth > 16 || op == NULL) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (loom_traits_may_write(traits)) {
    return true;
  }
  for (uint8_t r = 0; r < op->region_count; ++r) {
    const loom_region_t* region = loom_op_regions(op)[r];
    if (region == NULL) continue;
    for (uint16_t b = 0; b < region->block_count; ++b) {
      const loom_block_t* block = loom_region_const_block(region, b);
      for (const loom_op_t* child = block->first_op; child != NULL;
           child = child->next_op) {
        if (loom_wfi_op_may_write_recursive(module, child, depth + 1)) {
          return true;
        }
      }
    }
  }
  return false;
}

static bool loom_wfi_barrier_is_dead_after_fill(loom_module_t* module,
                                                loom_op_t* barrier_op) {
  if (barrier_op == NULL || barrier_op->parent_block == NULL) {
    return false;
  }
  const loom_block_t* block = barrier_op->parent_block;
  for (loom_op_t* op = block->first_op; op != NULL && op != barrier_op;
       op = op->next_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_buffer_alloca_isa(op) || loom_buffer_view_isa(op)) {
      continue;
    }
    if (loom_wfi_op_may_write_recursive(module, op, 0)) {
      return false;
    }
  }
  return true;
}

typedef struct loom_wfi_collect_t {
  const loom_module_t* module;
  iree_arena_allocator_t* arena;
  loom_op_t** loads;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_wfi_collect_t;

static iree_status_t loom_wfi_collect_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_wfi_collect_t* collect = user_data;
  if (!loom_vector_fragment_load_isa(op) ||
      loom_vector_fragment_load_role(op) != LOOM_VECTOR_ROLE_INIT ||
      op->parent_block == NULL) {
    return iree_ok_status();
  }
  if (collect->count == collect->capacity) {
    const iree_host_size_t new_capacity =
        collect->capacity == 0 ? 8 : collect->capacity * 2;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        collect->arena, collect->count, new_capacity, sizeof(*collect->loads),
        &collect->capacity, (void**)&collect->loads));
  }
  collect->loads[collect->count++] = op;
  return iree_ok_status();
}

static bool loom_wfi_find_fill_for_load(
    loom_wfi_context_t* context, const loom_wfi_view_t* view,
    loom_op_t* load_op, const loom_wfi_env_t* base_env,
    loom_wfi_fill_t* out_fill) {
  loom_module_t* module = context->module;
  for (loom_op_t* op = load_op->prev_op; op != NULL; op = op->prev_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    if (loom_wfi_is_folded_load(context, op, view)) {
      continue;
    }
    if (loom_vector_fragment_load_isa(op) &&
        loom_vector_fragment_load_role(op) == LOOM_VECTOR_ROLE_INIT &&
        loom_vector_fragment_load_view(op) == view->view_value) {
      // Unprocessed sibling init load from the same view keeps scanning; the
      // fill coverage proof applies to all such reads.
      continue;
    }
    if (loom_kernel_barrier_isa(op)) {
      continue;
    }
    if (!loom_wfi_op_touches_alloca(module, op, view->alloca_value)) {
      continue;
    }
    loom_wfi_coverage_t coverage;
    if (loom_wfi_recognize_fill(module, op, view, base_env, out_fill,
                                &coverage) &&
        loom_wfi_coverage_full(&coverage, view->cells)) {
      return true;
    }
    return false;
  }
  return false;
}

iree_status_t loom_workgroup_fragment_init_run(loom_pass_t* pass,
                                               loom_module_t* module,
                                               loom_func_like_t function) {
  if (!loom_kernel_def_isa(function.op)) {
    return iree_ok_status();
  }
  const loom_region_t* body = loom_func_like_body(function);
  if (body == NULL || body->block_count != 1) {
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
  const int64_t subgroup_size =
      (bundle && bundle->snapshot) ? (int64_t)bundle->snapshot->subgroup_size
                                   : 0;
  if (subgroup_size <= 0) {
    return iree_ok_status();
  }
  loom_pass_value_fact_scope_t fact_scope =
      loom_pass_value_fact_scope_function_for_target(function, target_facts);
  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_value_facts_acquire(pass, module, fact_scope, &facts));
  loom_target_workgroup_size_t workgroup_size = {0};
  if (!loom_kernel_def_static_workgroup_size_from_facts(
          module, function.op, facts, &workgroup_size) ||
      workgroup_size.x == 0 || workgroup_size.y != 1 ||
      workgroup_size.z != 1 ||
      workgroup_size.x > LOOM_WFI_MAX_THREADS) {
    return iree_ok_status();
  }

  iree_arena_allocator_t scratch;
  iree_arena_initialize(pass->arena->block_pool, &scratch);
  loom_wfi_collect_t collect = {
      .module = module,
      .arena = &scratch,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){.fn = loom_wfi_collect_callback,
                             .user_data = &collect},
      &walk_result);
  if (!iree_status_is_ok(status) || collect.count == 0) {
    iree_arena_deinitialize(&scratch);
    return status;
  }

  loom_wfi_candidate_t* candidates = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &scratch, collect.count, sizeof(*candidates), (void**)&candidates));
  loom_wfi_context_t context = {
      .module = module,
      .function = function,
      .subgroup_size = subgroup_size,
      .threads = (int64_t)workgroup_size.x,
      .arena = &scratch,
      .candidates = candidates,
      .candidate_count = 0,
  };
  const loom_wfi_env_t base_env = {
      .tid = 0,
      .subgroup_size = subgroup_size,
      .threads = (int64_t)workgroup_size.x,
  };
  for (iree_host_size_t i = 0; i < collect.count && iree_status_is_ok(status);
       ++i) {
    loom_op_t* load_op = collect.loads[i];
    if (iree_any_bit_set(load_op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    const loom_value_id_t view_id = loom_vector_fragment_load_view(load_op);
    loom_wfi_view_t view;
    if (!loom_wfi_get_view(module, view_id, &view)) {
      continue;
    }
    const loom_type_t result_type =
        loom_module_value_type(module, loom_vector_fragment_load_result(load_op));
    if (!loom_type_is_vector(result_type) || loom_type_rank(result_type) != 1 ||
        loom_type_element_type(result_type) != LOOM_SCALAR_TYPE_F32 ||
        loom_vector_fragment_load_blocks_is_present(load_op) ||
        loom_vector_fragment_load_auxiliary(load_op).count != 0) {
      continue;
    }
    loom_wfi_fill_t fill = {0};
    if (!loom_wfi_find_fill_for_load(&context, &view, load_op, &base_env,
                                     &fill)) {
      continue;
    }
    candidates[context.candidate_count++] = (loom_wfi_candidate_t){
        .load_op = load_op,
        .fill_op = fill.fill_op,
        .zero_store = fill.zero_store,
        .fill_view_op = fill.fill_view_op,
        .fill_is_loop = fill.is_loop,
    };
  }

  // Mark fills safe to erase after all their init loads are folded.
  for (iree_host_size_t i = 0; i < context.candidate_count; ++i) {
    loom_wfi_candidate_t* candidate = &candidates[i];
    if (candidate->fill_op == NULL) {
      continue;
    }
    loom_wfi_view_t view;
    if (!loom_wfi_get_view(
            module, loom_vector_fragment_load_view(candidate->load_op),
            &view)) {
      candidate->fill_op = NULL;
      continue;
    }
    // If any other candidate already shares this fill, its load will also be
    // folded; erase decision is per fill.
    bool already = false;
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (candidates[j].fill_op == candidate->fill_op) {
        already = true;
        break;
      }
    }
    if (already) {
      candidate->erase_fill = true;
      candidate->insert_barrier_before = NULL;
      continue;
    }
    loom_op_t* insert_barrier_before = NULL;
    if (!loom_wfi_fill_is_dead_after_fold(&context, &view, candidate->fill_op,
                                          &base_env, &insert_barrier_before)) {
      candidate->fill_op = NULL;
      candidate->zero_store = NULL;
      continue;
    }
    candidate->erase_fill = true;
    candidate->insert_barrier_before = insert_barrier_before;
    loom_op_t* barrier_after = candidate->fill_op->next_op;
    if (barrier_after != NULL && loom_kernel_barrier_isa(barrier_after)) {
      candidate->erase_barrier = barrier_after;
    }
  }

  bool changed = false;
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t f32_type = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  for (iree_host_size_t i = 0; i < context.candidate_count; ++i) {
    loom_wfi_candidate_t* candidate = &candidates[i];
    loom_op_t* load_op = candidate->load_op;
    if (iree_any_bit_set(load_op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    const loom_value_id_t result_value =
        loom_vector_fragment_load_result(load_op);
    const loom_type_t result_type =
        loom_module_value_type(module, result_value);
    const loom_value_id_t rows = loom_vector_fragment_load_rows(load_op);
    const loom_value_id_t columns = loom_vector_fragment_load_columns(load_op);
    loom_builder_set_before(&rewriter.builder, load_op);
    loom_value_id_t zero_value = LOOM_VALUE_ID_INVALID;
    if (i == 0) {
      // The first zero fragment in a function can use the direct constant
      // splat. Later zero fragments use a distinct runtime-zero expression so
      // equal-content initial accumulators never share one low-level AGPR
      // carrier, which would require an unavailable AGPR-to-AGPR move on
      // CDNA1.
      loom_op_t* zero_op = NULL;
      status = loom_vector_splatf_build(&rewriter.builder, 0.0, result_type,
                                        load_op->location, &zero_op);
      if (!iree_status_is_ok(status)) break;
      zero_value = loom_vector_splatf_result(zero_op);
    } else {
      loom_op_t* wg_op = NULL;
      status = loom_kernel_workgroup_id_build(
          &rewriter.builder, LOOM_KERNEL_DIMENSION_X, index_type,
          load_op->location, &wg_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* tag_op = NULL;
      status = loom_index_constant_build(
          &rewriter.builder, loom_attr_i64((int64_t)i), index_type,
          load_op->location, &tag_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* shifted_op = NULL;
      status = loom_index_add_build(
          &rewriter.builder, loom_kernel_workgroup_id_result(wg_op),
          loom_index_constant_result(tag_op), index_type, load_op->location,
          &shifted_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* cast_op = NULL;
      status = loom_index_cast_build(
          &rewriter.builder, loom_index_add_result(shifted_op), index_type,
          i32_type, load_op->location, &cast_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* fp_op = NULL;
      status = loom_scalar_sitofp_build(
          &rewriter.builder, loom_index_cast_result(cast_op), i32_type,
          f32_type, load_op->location, &fp_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* zero_scalar_op = NULL;
      status = loom_scalar_subf_build(
          &rewriter.builder, 0, loom_scalar_sitofp_result(fp_op),
          loom_scalar_sitofp_result(fp_op), f32_type, load_op->location,
          &zero_scalar_op);
      if (!iree_status_is_ok(status)) break;
      loom_op_t* splat_op = NULL;
      status = loom_vector_splat_build(
          &rewriter.builder, loom_scalar_subf_result(zero_scalar_op),
          result_type, load_op->location, &splat_op);
      if (!iree_status_is_ok(status)) break;
      zero_value = loom_vector_splat_result(splat_op);
    }
    loom_op_t* fragment_op = NULL;
    status = loom_vector_fragment_build(
        &rewriter.builder, /*build_flags=*/0, LOOM_VECTOR_ROLE_INIT, zero_value,
        LOOM_VALUE_ID_INVALID, rows, columns, NULL, 0, NULL, 0, result_type,
        load_op->location, &fragment_op);
    if (!iree_status_is_ok(status)) break;
    const loom_value_id_t replacement =
        loom_vector_fragment_result(fragment_op);
    status = loom_rewriter_replace_all_uses_and_erase(&rewriter, load_op,
                                                       &replacement, 1);
    if (!iree_status_is_ok(status)) break;
    changed = true;
  }
  // Erase marked zero fills and orphaned barriers.
  for (iree_host_size_t i = 0; i < context.candidate_count &&
                               iree_status_is_ok(status);
       ++i) {
    loom_wfi_candidate_t* candidate = &candidates[i];
    if (!candidate->erase_fill || candidate->fill_op == NULL ||
        iree_any_bit_set(candidate->fill_op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    loom_op_t* fill_op = candidate->fill_op;
    // Later candidates may share this fill; clear them before erasing so no
    // dangling op pointer is inspected.
    for (iree_host_size_t j = i + 1; j < context.candidate_count; ++j) {
      if (candidates[j].fill_op == fill_op) {
        candidates[j].fill_op = NULL;
        candidates[j].zero_store = NULL;
        candidates[j].erase_fill = false;
      }
    }
    loom_op_t* barrier_op = candidate->erase_barrier;
    if (candidate->insert_barrier_before != NULL &&
        !iree_any_bit_set(candidate->insert_barrier_before->flags,
                          LOOM_OP_FLAG_DEAD)) {
      loom_builder_set_before(&rewriter.builder,
                              candidate->insert_barrier_before);
      loom_op_t* barrier = NULL;
      status = loom_kernel_barrier_build(
          &rewriter.builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
          LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL,
          candidate->insert_barrier_before->location, &barrier);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    status = loom_rewriter_erase(&rewriter, fill_op);
    if (!iree_status_is_ok(status)) {
      break;
    }
    changed = true;
    if (barrier_op != NULL &&
        !iree_any_bit_set(barrier_op->flags, LOOM_OP_FLAG_DEAD) &&
        loom_wfi_barrier_is_dead_after_fill(module, barrier_op)) {
      status = loom_rewriter_erase(&rewriter, barrier_op);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  iree_arena_deinitialize(&scratch);
  if (iree_status_is_ok(status) && changed) {
    if (pass->value_facts) {
      loom_pass_value_fact_owner_invalidate(pass->value_facts);
    }
    loom_pass_mark_changed(pass);
  }
  return status;
}
