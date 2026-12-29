// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/kernel_launch_graph.h"

#include <string.h>

#include "loom/analysis/view_regions.h"
#include "loom/ir/context.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/util/reference_facts.h"

#define LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH 12
#define LOOM_KERNEL_LAUNCH_GRAPH_MAX_ENDPOINTS 32
#define LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH 24
#define LOOM_KERNEL_LAUNCH_GRAPH_MAX_SORTED_OPERANDS 64

static const loom_op_t* loom_launch_defining_op(const loom_value_t* value);
static bool loom_kernel_launch_graph_op_is_collective(const loom_op_t* op);
static bool loom_launch_is_reduction(const loom_op_t* op);
static bool loom_launch_has_input(const loom_module_t* module,
                                  const loom_op_t* op, bool reduction,
                                  unsigned depth);
static bool loom_launch_op_is_normalization_chain(const loom_op_t* op);

static void loom_launch_add_saturating(uint16_t* accumulator, uint16_t addend) {
  *accumulator = *accumulator > UINT16_MAX - addend ? UINT16_MAX
                                                    : *accumulator + addend;
}

static uint64_t loom_launch_hash_mix(uint64_t hash, uint64_t value) {
  hash ^= value;
  return hash * UINT64_C(1099511628211);
}

static uint64_t loom_launch_hash_split(uint64_t value) {
  value += UINT64_C(0x9e3779b97f4a7c15);
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

typedef struct loom_launch_canonical_hash_t {
  const loom_module_t* module;
  iree_arena_allocator_t* arena;
  uint32_t* keys;
  uint64_t* values;
  uint32_t capacity;
  uint32_t count;
} loom_launch_canonical_hash_t;

static iree_status_t loom_launch_canonical_hash_grow(
    loom_launch_canonical_hash_t* map, uint32_t new_capacity) {
  uint32_t* keys = NULL;
  uint64_t* values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(map->arena, new_capacity,
                                                 sizeof(*keys), (void**)&keys));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      map->arena, new_capacity, sizeof(*values), (void**)&values));
  memset(keys, 0xff, new_capacity * sizeof(*keys));
  const uint32_t old_capacity = map->capacity;
  uint32_t* old_keys = map->keys;
  uint64_t* old_values = map->values;
  map->keys = keys;
  map->values = values;
  map->capacity = new_capacity;
  map->count = 0;
  for (uint32_t i = 0; i < old_capacity; ++i) {
    if (old_keys[i] == UINT32_MAX) {
      continue;
    }
    uint32_t slot =
        (uint32_t)loom_launch_hash_split(old_keys[i]) & (new_capacity - 1);
    while (keys[slot] != UINT32_MAX) {
      slot = (slot + 1) & (new_capacity - 1);
    }
    keys[slot] = old_keys[i];
    values[slot] = old_values[i];
    ++map->count;
  }
  return iree_ok_status();
}

static bool loom_launch_canonical_hash_lookup(
    const loom_launch_canonical_hash_t* map, uint32_t key, uint64_t* value) {
  if (map->capacity == 0) {
    return false;
  }
  uint32_t slot = (uint32_t)loom_launch_hash_split(key) & (map->capacity - 1);
  for (uint32_t probes = 0; probes < map->capacity; ++probes) {
    if (map->keys[slot] == UINT32_MAX) {
      return false;
    }
    if (map->keys[slot] == key) {
      *value = map->values[slot];
      return true;
    }
    slot = (slot + 1) & (map->capacity - 1);
  }
  return false;
}

static iree_status_t loom_launch_canonical_hash_insert(
    loom_launch_canonical_hash_t* map, uint32_t key, uint64_t value) {
  if (map->capacity == 0) {
    IREE_RETURN_IF_ERROR(loom_launch_canonical_hash_grow(map, 128));
  } else if ((map->count + 1) * 2 >= map->capacity) {
    IREE_RETURN_IF_ERROR(
        loom_launch_canonical_hash_grow(map, map->capacity * 2));
  }
  uint32_t slot = (uint32_t)loom_launch_hash_split(key) & (map->capacity - 1);
  while (map->keys[slot] != UINT32_MAX && map->keys[slot] != key) {
    slot = (slot + 1) & (map->capacity - 1);
  }
  if (map->keys[slot] == UINT32_MAX) {
    map->keys[slot] = key;
    ++map->count;
  }
  map->values[slot] = value;
  return iree_ok_status();
}

static uint64_t loom_launch_canonical_value_hash(
    loom_launch_canonical_hash_t* map, loom_value_id_t value_id, uint8_t depth);

static bool loom_launch_projection_source(const loom_op_t* def,
                                          loom_value_id_t value,
                                          loom_value_id_t* out_source);

static uint32_t loom_launch_op_ordinal(const loom_block_t* block,
                                       const loom_op_t* op);
static bool loom_kernel_launch_graph_view_is_parameter(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t view_value, uint16_t* out_parameter);
// The summary of one local function called by the body being summarized.
typedef struct loom_launch_callee_summary_t {
  loom_symbol_id_t symbol;
  loom_kernel_body_summary_t summary;
} loom_launch_callee_summary_t;

// Calls nested more deeply than this are not followed.
#define LOOM_KERNEL_LAUNCH_GRAPH_MAX_CALLEE_DEPTH 4

typedef struct loom_launch_summary_context_t {
  const loom_module_t* module;
  const loom_block_t* body_block;
  iree_arena_allocator_t* arena;
  loom_kernel_body_summary_t* summary;
  loom_launch_canonical_hash_t canonical;
  uint16_t next_memory_ordinal;
  // Parameters accessed by reads and writes inside loop regions. The summary
  // marks a recurrent update when the same parameter appears in both sets.
  uint8_t* loop_read_parameters;
  uint8_t* loop_write_parameters;
  uint16_t loop_depth;
  // Set once the body's first load before any store has classified |input|.
  bool input_recorded;
  // Summaries of the local functions the body calls, in call order, and the
  // nesting of summaries being merged, so that a recursive callee is cut
  // off rather than followed.
  loom_launch_callee_summary_t* callees;
  uint16_t callee_count;
  uint8_t callee_depth;
  // The comparisons that head a selection update, in visitation order.
  const loom_op_t** selection_compares;
  uint16_t selection_compare_count;
} loom_launch_summary_context_t;
static bool loom_launch_is_integer_to_float(const loom_op_t* op);
static bool loom_launch_merge_call(loom_launch_summary_context_t* context,
                                   const loom_op_t* call);
static bool loom_launch_call_callee(loom_launch_summary_context_t* context,
                                    const loom_op_t* call,
                                    const loom_kernel_body_summary_t** out);
static void loom_launch_recognize_dequantization(
    const loom_module_t* module, const loom_op_t* op, bool in_loop,
    loom_kernel_body_summary_t* summary);
static void loom_launch_recognize_quantization(
    const loom_module_t* module, const loom_op_t* op,
    loom_kernel_body_summary_t* summary);

static uint64_t loom_launch_canonical_op_hash(loom_launch_canonical_hash_t* map,
                                              const loom_op_t* op,
                                              uint8_t depth) {
  uint64_t hash = UINT64_C(1469598103934665603);
  hash = loom_launch_hash_mix(hash, (uint64_t)op->kind);
  hash = loom_launch_hash_mix(hash, op->attribute_count);
  for (uint16_t i = 0; i < op->attribute_count; ++i) {
    hash = loom_launch_hash_mix(
        hash, loom_attribute_hash(&loom_op_const_attrs(op)[i]));
  }
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const uint32_t type_hash =
        loom_type_hash(loom_module_value_type(map->module, results[i]));
    hash = loom_launch_hash_mix(hash, type_hash);
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  uint64_t operand_hashes[LOOM_KERNEL_LAUNCH_GRAPH_MAX_SORTED_OPERANDS];
  const uint16_t sortable_count =
      op->operand_count <= LOOM_KERNEL_LAUNCH_GRAPH_MAX_SORTED_OPERANDS
          ? op->operand_count
          : 0;
  const loom_trait_flags_t traits = loom_op_effective_traits(map->module, op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const uint64_t operand_hash =
        operands[i] == LOOM_VALUE_ID_INVALID
            ? UINT64_C(0x9e3779b97f4a7c15)
            : loom_launch_canonical_value_hash(
                  map, operands[i], depth > 0 ? (uint8_t)(depth - 1) : 0);
    if (i < sortable_count) {
      operand_hashes[i] = operand_hash;
    } else {
      hash = loom_launch_hash_mix(hash, operand_hash);
    }
  }
  if (sortable_count != 0) {
    if (iree_any_bit_set(traits, LOOM_TRAIT_COMMUTATIVE)) {
      for (uint16_t i = 1; i < sortable_count; ++i) {
        uint64_t key = operand_hashes[i];
        uint16_t j = i;
        while (j > 0 && operand_hashes[j - 1] > key) {
          operand_hashes[j] = operand_hashes[j - 1];
          --j;
        }
        operand_hashes[j] = key;
      }
    }
    for (uint16_t i = 0; i < sortable_count; ++i) {
      hash = loom_launch_hash_mix(hash, operand_hashes[i]);
    }
  }
  return hash;
}

static uint64_t loom_launch_canonical_value_hash(
    loom_launch_canonical_hash_t* map, loom_value_id_t value_id,
    uint8_t depth) {
  if (value_id == LOOM_VALUE_ID_INVALID ||
      value_id >= map->module->values.count) {
    return UINT64_C(0x243f6a8885a308d3);
  }
  uint64_t cached = 0;
  if (loom_launch_canonical_hash_lookup(map, (uint32_t)value_id, &cached)) {
    return cached;
  }
  const loom_value_t* value = loom_module_value(map->module, value_id);
  if (!value || loom_value_is_block_arg(value) || depth == 0) {
    uint64_t leaf =
        loom_launch_hash_mix(UINT64_C(0x13198a2e03707344), value_id);
    leaf = loom_launch_hash_mix(
        leaf, loom_launch_hash_split(loom_type_hash(
                  loom_module_value_type(map->module, value_id))));
    // Do not memoize unresolved block arguments: an entry argument has already
    // been seeded by ordinal. Nested region arguments remain conservative.
    return leaf;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (!def) {
    return loom_launch_hash_mix(UINT64_C(0xa4093822299f31d0), value_id);
  }
  const uint64_t op_hash = loom_launch_canonical_op_hash(map, def, depth);
  const loom_value_id_t* results = loom_op_const_results(def);
  uint16_t result_ordinal = 0;
  while (result_ordinal < def->result_count &&
         results[result_ordinal] != value_id) {
    ++result_ordinal;
  }
  uint64_t hash = loom_launch_hash_mix(op_hash, result_ordinal);
  hash = loom_launch_hash_mix(
      hash, loom_type_hash(loom_module_value_type(map->module, value_id)));
  return hash;
}

static bool loom_launch_op_is_activation(const loom_op_t* op) {
  return loom_scalar_expf_isa(op) || loom_scalar_exp2f_isa(op) ||
         loom_scalar_expm1f_isa(op) || loom_scalar_tanhf_isa(op) ||
         loom_scalar_logisticf_isa(op) || loom_scalar_siluf_isa(op) ||
         loom_scalar_geluf_isa(op) || loom_scalar_softplusf_isa(op) ||
         loom_scalar_erff_isa(op) || loom_scalar_erfcf_isa(op) ||
         loom_vector_expf_isa(op) || loom_vector_exp2f_isa(op) ||
         loom_vector_expm1f_isa(op) || loom_vector_tanhf_isa(op) ||
         loom_vector_logisticf_isa(op) || loom_vector_siluf_isa(op) ||
         loom_vector_geluf_isa(op) || loom_vector_softplusf_isa(op) ||
         loom_vector_erff_isa(op) || loom_vector_erfcf_isa(op);
}

static bool loom_launch_op_is_quantization(const loom_op_t* op) {
  return loom_vector_bitpack_isa(op) || loom_vector_encode_isa(op) ||
         loom_vector_table_quantize_isa(op) ||
         op->kind == LOOM_OP_SCALAR_TRUNCI ||
         op->kind == LOOM_OP_SCALAR_FPTRUNC ||
         op->kind == LOOM_OP_VECTOR_TRUNCI ||
         op->kind == LOOM_OP_VECTOR_FPTRUNC;
}

static bool loom_launch_op_is_dequantization(const loom_op_t* op) {
  return loom_vector_bitunpacku_isa(op) || loom_vector_bitunpacks_isa(op) ||
         loom_vector_decode_isa(op) || loom_vector_table_lookup_isa(op) ||
         loom_vector_extf_isa(op) || op->kind == LOOM_OP_SCALAR_EXTF ||
         op->kind == LOOM_OP_SCALAR_EXTSI || op->kind == LOOM_OP_SCALAR_EXTUI ||
         op->kind == LOOM_OP_VECTOR_EXTSI || op->kind == LOOM_OP_VECTOR_EXTUI ||
         op->kind == LOOM_OP_SCALAR_BITCAST ||
         op->kind == LOOM_OP_VECTOR_BITCAST;
}

static bool loom_launch_operand_is_constant(const loom_module_t* module,
                                            loom_value_id_t value_id) {
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value_id));
  return def && iree_any_bit_set(loom_op_effective_traits(module, def),
                                 LOOM_TRAIT_CONSTANT_LIKE);
}

static bool loom_launch_op_is_nonconstant_add(const loom_module_t* module,
                                              const loom_op_t* op) {
  if (!(loom_scalar_addf_isa(op) || loom_vector_addf_isa(op) ||
        loom_scalar_addi_isa(op) || loom_vector_addi_isa(op))) {
    return false;
  }
  if (op->operand_count != 2) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  return !loom_launch_operand_is_constant(module, operands[0]) &&
         !loom_launch_operand_is_constant(module, operands[1]);
}

static bool loom_launch_operand_is_activation(const loom_module_t* module,
                                              loom_value_id_t value_id) {
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value_id));
  return def && loom_launch_op_is_activation(def);
}

static bool loom_launch_value_has_activation_operand(
    const loom_module_t* module, const loom_op_t* op) {
  if (op->operand_count != 2 ||
      !(loom_scalar_addf_isa(op) || loom_vector_addf_isa(op) ||
        loom_scalar_addi_isa(op) || loom_vector_addi_isa(op) ||
        loom_scalar_subf_isa(op) || loom_vector_subf_isa(op))) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  return loom_launch_operand_is_activation(module, operands[0]) ||
         loom_launch_operand_is_activation(module, operands[1]);
}

static bool loom_launch_op_is_normalization_root(const loom_op_t* op) {
  return loom_scalar_rsqrtf_isa(op) || loom_vector_rsqrtf_isa(op) ||
         loom_scalar_sqrtf_isa(op) || loom_vector_sqrtf_isa(op);
}

static bool loom_launch_op_is_normalization_chain(const loom_op_t* op) {
  return loom_scalar_addf_isa(op) || loom_vector_addf_isa(op) ||
         loom_scalar_subf_isa(op) || loom_vector_subf_isa(op) ||
         loom_scalar_mulf_isa(op) || loom_vector_mulf_isa(op) ||
         loom_scalar_divf_isa(op) || loom_vector_divf_isa(op) ||
         loom_scalar_fmaf_isa(op) || loom_vector_fmaf_isa(op);
}

static bool loom_launch_op_is_normalization_epilogue(const loom_op_t* op) {
  return loom_scalar_addf_isa(op) || loom_vector_addf_isa(op) ||
         loom_scalar_subf_isa(op) || loom_vector_subf_isa(op) ||
         loom_scalar_mulf_isa(op) || loom_vector_mulf_isa(op) ||
         loom_scalar_divf_isa(op) || loom_vector_divf_isa(op) ||
         loom_scalar_fmaf_isa(op) || loom_vector_fmaf_isa(op);
}

static bool loom_launch_has_normalization_root_input(
    const loom_module_t* module, const loom_op_t* op, unsigned depth) {
  if (!op) {
    return false;
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t value_id = loom_op_const_operands(op)[i];
    const loom_op_t* def =
        loom_launch_defining_op(loom_module_value(module, value_id));
    if (!def) {
      continue;
    }
    if (loom_launch_op_is_normalization_root(def) &&
        loom_launch_has_input(module, def, /*reduction=*/true, 6)) {
      return true;
    }
    if (depth && loom_launch_op_is_normalization_chain(def) &&
        loom_launch_has_normalization_root_input(module, def, depth - 1)) {
      return true;
    }
  }
  return false;
}

static void loom_launch_record_structure(
    const loom_module_t* module, const loom_op_t* op,
    const loom_block_t* body_block, bool in_loop,
    loom_kernel_body_summary_t* summary) {
  if (loom_launch_is_reduction(op)) {
    ++summary->reductions;
    summary->exp_feeds_reduction |= loom_launch_has_input(module, op, false, 2);
  } else if (loom_launch_op_is_normalization_root(op)) {
    if (loom_launch_has_input(module, op, true, 6)) {
      ++summary->normalizations;
      if (loom_scalar_rsqrtf_isa(op) || loom_vector_rsqrtf_isa(op)) {
        summary->reduction_feeds_rsqrt = true;
      }
    }
  } else if (loom_kernel_subgroup_scan_isa(op) ||
             loom_kernel_workgroup_scan_isa(op)) {
    ++summary->scans;
  } else if (loom_vector_dot4i_isa(op) || loom_vector_dot8i4_isa(op) ||
             loom_vector_dot4f8_isa(op)) {
    ++summary->packed_dots;
  } else if (loom_vector_dotf_isa(op) || loom_vector_dot2f_isa(op)) {
    ++summary->dots;
  } else if (loom_vector_gather_isa(op) || loom_vector_gather_mask_isa(op)) {
    ++summary->gathers;
  } else if (loom_vector_scatter_isa(op) || loom_vector_scatter_mask_isa(op)) {
    ++summary->scatters;
  }
  if (loom_launch_op_is_activation(op)) {
    ++summary->activations;
  }
  if (loom_launch_op_is_nonconstant_add(module, op)) {
    ++summary->residual_adds;
  }
  if (loom_launch_value_has_activation_operand(module, op)) {
    ++summary->activation_residuals;
  }
  if (loom_launch_op_is_normalization_epilogue(op) &&
      loom_launch_has_normalization_root_input(module, op, 1)) {
    ++summary->normalization_epilogues;
  }
  if (loom_launch_op_is_quantization(op)) {
    ++summary->quantization_ops;
  }
  if (loom_launch_op_is_dequantization(op)) {
    ++summary->dequantization_ops;
  }
  if (loom_launch_is_integer_to_float(op) || op->kind == LOOM_OP_SCALAR_EXTF ||
      op->kind == LOOM_OP_VECTOR_EXTF ||
      op->kind == LOOM_OP_VECTOR_DECODE ||
      op->kind == LOOM_OP_VECTOR_TABLE_LOOKUP) {
    loom_launch_recognize_dequantization(module, op, in_loop, summary);
  }
  if (loom_view_store_isa(op) || loom_vector_store_isa(op)) {
    const loom_value_id_t stored_view = loom_view_store_isa(op)
                                            ? loom_view_store_view(op)
                                            : loom_vector_store_view(op);
    uint16_t stored_parameter = UINT16_MAX;
    if (loom_kernel_launch_graph_view_is_parameter(module, body_block,
                                                   stored_view,
                                                   &stored_parameter)) {
      loom_launch_recognize_quantization(module, op, summary);
    }
  }
  if (loom_kernel_launch_graph_op_is_collective(op)) {
    ++summary->collective_ops;
  }
  if (loom_scf_for_isa(op) || loom_scf_while_isa(op)) {
    ++summary->loop_regions;
  }
}

static const loom_op_t* loom_launch_defining_op(const loom_value_t* value) {
  return value && !loom_value_is_block_arg(value) ? loom_value_def_op(value)
                                                  : NULL;
}

static bool loom_kernel_launch_graph_value_in_block(
    const loom_block_t* block, loom_value_id_t value_id,
    uint16_t* out_argument_index) {
  if (!block) {
    return false;
  }
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    if (block->arg_ids[i] == value_id) {
      if (out_argument_index) {
        *out_argument_index = i;
      }
      return true;
    }
  }
  return false;
}

// Traces a view value through transparent view-producing operations to the
// kernel body argument that owns its storage root.
static bool loom_kernel_launch_graph_trace_view_root(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t value_id, uint16_t* out_argument_index, bool* out_internal,
    uint8_t depth) {
  if (depth >= LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH) {
    return false;
  }
  if (loom_kernel_launch_graph_value_in_block(body_block, value_id,
                                              out_argument_index)) {
    return true;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* defining_op = loom_launch_defining_op(value);
  if (!defining_op) {
    return false;
  }
  if (defining_op->kind == LOOM_OP_BUFFER_ALLOCA ||
      defining_op->kind == LOOM_OP_VIEW_ALLOCA) {
    if (out_internal) {
      *out_internal = true;
    }
    if (out_argument_index) {
      *out_argument_index = UINT16_MAX;
    }
    return true;
  }
  loom_value_id_t source = LOOM_VALUE_ID_INVALID;
  if (!loom_launch_projection_source(defining_op, value_id, &source) ||
      source == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  return loom_kernel_launch_graph_trace_view_root(
      module, body_block, source, out_argument_index, out_internal,
      (uint8_t)(depth + 1));
}

static bool loom_kernel_launch_graph_memory_view_operand(
    const loom_op_t* op, loom_value_id_t* out_view,
    loom_view_access_flags_t* out_access) {
  switch (op->kind) {
    case LOOM_OP_VIEW_LOAD:
      *out_view = loom_view_load_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VIEW_STORE:
      *out_view = loom_view_store_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_LOAD:
      *out_view = loom_vector_load_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_STORE:
      *out_view = loom_vector_store_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_LOAD_MASK:
      *out_view = loom_vector_load_mask_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_STORE_MASK:
      *out_view = loom_vector_store_mask_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_LOAD_EXPAND:
      *out_view = loom_vector_load_expand_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_STORE_COMPRESS:
      *out_view = loom_vector_store_compress_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_GATHER:
      *out_view = loom_vector_gather_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_SCATTER:
      *out_view = loom_vector_scatter_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_GATHER_MASK:
      *out_view = loom_vector_gather_mask_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_SCATTER_MASK:
      *out_view = loom_vector_scatter_mask_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_FRAGMENT_LOAD:
      *out_view = loom_vector_fragment_load_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VECTOR_FRAGMENT_STORE:
      *out_view = loom_vector_fragment_store_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VIEW_ATOMIC_REDUCE:
      *out_view = loom_view_atomic_reduce_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VIEW_ATOMIC_RMW:
      *out_view = loom_view_atomic_rmw_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VIEW_ATOMIC_CMPXCHG:
      *out_view = loom_view_atomic_cmpxchg_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VIEW_ATOMIC_LOAD:
      *out_view = loom_view_atomic_load_view(op);
      *out_access = LOOM_VIEW_ACCESS_READ;
      return true;
    case LOOM_OP_VIEW_ATOMIC_STORE:
      *out_view = loom_view_atomic_store_view(op);
      *out_access = LOOM_VIEW_ACCESS_WRITE;
      return true;
    case LOOM_OP_VECTOR_ATOMIC_REDUCE:
      *out_view = loom_vector_atomic_reduce_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VECTOR_ATOMIC_REDUCE_MASK:
      *out_view = loom_vector_atomic_reduce_mask_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VECTOR_ATOMIC_RMW:
      *out_view = loom_vector_atomic_rmw_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VECTOR_ATOMIC_RMW_MASK:
      *out_view = loom_vector_atomic_rmw_mask_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    case LOOM_OP_VECTOR_ATOMIC_CMPXCHG:
      *out_view = loom_vector_atomic_cmpxchg_view(op);
      *out_access = (LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
      return true;
    default:
      return false;
  }
}

static bool loom_kernel_launch_graph_view_is_parameter(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t view_value, uint16_t* out_parameter) {
  uint16_t parameter = UINT16_MAX;
  bool internal = false;
  if (!loom_kernel_launch_graph_trace_view_root(module, body_block, view_value,
                                                &parameter, &internal, 0) ||
      internal || parameter == UINT16_MAX) {
    return false;
  }
  *out_parameter = parameter;
  return true;
}

// A loop whose carried value starts from a load of a parameter and whose
// result is stored back to the same parameter is a state update even after
// the producer load and consumer store moved outside the loop body.
static bool loom_kernel_launch_graph_loop_carries_parameter_update(
    const loom_module_t* module, const loom_block_t* body_block,
    const loom_op_t* loop_op) {
  const loom_value_slice_t iterations =
      loom_scf_for_isa(loop_op) ? loom_scf_for_iter_args(loop_op)
                                : loom_scf_while_iter_args(loop_op);
  const loom_value_slice_t results =
      loom_scf_for_isa(loop_op) ? loom_scf_for_results(loop_op)
                                : loom_scf_while_results(loop_op);
  if (iterations.count != results.count) {
    return false;
  }
  for (uint16_t i = 0; i < iterations.count; ++i) {
    const loom_value_t* initial = loom_module_value(module, iterations.values[i]);
    if (!initial || loom_value_is_block_arg(initial)) {
      continue;
    }
    const loom_op_t* load_op = loom_value_def_op(initial);
    if (!load_op || !loom_view_load_isa(load_op)) {
      continue;
    }
    uint16_t loaded_parameter = UINT16_MAX;
    if (!loom_kernel_launch_graph_view_is_parameter(
            module, body_block, loom_view_load_view(load_op),
            &loaded_parameter)) {
      continue;
    }
    const loom_value_t* result = loom_module_value(module, results.values[i]);
    if (!result || loom_value_has_attribute_uses(result)) {
      continue;
    }
    for (uint32_t use_index = 0; use_index < result->use_count; ++use_index) {
      const loom_op_t* user = loom_use_user_op(loom_value_uses(result)[use_index]);
      if (!user || !loom_view_store_isa(user) ||
          loom_view_store_value(user) != results.values[i]) {
        continue;
      }
      uint16_t stored_parameter = UINT16_MAX;
      if (loom_kernel_launch_graph_view_is_parameter(
              module, body_block, loom_view_store_view(user),
              &stored_parameter) &&
          stored_parameter == loaded_parameter) {
        return true;
      }
    }
  }
  return false;
}

// True when |value| is |followed| or is computed from it through region-free
// ops, as the index into a loaded sequence is from its induction variable.
static bool loom_launch_follows_value(const loom_module_t* module,
                                      loom_value_id_t value,
                                      loom_value_id_t followed, uint8_t depth) {
  if (value == followed) {
    return true;
  }
  if (depth == 0) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition || loom_value_is_block_arg(definition)) {
    return false;
  }
  const loom_op_t* def = loom_launch_defining_op(definition);
  if (!def || def->region_count != 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        loom_launch_follows_value(module, operands[i], followed,
                                  (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// True when |value| is computed from a dispatch, workitem or workgroup id,
// as the row a lane computes is. A block argument ends the walk.
static bool loom_launch_follows_thread(const loom_module_t* module,
                                       loom_value_id_t value, uint8_t depth) {
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition || loom_value_is_block_arg(definition)) {
    return false;
  }
  const loom_op_t* def = loom_launch_defining_op(definition);
  if (!def) {
    return false;
  }
  if (loom_kernel_workitem_id_isa(def) ||
      loom_kernel_workitem_dispatch_id_isa(def) ||
      loom_kernel_workgroup_id_isa(def)) {
    return true;
  }
  if (def->region_count != 0 || depth == 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        loom_launch_follows_thread(module, operands[i],
                                   (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// One load that supplies an operand of a contraction product.
typedef struct loom_launch_contraction_load_t {
  const loom_op_t* op;
  uint16_t parameter;
} loom_launch_contraction_load_t;

// True when a load reads the element |followed| selects, or, with |thread|,
// any launch coordinate: through its indices, or through the byte offset of
// the view it reads, as a load of one word at a computed address does.
static bool loom_launch_load_indices_follow(const loom_module_t* module,
                                            const loom_op_t* load,
                                            loom_value_id_t followed,
                                            bool thread) {
  const loom_value_slice_t indices = loom_view_load_isa(load)
                                         ? loom_view_load_indices(load)
                                         : loom_vector_load_indices(load);
  const uint8_t depth = LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH;
  for (iree_host_size_t i = 0; i < indices.count; ++i) {
    if (thread ? loom_launch_follows_thread(module, indices.values[i], depth)
               : loom_launch_follows_value(module, indices.values[i], followed,
                                           depth)) {
      return true;
    }
  }
  const loom_value_id_t view = loom_view_load_isa(load)
                                   ? loom_view_load_view(load)
                                   : loom_vector_load_view(load);
  const loom_op_t* view_def =
      loom_launch_defining_op(loom_module_value(module, view));
  if (!loom_buffer_view_isa(view_def)) {
    return false;
  }
  const loom_value_id_t offset = loom_buffer_view_byte_offset(view_def);
  return thread ? loom_launch_follows_thread(module, offset, depth)
                : loom_launch_follows_value(module, offset, followed, depth);
}

// True when |value| is, through pure ops such as the decoding of a
// quantized weight, a load of a kernel parameter whose index follows
// |followed|. Records that load.
static bool loom_launch_find_followed_load(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t value, loom_value_id_t followed, uint8_t depth,
    loom_launch_contraction_load_t* out_load) {
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition) {
    return false;
  }
  const loom_op_t* def = loom_launch_defining_op(definition);
  if (!def) {
    return false;
  }
  if (loom_view_load_isa(def) || loom_vector_load_isa(def)) {
    uint16_t parameter = UINT16_MAX;
    if (!loom_launch_load_indices_follow(module, def, followed, false) ||
        !loom_kernel_launch_graph_view_is_parameter(
            module, body_block,
            loom_view_load_isa(def) ? loom_view_load_view(def)
                                    : loom_vector_load_view(def),
            &parameter)) {
      return false;
    }
    out_load->op = def;
    out_load->parameter = parameter;
    return true;
  }
  if (def->region_count != 0 || depth == 0 ||
      !iree_all_bits_set(loom_op_effective_traits(module, def),
                         LOOM_TRAIT_PURE)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        loom_launch_find_followed_load(module, body_block, operands[i],
                                       followed, (uint8_t)(depth - 1),
                                       out_load)) {
      return true;
    }
  }
  return false;
}

static uint32_t loom_launch_argument_dependencies(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t value, uint8_t depth);

// Adds |coefficient| times a leaf to |form|, merging with a term over the
// same leaf.
static bool loom_launch_affine_add_term(loom_launch_affine_form_t* form,
                                        uint8_t leaf, uint32_t id,
                                        int64_t coefficient) {
  for (uint8_t i = 0; i < form->term_count; ++i) {
    if (form->terms[i].leaf == leaf && form->terms[i].id == id) {
      const int64_t sum = form->terms[i].coefficient + coefficient;
      if ((sum > 0) != (form->terms[i].coefficient > 0 || coefficient > 0) ||
          (form->terms[i].coefficient > 0 && coefficient > 0 && sum < 0)) {
        return false;
      }
      form->terms[i].coefficient = sum;
      return true;
    }
  }
  if (form->term_count == LOOM_LAUNCH_AFFINE_MAX_TERMS) {
    return false;
  }
  form->terms[form->term_count++] =
      (loom_launch_affine_term_t){.leaf = leaf, .id = id,
                                  .coefficient = coefficient};
  return true;
}

// Scales |form| by |factor|, refusing an overflow.
static bool loom_launch_affine_scale(loom_launch_affine_form_t* form,
                                     int64_t factor) {
  if (factor == 0) {
    form->constant = 0;
    form->term_count = 0;
    return true;
  }
  const int64_t constant = form->constant * factor;
  if (constant / factor != form->constant) {
    return false;
  }
  form->constant = constant;
  for (uint8_t i = 0; i < form->term_count; ++i) {
    const int64_t scaled = form->terms[i].coefficient * factor;
    if (scaled / factor != form->terms[i].coefficient) {
      return false;
    }
    form->terms[i].coefficient = scaled;
  }
  return true;
}

// The coordinate a launch coordinate operation names: its kind and
// dimension in one identifier.
static bool loom_launch_coordinate_leaf(const loom_op_t* def,
                                        uint32_t* out_id) {
  if (loom_kernel_workitem_id_isa(def) ||
      loom_kernel_workitem_dispatch_id_isa(def) ||
      loom_kernel_workgroup_id_isa(def)) {
    loom_kernel_dimension_t dimension = 0;
    if (loom_kernel_workitem_id_isa(def)) {
      dimension = loom_kernel_workitem_id_dimension(def);
    } else if (loom_kernel_workitem_dispatch_id_isa(def)) {
      dimension = loom_kernel_workitem_dispatch_id_dimension(def);
    } else {
      dimension = loom_kernel_workgroup_id_dimension(def);
    }
    *out_id = (uint32_t)def->kind << 3 | (uint32_t)dimension;
    return true;
  }
  if (loom_kernel_subgroup_lane_id_isa(def) ||
      loom_kernel_subgroup_id_isa(def)) {
    *out_id = (uint32_t)def->kind << 3;
    return true;
  }
  return false;
}

// The linear form of |value| over the entry arguments of |body_block|, the
// launch coordinates and the induction variable of |loop_entry|, the first
// argument of that block. False when the expression leaves the linear
// fragment: a division or remainder, a minimum or maximum, a bit operation,
// a value another block argument carries, a load or a call.
static bool loom_launch_affine_form(const loom_module_t* module,
                                    const loom_block_t* body_block,
                                    const loom_block_t* loop_entry,
                                    loom_value_id_t value, uint8_t depth,
                                    loom_launch_affine_form_t* out) {
  *out = (loom_launch_affine_form_t){0};
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  uint16_t argument = UINT16_MAX;
  if (loom_kernel_launch_graph_value_in_block(body_block, value, &argument)) {
    return argument < 64 &&
           loom_launch_affine_add_term(out, LOOM_LAUNCH_AFFINE_ARGUMENT,
                                       argument, 1);
  }
  if (loop_entry != NULL && loop_entry->arg_count != 0 &&
      loop_entry->arg_ids[0] == value) {
    return loom_launch_affine_add_term(out, LOOM_LAUNCH_AFFINE_INDUCTION, 0,
                                       1);
  }
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (!def) {
    return false;
  }
  uint32_t coordinate = 0;
  if (loom_launch_coordinate_leaf(def, &coordinate)) {
    return loom_launch_affine_add_term(out, LOOM_LAUNCH_AFFINE_COORDINATE,
                                       coordinate, 1);
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  loom_launch_affine_form_t left = {0}, right = {0};
  switch (def->kind) {
    case LOOM_OP_INDEX_CONSTANT:
      out->constant = loom_attr_as_i64(loom_index_constant_value(def));
      return true;
    case LOOM_OP_INDEX_CAST:
    case LOOM_OP_INDEX_ASSUME:
      return def->operand_count == 1 &&
             loom_launch_affine_form(module, body_block, loop_entry,
                                     operands[0], (uint8_t)(depth - 1), out);
    case LOOM_OP_INDEX_ADD:
    case LOOM_OP_INDEX_SUB: {
      if (def->operand_count != 2 ||
          !loom_launch_affine_form(module, body_block, loop_entry, operands[0],
                                   (uint8_t)(depth - 1), &left) ||
          !loom_launch_affine_form(module, body_block, loop_entry, operands[1],
                                   (uint8_t)(depth - 1), &right)) {
        return false;
      }
      const int64_t sign = def->kind == LOOM_OP_INDEX_ADD ? 1 : -1;
      const int64_t constant = left.constant + sign * right.constant;
      if ((constant - left.constant) != sign * right.constant) {
        return false;
      }
      *out = left;
      out->constant = constant;
      for (uint8_t i = 0; i < right.term_count; ++i) {
        if (!loom_launch_affine_add_term(out, right.terms[i].leaf,
                                         right.terms[i].id,
                                         sign * right.terms[i].coefficient)) {
          return false;
        }
      }
      return true;
    }
    case LOOM_OP_INDEX_MUL:
    case LOOM_OP_INDEX_SCALE: {
      // A product with a constant, or an index scaled by a constant stride.
      uint8_t constant_operand = 1, value_operand = 0;
      const loom_op_t* factor_def =
          loom_launch_defining_op(loom_module_value(module, operands[1]));
      bool constant = factor_def && loom_index_constant_isa(factor_def);
      if (!constant && def->kind == LOOM_OP_INDEX_MUL) {
        factor_def =
            loom_launch_defining_op(loom_module_value(module, operands[0]));
        constant = factor_def && loom_index_constant_isa(factor_def);
        constant_operand = 0;
        value_operand = 1;
      }
      if (def->operand_count != 2 || !constant ||
          !loom_launch_affine_form(module, body_block, loop_entry,
                                   operands[value_operand],
                                   (uint8_t)(depth - 1), out)) {
        return false;
      }
      return loom_launch_affine_scale(
          out, loom_attr_as_i64(loom_index_constant_value(factor_def)));
    }
    case LOOM_OP_INDEX_MADD: {
      // a * b + c with a constant b.
      const loom_op_t* factor_def =
          loom_launch_defining_op(loom_module_value(module, operands[1]));
      if (def->operand_count != 3 || !factor_def ||
          !loom_index_constant_isa(factor_def) ||
          !loom_launch_affine_form(module, body_block, loop_entry, operands[0],
                                   (uint8_t)(depth - 1), out) ||
          !loom_launch_affine_scale(
              out, loom_attr_as_i64(loom_index_constant_value(factor_def)))) {
        return false;
      }
      if (!loom_launch_affine_form(module, body_block, loop_entry, operands[2],
                                   (uint8_t)(depth - 1), &right)) {
        return false;
      }
      const int64_t constant = out->constant + right.constant;
      if ((constant - out->constant) != right.constant) {
        return false;
      }
      out->constant = constant;
      for (uint8_t i = 0; i < right.term_count; ++i) {
        if (!loom_launch_affine_add_term(out, right.terms[i].leaf,
                                         right.terms[i].id,
                                         right.terms[i].coefficient)) {
          return false;
        }
      }
      return true;
    }
    default:
      return false;
  }
}

// The linear forms of an access: its indices and its view's byte offset,
// over the kernel's arguments and launch coordinates. True when every one
// of them is linear.
static bool loom_launch_access_affine_forms(
    const loom_module_t* module, const loom_block_t* body_block,
    const loom_block_t* loop_entry, const loom_op_t* access,
    loom_launch_affine_form_t* out_offset,
    loom_launch_affine_form_t* out_indices, uint8_t* out_count) {
  const bool view_op = loom_view_load_isa(access) ||
                       loom_view_store_isa(access);
  const bool store_op = loom_view_store_isa(access) ||
                        loom_vector_store_isa(access);
  const loom_value_slice_t indices =
      view_op ? (store_op ? loom_view_store_indices(access)
                          : loom_view_load_indices(access))
              : (store_op ? loom_vector_store_indices(access)
                          : loom_vector_load_indices(access));
  if (indices.count > 4) {
    return false;
  }
  *out_count = (uint8_t)indices.count;
  for (iree_host_size_t i = 0; i < indices.count; ++i) {
    if (!loom_launch_affine_form(module, body_block, loop_entry,
                                 indices.values[i],
                                 LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH,
                                 &out_indices[i])) {
      return false;
    }
  }
  const loom_value_id_t view =
      view_op ? (store_op ? loom_view_store_view(access)
                          : loom_view_load_view(access))
              : (store_op ? loom_vector_store_view(access)
                          : loom_vector_load_view(access));
  const loom_op_t* view_def =
      loom_launch_defining_op(loom_module_value(module, view));
  if (view_def && loom_buffer_view_isa(view_def)) {
    return loom_launch_affine_form(
        module, body_block, loop_entry, loom_buffer_view_byte_offset(view_def),
        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, out_offset);
  }
  *out_offset = (loom_launch_affine_form_t){0};
  return true;
}

bool loom_launch_affine_forms_equal(const loom_kernel_launch_site_t* first,
                                    const loom_launch_affine_form_t* a,
                                    const loom_kernel_launch_site_t* second,
                                    const loom_launch_affine_form_t* b) {
  if (a->constant != b->constant || a->term_count != b->term_count) {
    return false;
  }
  for (uint8_t i = 0; i < a->term_count; ++i) {
    const loom_launch_affine_term_t* term = &a->terms[i];
    bool matched = false;
    for (uint8_t j = 0; j < b->term_count && !matched; ++j) {
      const loom_launch_affine_term_t* other = &b->terms[j];
      if (term->coefficient != other->coefficient ||
          term->leaf != other->leaf) {
        continue;
      }
      switch (term->leaf) {
        case LOOM_LAUNCH_AFFINE_COORDINATE:
          matched = term->id == other->id;
          break;
        case LOOM_LAUNCH_AFFINE_INDUCTION:
          matched = true;
          break;
        case LOOM_LAUNCH_AFFINE_ARGUMENT:
          matched = term->id < first->arguments.count &&
                    other->id < second->arguments.count &&
                    first->arguments.values[term->id] ==
                        second->arguments.values[other->id];
          break;
        default:
          break;
      }
    }
    if (!matched) {
      return false;
    }
  }
  return true;
}

// The bytes of a parameter that |view| reaches, relative to the parameter's
// byte origin: the constant byte offsets of the views on the way down to
// the parameter, and the static byte length of |view| itself. False when
// an offset varies, the length is dynamic, or the view leaves the
// parameter's projections.
static bool loom_launch_view_byte_range(const loom_module_t* module,
                                        loom_value_id_t view,
                                        int64_t* out_begin, int64_t* out_end) {
  int64_t begin = 0;
  const loom_type_t type = loom_module_value_type(module, view);
  uint64_t elements = 0;
  if (!loom_type_is_view(type) ||
      !loom_type_static_element_count(type, &elements) || elements == 0 ||
      elements > (uint64_t)INT64_MAX / 16) {
    return false;
  }
  const uint64_t bits =
      loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (bits == 0 || bits % 8 != 0) {
    return false;
  }
  uint8_t depth = LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH;
  while (depth-- != 0) {
    const loom_value_t* value = loom_module_value(module, view);
    if (!value) {
      return false;
    }
    if (loom_value_is_block_arg(value)) {
      *out_begin = begin;
      *out_end = begin + (int64_t)elements * (int64_t)(bits / 8);
      return true;
    }
    const loom_op_t* def = loom_launch_defining_op(value);
    if (!def) {
      return false;
    }
    switch (def->kind) {
      case LOOM_OP_BUFFER_VIEW: {
        const loom_op_t* offset = loom_launch_defining_op(loom_module_value(
            module, loom_buffer_view_byte_offset(def)));
        if (!offset || !loom_index_constant_isa(offset)) {
          return false;
        }
        begin += loom_attr_as_i64(loom_index_constant_value(offset));
        view = loom_buffer_view_buffer(def);
        break;
      }
      case LOOM_OP_BUFFER_ASSUME_MEMORY_SPACE:
        view = loom_buffer_assume_memory_space_buffer(def);
        break;
      case LOOM_OP_BUFFER_ASSUME_SAME_ROOT:
        view = loom_buffer_assume_same_root_buffer(def);
        break;
      case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
      case LOOM_OP_BUFFER_ASSUME_NOALIAS:
      case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
      case LOOM_OP_VIEW_DUPLICATE:
        view = loom_op_const_operands(def)[0];
        break;
      default:
        // A subview, a refinement or a bitcast re-based the view; the
        // length belongs to the accessed type, but its offset is not a
        // chain of constant byte displacements this walk follows.
        return false;
    }
  }
  return false;
}

// Widens a parameter's accessed range to cover [|begin|, |end|); a range
// that cannot be placed makes the parameter's range unknown.
static void loom_launch_record_parameter_interval(
    loom_kernel_body_summary_t* summary, uint16_t parameter, bool known,
    int64_t begin, int64_t end) {
  if (parameter >= summary->parameter_count ||
      summary->parameter_interval_known == NULL) {
    return;
  }
  if (!known) {
    summary->parameter_interval_known[parameter] = false;
    return;
  }
  if (!summary->parameter_interval_known[parameter]) {
    return;
  }
  // An empty hull has begin > end.
  int64_t* low = &summary->parameter_interval_begin[parameter];
  int64_t* high = &summary->parameter_interval_end[parameter];
  if (*low > *high) {
    *low = begin;
    *high = end;
    return;
  }
  *low = iree_min(*low, begin);
  *high = iree_max(*high, end);
}

// True when the accesses of two launches to one buffer cannot meet: both
// parameters' ranges are known, each argument's base in the buffer is a
// constant, and the ranges do not overlap.
static bool loom_launch_accesses_are_disjoint(
    const loom_value_fact_table_t* facts,
    const loom_kernel_launch_site_t* first, uint16_t first_parameter,
    const loom_kernel_launch_site_t* second, uint16_t second_parameter) {
  const loom_kernel_body_summary_t* a = &first->body;
  const loom_kernel_body_summary_t* b = &second->body;
  if (first_parameter >= a->parameter_count ||
      second_parameter >= b->parameter_count ||
      a->parameter_interval_known == NULL ||
      b->parameter_interval_known == NULL ||
      !a->parameter_interval_known[first_parameter] ||
      !b->parameter_interval_known[second_parameter]) {
    return false;
  }
  // The argument's own base in the buffer: zero for the buffer, the view's
  // exact displacement for a view of it.
  int64_t base[2] = {0, 0};
  const loom_value_id_t values[2] = {
      first->arguments.values[first_parameter],
      second->arguments.values[second_parameter]};
  for (int i = 0; i < 2; ++i) {
    const loom_value_facts_t value =
        loom_value_fact_table_lookup(facts, values[i]);
    loom_value_fact_view_reference_t view = {0};
    if (loom_value_facts_query_view_reference(&facts->context, value, &view)) {
      if (!loom_value_facts_is_exact(view.base_byte_offset)) {
        return false;
      }
      base[i] = view.base_byte_offset.range_lo;
    }
  }
  const int64_t a_begin =
      base[0] + a->parameter_interval_begin[first_parameter];
  const int64_t a_end = base[0] + a->parameter_interval_end[first_parameter];
  const int64_t b_begin =
      base[1] + b->parameter_interval_begin[second_parameter];
  const int64_t b_end = base[1] + b->parameter_interval_end[second_parameter];
  // An empty range touches nothing.
  return a_begin >= a_end || b_begin >= b_end || a_end <= b_begin ||
         b_end <= a_begin;
}

// Collects the entry arguments a load's placement depends on: through its
// indices and its view's byte offset, each block argument of the function
// body sets its bit.
static uint32_t loom_launch_load_argument_dependencies(
    const loom_module_t* module, const loom_block_t* body_block,
    const loom_op_t* load) {
  const loom_value_slice_t indices = loom_view_load_isa(load)
                                         ? loom_view_load_indices(load)
                                         : loom_vector_load_indices(load);
  uint32_t mask = 0;
  for (iree_host_size_t i = 0; i <= indices.count; ++i) {
    loom_value_id_t value = LOOM_VALUE_ID_INVALID;
    if (i < indices.count) {
      value = indices.values[i];
    } else {
      const loom_op_t* view_def = loom_launch_defining_op(loom_module_value(
          module, loom_view_load_isa(load) ? loom_view_load_view(load)
                                           : loom_vector_load_view(load)));
      if (!loom_buffer_view_isa(view_def)) {
        continue;
      }
      value = loom_buffer_view_byte_offset(view_def);
    }
    mask |= loom_launch_argument_dependencies(
        module, body_block, value, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
  }
  return mask;
}

// Splits |yielded|, the value a loop carries forward from |carry|, into the
// operands of the product it accumulates: a product added to the carried
// value, or a fused multiply-add whose addend is the carried value. A term
// that is a call's result names the call instead of operands.
static bool loom_launch_accumulated_product(
    const loom_module_t* module, loom_value_id_t carry, loom_value_id_t yielded,
    loom_value_id_t* out_left, loom_value_id_t* out_right,
    const loom_op_t** out_call) {
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, yielded));
  if (!def || def->region_count != 0 || def->operand_count == 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  if (loom_scalar_fmaf_isa(def) || loom_vector_dotf_isa(def) ||
      loom_vector_dot2f_isa(def)) {
    // A fused multiply-add, or a dot product accumulating into the carried
    // value, which is the addend in both.
    if (def->operand_count != 3 || operands[2] != carry) {
      return false;
    }
    *out_left = operands[0];
    *out_right = operands[1];
    return true;
  }
  const bool add = loom_scalar_addf_isa(def) || loom_scalar_addi_isa(def) ||
                   loom_vector_addf_isa(def) || loom_vector_addi_isa(def);
  if (!add || def->operand_count != 2) {
    return false;
  }
  const loom_value_id_t term =
      operands[0] == carry   ? operands[1]
      : operands[1] == carry ? operands[0]
                             : LOOM_VALUE_ID_INVALID;
  // An add that does not accumulate the carried value is not a contraction:
  // a loop may carry several values and update this one otherwise.
  if (term == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_op_t* product =
      loom_launch_defining_op(loom_module_value(module, term));
  if (product && loom_func_call_isa(product)) {
    *out_call = product;
    return true;
  }
  if (!product || product->operand_count != 2 ||
      !(loom_scalar_mulf_isa(product) || loom_scalar_muli_isa(product) ||
        loom_vector_mulf_isa(product) || loom_vector_muli_isa(product))) {
    return false;
  }
  *out_left = loom_op_const_operands(product)[0];
  *out_right = loom_op_const_operands(product)[1];
  return true;
}

// True when |view| roots at a private allocation that some load reads back.
static bool loom_launch_private_view_is_read_back(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t view) {
  uint16_t parameter = UINT16_MAX;
  bool internal = false;
  if (!loom_kernel_launch_graph_trace_view_root(module, body_block, view,
                                                &parameter, &internal, 0) ||
      !internal) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, view);
  for (uint32_t use_index = 0; definition && use_index < definition->use_count;
       ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(definition)[use_index]);
    if (user &&
        ((loom_view_load_isa(user) && loom_view_load_view(user) == view) ||
         (loom_vector_load_isa(user) &&
          loom_vector_load_view(user) == view))) {
      return true;
    }
  }
  return false;
}

// True when |value|, or a short chain of pure single-result ops from it, is
// the value a store writes to a kernel parameter. The epilogue between a
// contraction and its store is such a chain. A workgroup or subgroup
// reduction may stand on the way: the lanes then split the sequence, and
// the store, which may sit under a lane guard, writes the reduced value.
static bool loom_launch_reaches_parameter_store(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t value, uint8_t depth, bool* out_cooperative) {
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition) {
    return false;
  }
  for (uint32_t use_index = 0; use_index < definition->use_count; ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(definition)[use_index]);
    if (!user) {
      continue;
    }
    // A function returns what a kernel would store: a callee's contraction
    // ends at its return, and the caller places the result.
    if (loom_func_return_isa(user)) {
      return true;
    }
    const bool scalar_store = loom_view_store_isa(user) &&
                              loom_view_store_value(user) == value;
    const bool vector_store = loom_vector_store_isa(user) &&
                              loom_vector_store_value(user) == value;
    if (scalar_store || vector_store) {
      const loom_value_id_t view =
          scalar_store ? loom_view_store_view(user)
                       : loom_vector_store_view(user);
      uint16_t parameter = UINT16_MAX;
      if (loom_kernel_launch_graph_view_is_parameter(module, body_block, view,
                                                     &parameter)) {
        return true;
      }
      // A store into a private buffer the body reads back, as a reduction
      // staged through workgroup storage, keeps the value live.
      if (loom_launch_private_view_is_read_back(module, body_block, view)) {
        return true;
      }
      continue;
    }
    if (loom_kernel_workgroup_reduce_isa(user) ||
        loom_kernel_subgroup_reduce_isa(user)) {
      // The reduction of |value| is the result at the same position.
      const loom_value_id_t* reduced = loom_op_const_operands(user);
      for (uint16_t i = 0; i < user->operand_count; ++i) {
        if (reduced[i] != value || i >= user->result_count || depth == 0) {
          continue;
        }
        if (loom_launch_reaches_parameter_store(
                module, body_block, loom_op_const_results(user)[i],
                (uint8_t)(depth - 1), out_cooperative)) {
          *out_cooperative = true;
          return true;
        }
      }
      continue;
    }
    if (depth == 0 || user->region_count != 0 || user->result_count != 1 ||
        !iree_all_bits_set(loom_op_effective_traits(module, user),
                           LOOM_TRAIT_PURE)) {
      continue;
    }
    if (loom_launch_reaches_parameter_store(module, body_block,
                                            loom_op_const_results(user)[0],
                                            (uint8_t)(depth - 1),
                                            out_cooperative)) {
      return true;
    }
  }
  return false;
}

// True when the loaded value passes through the extraction of a packed field
// on its way to a product: a weight decoded where it is read.
static bool loom_launch_load_is_decoded(const loom_module_t* module,
                                        const loom_op_t* load,
                                        uint8_t depth) {
  if (load->result_count == 0) {
    return false;
  }
  const loom_value_t* result =
      loom_module_value(module, loom_op_const_results(load)[0]);
  if (!result) {
    return false;
  }
  for (uint32_t use_index = 0; use_index < result->use_count; ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(result)[use_index]);
    if (!user) {
      continue;
    }
    switch (user->kind) {
      case LOOM_OP_VECTOR_BITUNPACKU:
      case LOOM_OP_VECTOR_BITUNPACKS:
      case LOOM_OP_VECTOR_DECODE:
      case LOOM_OP_VECTOR_TABLE_LOOKUP:
      case LOOM_OP_SCALAR_BITFIELD_EXTRACTU:
      case LOOM_OP_SCALAR_BITFIELD_EXTRACTS:
        return true;
      default:
        break;
    }
    if (depth == 0 || user->region_count != 0 || user->result_count != 1 ||
        !iree_all_bits_set(loom_op_effective_traits(module, user),
                           LOOM_TRAIT_PURE)) {
      continue;
    }
    if (loom_launch_load_is_decoded(module, user, (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// The activation a dot callee consumes: the call's operand that descends
// from a load following the induction variable, the load the caller made
// for the iteration. Records that load.
static bool loom_launch_call_activation(loom_launch_summary_context_t* context,
                                        const loom_op_t* call,
                                        loom_value_id_t induction,
                                        loom_launch_contraction_load_t* out) {
  const loom_value_slice_t operands = loom_func_call_operands(call);
  for (iree_host_size_t j = 0; j < operands.count; ++j) {
    if (loom_launch_find_followed_load(context->module, context->body_block,
                                       operands.values[j], induction, 8,
                                       out)) {
      return true;
    }
  }
  return false;
}

// Recognizes a loop that contracts two loaded sequences: every value it
// carries forward accumulates the products of two loads that follow the
// induction variable, as a product added to it, a fused multiply-add or a
// dot product, and the loop's results reach stores, possibly reduced across
// the workgroup or a subgroup on the way. A load follows the induction
// through its indices or through the byte offset of the view it reads. One
// load may also follow a launch coordinate, which makes the sequence a
// weight row and the loop one row of a matrix-vector product; when the lanes
// split the sequence, the operand decoded from a packed field is the weight.
// A load from private staging does not count, so a kernel that stages a tile
// before contracting stays unrecognized.
static void loom_launch_recognize_loop_contraction(
    loom_launch_summary_context_t* context, const loom_op_t* loop_op,
    bool top_level) {
  const loom_module_t* module = context->module;
  const loom_block_t* body_block = context->body_block;
  loom_kernel_body_summary_t* summary = context->summary;
  if (summary->has_loop_contraction || !loom_scf_for_isa(loop_op)) {
    return;
  }
  const loom_region_t* body = loom_scf_for_body(loop_op);
  const loom_block_t* loop_entry =
      body ? loom_region_const_entry_block(body) : NULL;
  if (!loop_entry || body->block_count != 1 || loop_entry->arg_count < 2 ||
      loop_entry->op_count == 0) {
    return;
  }
  const loom_op_t* terminator = loom_block_const_last_op(loop_entry);
  if (!loom_scf_yield_isa(terminator)) {
    return;
  }
  const loom_value_slice_t yields = loom_scf_yield_values(terminator);
  const uint16_t carries = (uint16_t)(loop_entry->arg_count - 1);
  const loom_value_slice_t results = loom_scf_for_results(loop_op);
  if (yields.count != carries || results.count != carries) {
    return;
  }
  const loom_value_id_t induction = loop_entry->arg_ids[0];
  uint16_t activation = UINT16_MAX;
  uint16_t weights = UINT16_MAX;
  bool row_varying = false;
  bool cooperative = false;
  bool activation_lane_indexed = false;
  uint32_t activation_load_ordinal = 0;
  const loom_op_t* activation_load = NULL;
  const loom_op_t* weights_load = NULL;
  for (uint16_t i = 0; i < carries; ++i) {
    loom_value_id_t left = LOOM_VALUE_ID_INVALID;
    loom_value_id_t right = LOOM_VALUE_ID_INVALID;
    loom_launch_contraction_load_t first = {0}, second = {0};
    const loom_op_t* product_call = NULL;
    if (!loom_launch_accumulated_product(module, loop_entry->arg_ids[1 + i],
                                         yields.values[i], &left, &right,
                                         &product_call)) {
      return;
    }
    bool second_row = false;
    if (product_call != NULL) {
      // The term is a callee's dot: its decoded weights are read inside the
      // callee from a buffer the caller passes, and its activation is a
      // vector the caller loaded for the iteration. The weights follow the
      // induction through an index the caller advances, and follow a launch
      // coordinate when any operand the caller passes does.
      const loom_kernel_body_summary_t* callee = NULL;
      if (!loom_launch_call_callee(context, product_call, &callee) ||
          !callee->valid || callee->has_opaque_memory || callee->dots == 0 ||
          !loom_launch_call_activation(context, product_call, induction,
                                        &first)) {
        return;
      }
      const loom_value_slice_t call_operands =
          loom_func_call_operands(product_call);
      uint16_t weights = UINT16_MAX;
      bool placed = false;
      for (uint16_t j = 0; j < callee->parameter_count && !placed; ++j) {
        if (!callee->read_parameters[j] || j >= call_operands.count) {
          continue;
        }
        bool internal = false;
        placed = loom_kernel_launch_graph_trace_view_root(
            module, body_block, call_operands.values[j], &weights, &internal,
            0);
        placed = placed && (internal || weights < summary->parameter_count);
        if (placed && internal) {
          weights = UINT16_MAX;
        }
      }
      if (!placed) {
        return;
      }
      second.parameter = weights;
      for (iree_host_size_t j = 0; j < call_operands.count; ++j) {
        second_row |= loom_launch_follows_thread(
            module, call_operands.values[j],
            LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      }
    } else if (!loom_launch_find_followed_load(module, body_block, left,
                                               induction, 8, &first) ||
               !loom_launch_find_followed_load(module, body_block, right,
                                               induction, 8, &second)) {
      return;
    }
    const bool first_row =
        loom_launch_load_indices_follow(module, first.op, induction, true);
    if (product_call == NULL) {
      second_row =
          loom_launch_load_indices_follow(module, second.op, induction, true);
    }
    // The weights are the operand whose index follows a launch coordinate;
    // when neither does, the two sequences are a plain dot product and keep
    // their order. When both do, the lanes split one row's sequence between
    // them and the activation is strided by the lane as well, so the operand
    // decoded from a packed field is the weight. A callee's dot is the
    // decoded weight side.
    bool weights_second = product_call != NULL || !first_row || second_row;
    if (product_call == NULL && first_row && second_row) {
      const bool first_decoded = loom_launch_load_is_decoded(
          module, first.op, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      const bool second_decoded = loom_launch_load_is_decoded(
          module, second.op, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      if (first_decoded != second_decoded) {
        weights_second = second_decoded;
      }
    }
    const loom_launch_contraction_load_t* sequence =
        weights_second ? &first : &second;
    const loom_launch_contraction_load_t* rows =
        weights_second ? &second : &first;
    // Several carried values must contract the same activation; each may
    // read its own weight matrix, as a fused loop's accumulators do. The
    // weight parameter recorded is the first carry's.
    if (i == 0) {
      activation = sequence->parameter;
      weights = rows->parameter;
      row_varying = first_row || second_row;
      activation_load_ordinal =
          loom_launch_op_ordinal(loop_entry, sequence->op);
      activation_load = sequence->op;
      weights_load = rows->op;
    } else if (sequence->parameter != activation) {
      return;
    }
    if (i == 0) {
      activation_lane_indexed = loom_launch_load_indices_follow(
          module, sequence->op, induction, true);
      summary->contraction_activation_affine_known =
          loom_launch_access_affine_forms(
              module, body_block, loop_entry, sequence->op,
              &summary->contraction_activation_offset,
              summary->contraction_activation_indices,
              &summary->contraction_activation_index_count);
    }
    if (!loom_launch_reaches_parameter_store(module, body_block,
                                             results.values[i], 8,
                                             &cooperative)) {
      return;
    }
  }
  const loom_op_t* lower = loom_launch_defining_op(
      loom_module_value(module, loom_scf_for_lower_bound(loop_op)));
  const loom_op_t* upper = loom_launch_defining_op(
      loom_module_value(module, loom_scf_for_upper_bound(loop_op)));
  const loom_op_t* step = loom_launch_defining_op(
      loom_module_value(module, loom_scf_for_step(loop_op)));
  summary->contraction_count_known = false;
  if (lower && upper && step && loom_index_constant_isa(lower) &&
      loom_index_constant_isa(upper) && loom_index_constant_isa(step)) {
    const int64_t from = loom_attr_as_i64(loom_index_constant_value(lower));
    const int64_t to = loom_attr_as_i64(loom_index_constant_value(upper));
    const int64_t by = loom_attr_as_i64(loom_index_constant_value(step));
    if (by > 0 && to > from &&
        (uint64_t)(to - from) <= UINT64_MAX - (uint64_t)by) {
      summary->contraction_count_known = true;
      summary->contraction_count =
          ((uint64_t)(to - from) + (uint64_t)by - 1) / (uint64_t)by;
    }
  }
  const int64_t from =
      lower && loom_index_constant_isa(lower)
          ? loom_attr_as_i64(loom_index_constant_value(lower))
          : 0;
  const int64_t by = step && loom_index_constant_isa(step)
                         ? loom_attr_as_i64(loom_index_constant_value(step))
                         : 0;
  summary->has_loop_contraction = true;
  summary->contraction_row_varying = row_varying;
  summary->contraction_coordinate_args =
      weights_load != NULL
          ? loom_launch_load_argument_dependencies(module, body_block,
                                                   weights_load)
          : 0;
  summary->contraction_cooperative = cooperative;
  summary->contraction_activation_lane_indexed = activation_lane_indexed;
  summary->contraction_left_parameter = activation;
  summary->contraction_right_parameter = weights;
  // A loop inside another loop is still a contraction of the body, but the
  // fused-loop builder walks the body block to find it.
  summary->contraction_loop_ordinal =
      top_level ? loom_launch_op_ordinal(body_block, loop_op) : UINT32_MAX;
  summary->contraction_load_ordinal = activation_load_ordinal;
  summary->contraction_lower = summary->contraction_count_known ? from : 0;
  summary->contraction_step = summary->contraction_count_known ? by : 0;
  summary->contraction_carries = carries;
  const loom_type_t loaded =
      loom_module_value_type(module, loom_op_const_results(activation_load)[0]);
  uint32_t elements = 1;
  if (loom_type_is_vector(loaded)) {
    uint64_t count = 0;
    if (!loom_type_static_element_count(loaded, &count) ||
        count > UINT32_MAX) {
      elements = 0;
    } else {
      elements = (uint32_t)count;
    }
  }
  const uint32_t bits = (uint32_t)loom_scalar_type_bitwidth(
      loom_type_element_type(loaded));
  summary->contraction_activation_bytes =
      bits % 8 == 0 && elements <= UINT32_MAX / (bits / 8)
          ? elements * (bits / 8)
          : 0;
  // A loop body that is straight-line and free of effects beyond its loads.
  bool straight = true;
  loom_op_t* body_op = NULL;
  loom_block_for_each_op((loom_block_t*)loop_entry, body_op) {
    if (loom_scf_yield_isa(body_op)) {
      continue;
    }
    if (body_op->region_count != 0) {
      straight = false;
      break;
    }
    if (loom_view_load_isa(body_op) || loom_vector_load_isa(body_op)) {
      continue;
    }
    const loom_trait_flags_t traits =
        loom_op_effective_traits(module, body_op);
    if (iree_any_bit_set(traits,
                         LOOM_TRAIT_READS_MEMORY | LOOM_TRAIT_WRITES_MEMORY |
                             LOOM_TRAIT_UNKNOWN_EFFECTS |
                             LOOM_TRAIT_NON_DETERMINISTIC |
                             LOOM_TRAIT_MEMORY_FENCE | LOOM_TRAIT_CONVERGENT |
                             LOOM_TRAIT_OBSERVABLE_EFFECT)) {
      straight = false;
      break;
    }
  }
  summary->contraction_body_straight = straight;
}

// The position of |op| among the live operations of its block.
static uint32_t loom_launch_op_ordinal(const loom_block_t* block,
                                       const loom_op_t* op) {
  uint32_t ordinal = 0;
  loom_op_t* cursor = NULL;
  loom_block_for_each_op((loom_block_t*)block, cursor) {
    if (cursor == op) {
      break;
    }
    ++ordinal;
  }
  return ordinal;
}

// True when |value| descends, through the operations that extract a packed
// field from a word, from a load. |out_load| receives that load, and
// |out_packed| says whether a field extraction or a codebook lay on the way.
static bool loom_launch_decoded_load(const loom_module_t* module,
                                     loom_value_id_t value, uint8_t depth,
                                     loom_value_id_t* out_load,
                                     bool* out_packed) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  const loom_op_t* def =
      definition ? loom_launch_defining_op(definition) : NULL;
  if (!def) {
    return false;
  }
  if (loom_view_load_isa(def) || loom_vector_load_isa(def)) {
    *out_load = value;
    return true;
  }
  switch (def->kind) {
    case LOOM_OP_VECTOR_BITUNPACKU:
    case LOOM_OP_VECTOR_BITUNPACKS:
    case LOOM_OP_VECTOR_DECODE:
    case LOOM_OP_VECTOR_TABLE_LOOKUP:
    case LOOM_OP_SCALAR_BITFIELD_EXTRACTU:
    case LOOM_OP_SCALAR_BITFIELD_EXTRACTS:
      *out_packed = true;
      break;
    case LOOM_OP_VECTOR_EXTRACT:
    case LOOM_OP_VECTOR_SELECT:
    case LOOM_OP_SCALAR_BITCAST:
    case LOOM_OP_VECTOR_BITCAST:
    case LOOM_OP_SCALAR_ANDI:
    case LOOM_OP_SCALAR_ORI:
    case LOOM_OP_SCALAR_XORI:
    case LOOM_OP_SCALAR_SHLI:
    case LOOM_OP_SCALAR_SHRSI:
    case LOOM_OP_SCALAR_SHRUI:
    case LOOM_OP_SCALAR_TRUNCI:
    case LOOM_OP_VECTOR_TRUNCI:
    case LOOM_OP_SCALAR_EXTSI:
    case LOOM_OP_SCALAR_EXTUI:
    case LOOM_OP_VECTOR_EXTSI:
    case LOOM_OP_VECTOR_EXTUI:
      break;
    default:
      return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (loom_launch_decoded_load(module, operands[i], (uint8_t)(depth - 1),
                                 out_load, out_packed)) {
      return true;
    }
  }
  return false;
}

static bool loom_launch_is_float_typed(const loom_module_t* module,
                                       loom_value_id_t value) {
  return loom_scalar_type_is_float(
      loom_type_element_type(loom_module_value_type(module, value)));
}

// The bits of the entry arguments |value| descends from through pure
// operations.
static uint32_t loom_launch_argument_dependencies(
    const loom_module_t* module, const loom_block_t* body_block,
    loom_value_id_t value, uint8_t depth) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return 0;
  }
  uint16_t argument = UINT16_MAX;
  if (loom_kernel_launch_graph_value_in_block(body_block, value, &argument)) {
    return argument < 32 ? 1u << argument : 0;
  }
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (!def || def->region_count != 0 ||
      !iree_all_bits_set(loom_op_effective_traits(module, def),
                         LOOM_TRAIT_PURE)) {
    return 0;
  }
  uint32_t mask = 0;
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    mask |= loom_launch_argument_dependencies(module, body_block, operands[i],
                                              (uint8_t)(depth - 1));
  }
  return mask;
}

// True when |value| is, or descends through the operations that only move a
// value, from |ancestor|.
static bool loom_launch_descends_from(const loom_module_t* module,
                                      loom_value_id_t value,
                                      loom_value_id_t ancestor, uint8_t depth) {
  if (value == ancestor) {
    return true;
  }
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  const loom_op_t* def =
      definition ? loom_launch_defining_op(definition) : NULL;
  if (!def) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (loom_launch_descends_from(module, operands[i], ancestor,
                                  (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// A splat of a register value is not a constant; the value behind it
// decides.
static bool loom_launch_is_constant_value(const loom_op_t* def) {
  return def && (loom_scalar_constant_isa(def) ||
                 loom_vector_constantf_isa(def) ||
                 loom_vector_splati_isa(def));
}

// True when |value| is a load or a constant, each possibly through the
// conversions and splats that prepare a scale. Records a load.
static bool loom_launch_is_scale(const loom_module_t* module,
                                 loom_value_id_t value, uint8_t depth,
                                 bool* out_loaded) {
  *out_loaded = false;
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  const loom_op_t* def =
      definition ? loom_launch_defining_op(definition) : NULL;
  if (!def) {
    return false;
  }
  if (loom_view_load_isa(def) || loom_vector_load_isa(def)) {
    *out_loaded = true;
    return true;
  }
  if (loom_launch_is_constant_value(def)) {
    return true;
  }
  switch (def->kind) {
    case LOOM_OP_SCALAR_EXTF:
    case LOOM_OP_VECTOR_EXTF:
    case LOOM_OP_SCALAR_SITOFP:
    case LOOM_OP_SCALAR_UITOFP:
    case LOOM_OP_VECTOR_SITOFP:
    case LOOM_OP_VECTOR_UITOFP:
    case LOOM_OP_VECTOR_EXTRACT:
    case LOOM_OP_VECTOR_SPLAT:
    case LOOM_OP_VECTOR_SPLATF:
      break;
    default:
      return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    bool loaded = false;
    if (loom_launch_is_scale(module, operands[i], (uint8_t)(depth - 1),
                             &loaded)) {
      *out_loaded = loaded;
      return true;
    }
  }
  return false;
}

// How a value could serve as a scale: not at all, as a constant, or as a
// loaded value.
typedef enum loom_launch_scale_kind_e {
  LOOM_LAUNCH_SCALE_NONE = 0,
  LOOM_LAUNCH_SCALE_CONSTANT = 1,
  LOOM_LAUNCH_SCALE_LOADED = 2,
} loom_launch_scale_kind_t;

static loom_launch_scale_kind_t loom_launch_scale_kind(
    const loom_module_t* module, loom_value_id_t value) {
  bool loaded = false;
  if (!loom_launch_is_scale(module, value, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH,
                            &loaded)) {
    return LOOM_LAUNCH_SCALE_NONE;
  }
  return loaded ? LOOM_LAUNCH_SCALE_LOADED : LOOM_LAUNCH_SCALE_CONSTANT;
}

// Records one scale value, when it is one, as loaded or constant.
static void loom_launch_classify_scale(const loom_module_t* module,
                                       loom_value_id_t value, bool* out_loaded,
                                       bool* out_constant) {
  switch (loom_launch_scale_kind(module, value)) {
    case LOOM_LAUNCH_SCALE_CONSTANT:
      *out_constant = true;
      break;
    case LOOM_LAUNCH_SCALE_LOADED:
      *out_loaded = true;
      break;
    default:
      break;
  }
}

// Records the scale of |product|, which multiplies a dequantized or soon
// quantized value: a constant operand wins over a loaded one, since the
// value a scale multiplies may itself be loaded.
static void loom_launch_record_product_scale(const loom_module_t* module,
                                             const loom_op_t* product,
                                             bool* out_loaded,
                                             bool* out_constant) {
  loom_launch_scale_kind_t best = LOOM_LAUNCH_SCALE_NONE;
  for (uint16_t i = 0; i < product->operand_count; ++i) {
    const loom_launch_scale_kind_t kind = loom_launch_scale_kind(
        module, loom_op_const_operands(product)[i]);
    if (kind == LOOM_LAUNCH_SCALE_CONSTANT) {
      best = kind;
      break;
    }
    if (kind != LOOM_LAUNCH_SCALE_NONE) {
      best = kind;
    }
  }
  if (best == LOOM_LAUNCH_SCALE_CONSTANT) {
    *out_constant = true;
  } else if (best == LOOM_LAUNCH_SCALE_LOADED) {
    *out_loaded = true;
  }
}

// The conversions to float that end a dequantization pipeline.
static bool loom_launch_is_integer_to_float(const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_SCALAR_SITOFP:
    case LOOM_OP_SCALAR_UITOFP:
    case LOOM_OP_VECTOR_SITOFP:
    case LOOM_OP_VECTOR_UITOFP:
      return true;
    default:
      return false;
  }
}

static loom_value_id_t loom_launch_lane_source(const loom_module_t* module,
                                               loom_value_id_t value);

// Follows a decoded value through the operations that only move it to the
// multiplies that consume it, and records their scales. A multiply whose
// every operand descends from the value has no scale to record.
static void loom_launch_record_scale_uses(const loom_module_t* module,
                                          loom_value_id_t decoded,
                                          uint8_t depth,
                                          loom_kernel_body_summary_t* summary) {
  if (depth == 0) {
    return;
  }
  const loom_value_t* result = loom_module_value(module, decoded);
  if (!result) {
    return;
  }
  for (uint32_t use_index = 0; use_index < result->use_count; ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(result)[use_index]);
    if (!user || user->result_count == 0 || user->operand_count == 0) {
      continue;
    }
    // A converted lane that becomes a term of a dot carries its scale at the
    // dot's end: a product with a lane of another vector, or a fused
    // multiply-add taking it as a factor, passes the walk on.
    if (loom_scalar_mulf_isa(user) && user->operand_count == 2 &&
        loom_launch_lane_source(module, loom_op_const_operands(user)[0]) !=
            LOOM_VALUE_ID_INVALID &&
        loom_launch_lane_source(module, loom_op_const_operands(user)[1]) !=
            LOOM_VALUE_ID_INVALID) {
      loom_launch_record_scale_uses(
          module, loom_op_const_results(user)[0], (uint8_t)(depth - 1),
          summary);
      continue;
    }
    if (loom_scalar_fmaf_isa(user) && user->operand_count == 3 &&
        loom_op_const_operands(user)[2] != decoded) {
      loom_launch_record_scale_uses(
          module, loom_op_const_results(user)[0], (uint8_t)(depth - 1),
          summary);
      continue;
    }
    if (user->operand_count == 2 &&
        (loom_scalar_mulf_isa(user) || loom_vector_mulf_isa(user))) {
      const loom_value_id_t* operands = loom_op_const_operands(user);
      bool every_operand_decoded = true;
      for (uint16_t i = 0; i < 2; ++i) {
        every_operand_decoded &= loom_launch_descends_from(
            module, operands[i], decoded, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      }
      if (every_operand_decoded) {
        continue;
      }
      loom_launch_record_product_scale(module, user,
                                       &summary->dequant_scale_loaded,
                                       &summary->dequant_scale_constant);
      continue;
    }
    switch (user->kind) {
      case LOOM_OP_VECTOR_EXTRACT:
      case LOOM_OP_VECTOR_SELECT:
      case LOOM_OP_VECTOR_SPLAT:
      case LOOM_OP_VECTOR_SPLATF:
      case LOOM_OP_SCALAR_BITCAST:
      case LOOM_OP_VECTOR_BITCAST:
        loom_launch_record_scale_uses(
            module, loom_op_const_results(user)[0], (uint8_t)(depth - 1),
            summary);
        break;
      default:
        break;
    }
  }
}

// Recognizes a dequantization pipeline at |op|: a value loaded in a packed
// or integer representation, converted to float, and scaled. Three forms
// end one: an integer-to-float conversion of a loaded value, a float
// widening of a codebook lookup, and a decode whose result is already
// float with its scale as an auxiliary operand.
static void loom_launch_recognize_dequantization(
    const loom_module_t* module, const loom_op_t* op, bool in_loop,
    loom_kernel_body_summary_t* summary) {
  if (op->result_count == 0 || op->operand_count == 0) {
    return;
  }
  const loom_value_id_t decoded = loom_op_const_results(op)[0];
  loom_value_id_t load = LOOM_VALUE_ID_INVALID;
  bool packed = false;
  if (loom_launch_is_integer_to_float(op) || op->kind == LOOM_OP_SCALAR_EXTF ||
      op->kind == LOOM_OP_VECTOR_EXTF ||
      op->kind == LOOM_OP_VECTOR_TABLE_LOOKUP) {
    // A float widening only dequantizes what a codebook or a packed field
    // produced; an f16 activation widened to f32 is a precision conversion.
    const bool widening = op->kind == LOOM_OP_SCALAR_EXTF ||
                          op->kind == LOOM_OP_VECTOR_EXTF;
    const loom_value_id_t source =
        op->kind == LOOM_OP_VECTOR_TABLE_LOOKUP
            ? loom_vector_table_lookup_indices(op)
            : loom_op_const_operands(op)[0];
    if (!loom_launch_decoded_load(module, source,
                                  LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, &load,
                                  &packed) ||
        (widening && !packed)) {
      return;
    }
  } else if (op->kind == LOOM_OP_VECTOR_DECODE) {
    if (!loom_launch_is_float_typed(module, decoded) ||
        !loom_launch_decoded_load(module, loom_vector_decode_payload(op),
                                  LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, &load,
                                  &packed)) {
      return;
    }
  } else {
    return;
  }
  ++summary->dequant_pipelines;
  summary->dequant_in_loop |= in_loop;
  if (op->kind == LOOM_OP_VECTOR_DECODE) {
    // The schema's scale and zero point stay visible as auxiliary operands.
    const loom_value_slice_t auxiliary = loom_vector_decode_auxiliary(op);
    for (uint16_t i = 0; i < auxiliary.count; ++i) {
      loom_launch_classify_scale(module, auxiliary.values[i],
                                 &summary->dequant_scale_loaded,
                                 &summary->dequant_scale_constant);
    }
    return;
  }
  if (op->kind == LOOM_OP_VECTOR_TABLE_LOOKUP) {
    return;
  }
  loom_launch_record_scale_uses(module, decoded,
                                LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, summary);
}

// True for a float rounding or clamping operation, setting which.
static bool loom_launch_is_round_or_clamp(const loom_op_t* op, bool* rounds,
                                          bool* clamps) {
  switch (op->kind) {
    case LOOM_OP_SCALAR_ROUNDF:
    case LOOM_OP_SCALAR_ROUNDEVENF:
    case LOOM_OP_SCALAR_TRUNCF:
    case LOOM_OP_SCALAR_CEILF:
    case LOOM_OP_SCALAR_FLOORF:
    case LOOM_OP_VECTOR_ROUNDF:
    case LOOM_OP_VECTOR_ROUNDEVENF:
    case LOOM_OP_VECTOR_TRUNCF:
      *rounds = true;
      return true;
    case LOOM_OP_SCALAR_CLAMPF:
    case LOOM_OP_VECTOR_CLAMPF:
    case LOOM_OP_SCALAR_MINNUMF:
    case LOOM_OP_SCALAR_MAXNUMF:
    case LOOM_OP_VECTOR_MINNUMF:
    case LOOM_OP_VECTOR_MAXNUMF:
    case LOOM_OP_SCALAR_MINIMUMF:
    case LOOM_OP_SCALAR_MAXIMUMF:
    case LOOM_OP_VECTOR_MINIMUMF:
    case LOOM_OP_VECTOR_MAXIMUMF:
      *clamps = true;
      return true;
    default:
      return false;
  }
}

// True for an operation between the conversion and the store that clamps
// the integer against a constant bound.
static bool loom_launch_is_integer_clamp(const loom_module_t* module,
                                         const loom_op_t* op) {
  if (op->kind != LOOM_OP_SCALAR_MINSI && op->kind != LOOM_OP_SCALAR_MAXSI &&
      op->kind != LOOM_OP_VECTOR_MINSI && op->kind != LOOM_OP_VECTOR_MAXSI) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  bool constant = false;
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_t* bound = loom_module_value(module, operands[i]);
    constant |= loom_launch_is_constant_value(
        bound ? loom_launch_defining_op(bound) : NULL);
  }
  return constant;
}

// Walks |value| back from a store through the operations that narrow, pack
// and clamp an integer, as far as the conversion that produced it: a
// float-to-integer conversion, or an encode or table quantization of a
// float value. Records a clamp and the packing on the way.
static const loom_op_t* loom_launch_quantizing_conversion(
    const loom_module_t* module, loom_value_id_t value, uint8_t depth,
    bool* out_clamps, bool* out_packs) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return NULL;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  const loom_op_t* def =
      definition ? loom_launch_defining_op(definition) : NULL;
  if (!def || def->operand_count == 0) {
    return NULL;
  }
  switch (def->kind) {
    case LOOM_OP_SCALAR_FPTOSI:
    case LOOM_OP_SCALAR_FPTOUI:
    case LOOM_OP_VECTOR_FPTOSI:
    case LOOM_OP_VECTOR_FPTOUI:
      return def;
    case LOOM_OP_VECTOR_ENCODE:
    case LOOM_OP_VECTOR_TABLE_QUANTIZE:
      if (loom_launch_is_float_typed(module, loom_op_const_operands(def)[0])) {
        *out_packs = true;
        return def;
      }
      *out_packs = true;
      break;
    case LOOM_OP_SCALAR_SHLI:
    case LOOM_OP_SCALAR_SHRSI:
    case LOOM_OP_SCALAR_SHRUI:
    case LOOM_OP_SCALAR_ORI:
    case LOOM_OP_SCALAR_ANDI:
    case LOOM_OP_VECTOR_SHLI:
    case LOOM_OP_VECTOR_ORI:
    case LOOM_OP_VECTOR_ANDI:
    case LOOM_OP_VECTOR_INSERT:
    case LOOM_OP_VECTOR_CONCAT:
    case LOOM_OP_VECTOR_BITPACK:
    case LOOM_OP_SCALAR_TRUNCI:
    case LOOM_OP_VECTOR_TRUNCI:
      *out_packs = true;
      break;
    case LOOM_OP_SCALAR_EXTSI:
    case LOOM_OP_SCALAR_EXTUI:
    case LOOM_OP_VECTOR_EXTSI:
    case LOOM_OP_VECTOR_EXTUI:
    case LOOM_OP_SCALAR_BITCAST:
    case LOOM_OP_VECTOR_BITCAST:
      break;
    case LOOM_OP_SCALAR_MINSI:
    case LOOM_OP_SCALAR_MAXSI:
    case LOOM_OP_VECTOR_MINSI:
    case LOOM_OP_VECTOR_MAXSI:
      if (!loom_launch_is_integer_clamp(module, def)) {
        return NULL;
      }
      *out_clamps = true;
      break;
    default:
      return NULL;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    const loom_op_t* conversion = loom_launch_quantizing_conversion(
        module, operands[i], (uint8_t)(depth - 1), out_clamps, out_packs);
    if (conversion != NULL) {
      return conversion;
    }
  }
  return NULL;
}

// Recognizes a quantization pipeline at |op|, a store to a parameter of a
// value narrowed from float: the scale the float value carried before a
// rounding, a clamp and the narrowing. An encode carries its scale as an
// auxiliary operand; a conversion with no scale behind it is plain.
static void loom_launch_recognize_quantization(
    const loom_module_t* module, const loom_op_t* op,
    loom_kernel_body_summary_t* summary) {
  const loom_value_id_t stored = loom_view_store_isa(op)
                                     ? loom_view_store_value(op)
                                     : loom_vector_store_value(op);
  bool clamps = false, packs = false;
  const loom_op_t* conversion = loom_launch_quantizing_conversion(
      module, stored, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, &clamps, &packs);
  if (conversion == NULL) {
    return;
  }
  const bool encodes = conversion->kind == LOOM_OP_VECTOR_ENCODE ||
                       conversion->kind == LOOM_OP_VECTOR_TABLE_QUANTIZE;
  // Rounding and clamping precede the narrowing on the float side; the
  // scale lies behind them.
  const loom_op_t* scaled = NULL;
  loom_value_id_t value = loom_op_const_operands(conversion)[0];
  for (uint8_t steps = 0; steps < 4; ++steps) {
    scaled = loom_launch_defining_op(loom_module_value(module, value));
    if (scaled == NULL || scaled->operand_count == 0) {
      return;
    }
    bool rounds = false;
    if (!loom_launch_is_round_or_clamp(scaled, &rounds, &clamps)) {
      break;
    }
    summary->quant_rounds |= rounds;
    value = loom_op_const_operands(scaled)[0];
  }
  bool loaded = false, constant = false;
  if (scaled->operand_count == 2 &&
      (loom_scalar_mulf_isa(scaled) || loom_vector_mulf_isa(scaled))) {
    loom_launch_record_product_scale(module, scaled, &loaded, &constant);
  } else if (encodes && conversion->operand_count > 2) {
    // The encode's scale and amax stay visible as auxiliary operands,
    // behind its source and its schema.
    for (uint16_t i = 2; i < conversion->operand_count; ++i) {
      loom_launch_classify_scale(module, loom_op_const_operands(conversion)[i],
                                 &loaded, &constant);
      if (loaded || constant) {
        break;
      }
    }
    constant = !loaded;
  } else {
    // A narrowing without a scale is a plain conversion.
    return;
  }
  ++summary->quant_pipelines;
  summary->quant_clamps |= clamps;
  summary->quant_packs |= packs;
  summary->quant_scale_loaded |= loaded;
  summary->quant_scale_constant |= constant;
}

static bool loom_kernel_launch_graph_op_is_atomic(const loom_op_t* op) {
  return op->kind == LOOM_OP_VIEW_ATOMIC_REDUCE ||
         op->kind == LOOM_OP_VIEW_ATOMIC_RMW ||
         op->kind == LOOM_OP_VIEW_ATOMIC_CMPXCHG ||
         op->kind == LOOM_OP_VIEW_ATOMIC_LOAD ||
         op->kind == LOOM_OP_VIEW_ATOMIC_STORE ||
         op->kind == LOOM_OP_VECTOR_ATOMIC_REDUCE ||
         op->kind == LOOM_OP_VECTOR_ATOMIC_REDUCE_MASK ||
         op->kind == LOOM_OP_VECTOR_ATOMIC_RMW ||
         op->kind == LOOM_OP_VECTOR_ATOMIC_RMW_MASK ||
         op->kind == LOOM_OP_VECTOR_ATOMIC_CMPXCHG;
}

static bool loom_kernel_launch_graph_op_is_async(const loom_op_t* op) {
  return op->kind == LOOM_OP_KERNEL_ASYNC_COPY ||
         op->kind == LOOM_OP_KERNEL_ASYNC_COPY_MASK ||
         op->kind == LOOM_OP_KERNEL_ASYNC_GATHER ||
         op->kind == LOOM_OP_KERNEL_ASYNC_GATHER_MASK ||
         op->kind == LOOM_OP_KERNEL_ASYNC_GROUP ||
         op->kind == LOOM_OP_KERNEL_ASYNC_WAIT ||
         op->kind == LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR ||
         op->kind == LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS ||
         op->kind == LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS ||
         op->kind == LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER ||
         op->kind == LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK;
}

static bool loom_kernel_launch_graph_op_is_collective(const loom_op_t* op) {
  return loom_kernel_subgroup_shuffle_isa(op) ||
         loom_kernel_subgroup_broadcast_isa(op) ||
         loom_kernel_subgroup_broadcast_first_isa(op) ||
         loom_kernel_subgroup_match_any_isa(op) ||
         loom_kernel_subgroup_match_all_isa(op) ||
         loom_kernel_subgroup_active_mask_isa(op) ||
         loom_kernel_subgroup_count_isa(op) ||
         loom_kernel_workgroup_reduce_isa(op) ||
         loom_kernel_workgroup_scan_isa(op) ||
         loom_kernel_workgroup_vote_any_isa(op) ||
         loom_kernel_workgroup_vote_all_isa(op) ||
         loom_kernel_workgroup_vote_count_isa(op) ||
         loom_kernel_subgroup_reduce_isa(op) ||
         loom_kernel_subgroup_scan_isa(op) ||
         loom_kernel_subgroup_vote_any_isa(op) ||
         loom_kernel_subgroup_vote_all_isa(op) ||
         loom_kernel_subgroup_vote_ballot_isa(op);
}

static bool loom_launch_is_reduction(const loom_op_t* op) {
  return loom_kernel_subgroup_reduce_isa(op) ||
         loom_kernel_workgroup_reduce_isa(op) || loom_vector_reduce_isa(op);
}

// Recognize direct value dependencies through at most two arithmetic
// epilogue operations. Either operand may carry a reduction. A coincident
// exponential or inverse square root elsewhere in a kernel is insufficient.
static bool loom_launch_has_input(const loom_module_t* module,
                                  const loom_op_t* op, bool reduction,
                                  unsigned depth) {
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t id = loom_op_const_operands(op)[i];
    if (id == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    const loom_op_t* def =
        loom_launch_defining_op(loom_module_value(module, id));
    if (!def) {
      continue;
    }
    if (reduction ? loom_launch_is_reduction(def)
                  : (loom_scalar_expf_isa(def) || loom_scalar_exp2f_isa(def) ||
                     loom_vector_expf_isa(def) || loom_vector_exp2f_isa(def))) {
      return true;
    }
    if (depth && loom_launch_op_is_normalization_chain(def) &&
        loom_launch_has_input(module, def, reduction, depth - 1)) {
      return true;
    }
  }
  return false;
}

// Require the formal itself, or a dense zero-offset projection of the
// formal buffer. Root equality alone cannot prove element correspondence.
static bool loom_launch_is_local_x_lane(const loom_op_t* op) {
  return op != NULL && loom_kernel_workitem_id_isa(op) &&
         loom_kernel_workitem_id_dimension(op) == LOOM_KERNEL_DIMENSION_X;
}

// Yields the entry argument behind |value| when only assumptions stand
// between them: a projection of a formal buffer may carry assertions about
// its alignment, aliasing or memory space, and a formal view may carry a
// duplicate or an alignment assertion. Each names the same buffer or view,
// so it addresses the same elements. Anything else leaves the proof.
static bool loom_launch_assumed_argument(const loom_module_t* module,
                                         const loom_block_t* entry,
                                         loom_value_id_t value,
                                         uint16_t* out_argument_index) {
  for (uint8_t depth = 0; depth < LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH;
       ++depth) {
    if (loom_kernel_launch_graph_value_in_block(entry, value,
                                                out_argument_index)) {
      return true;
    }
    const loom_value_t* definition = loom_module_value(module, value);
    if (!definition || loom_value_is_block_arg(definition)) {
      return false;
    }
    const loom_op_t* op = loom_launch_defining_op(definition);
    if (!op || op->region_count != 0) {
      return false;
    }
    switch (op->kind) {
      case LOOM_OP_BUFFER_ASSUME_MEMORY_SPACE:
        value = loom_buffer_assume_memory_space_buffer(op);
        break;
      case LOOM_OP_BUFFER_ASSUME_SAME_ROOT:
        value = loom_buffer_assume_same_root_buffer(op);
        break;
      case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
      case LOOM_OP_BUFFER_ASSUME_NOALIAS:
      case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
      case LOOM_OP_VIEW_DUPLICATE: {
        const loom_value_id_t* operands = loom_op_const_operands(op);
        const loom_value_id_t* results = loom_op_const_results(op);
        bool found = false;
        if (op->result_count == op->operand_count) {
          for (uint16_t i = 0; i < op->result_count; ++i) {
            if (results[i] == value) {
              value = operands[i];
              found = true;
              break;
            }
          }
        }
        if (!found) {
          return false;
        }
        break;
      }
      default:
        return false;
    }
  }
  return false;
}

// Classifies a lane permutation of a local-x access index: (C) - lane for a
// reversal or lane xor (C) with C a non-negative constant. Whether C makes
// the expression a permutation of the launch width is checked where the
// width is known.
static loom_kernel_lane_permute_t loom_launch_lane_permute(
    const loom_module_t* module, const loom_op_t* index,
    uint32_t* out_offset) {
  *out_offset = 0;
  if (index == NULL) {
    return LOOM_KERNEL_LANE_PERMUTE_NONE;
  }
  const loom_op_t* lhs = NULL;
  const loom_op_t* rhs = NULL;
  loom_kernel_lane_permute_t permute = LOOM_KERNEL_LANE_PERMUTE_NONE;
  if (loom_index_sub_isa(index) &&
      loom_launch_is_local_x_lane(loom_launch_defining_op(loom_module_value(
          module, loom_index_sub_rhs(index))))) {
    lhs = loom_launch_defining_op(
        loom_module_value(module, loom_index_sub_lhs(index)));
    permute = LOOM_KERNEL_LANE_PERMUTE_REVERSE;
  } else if (loom_index_xori_isa(index)) {
    permute = LOOM_KERNEL_LANE_PERMUTE_XOR;
    if (loom_launch_is_local_x_lane(loom_launch_defining_op(
            loom_module_value(module, loom_index_xori_lhs(index))))) {
      rhs = loom_launch_defining_op(
          loom_module_value(module, loom_index_xori_rhs(index)));
    } else if (loom_launch_is_local_x_lane(loom_launch_defining_op(
                   loom_module_value(module, loom_index_xori_rhs(index))))) {
      lhs = loom_launch_defining_op(
          loom_module_value(module, loom_index_xori_lhs(index)));
    } else {
      return LOOM_KERNEL_LANE_PERMUTE_NONE;
    }
  } else {
    return LOOM_KERNEL_LANE_PERMUTE_NONE;
  }
  const loom_op_t* constant = lhs != NULL ? lhs : rhs;
  if (constant == NULL || !loom_index_constant_isa(constant)) {
    return LOOM_KERNEL_LANE_PERMUTE_NONE;
  }
  const loom_attribute_t value = loom_index_constant_value(constant);
  if (value.kind != LOOM_ATTR_I64 || loom_attr_as_i64(value) < 0 ||
      loom_attr_as_i64(value) > UINT32_MAX) {
    return LOOM_KERNEL_LANE_PERMUTE_NONE;
  }
  *out_offset = (uint32_t)loom_attr_as_i64(value);
  return permute;
}

// Yields an exclusive upper bound of |value| when the value is a function of
// the local-x lane alone and of non-negative constants, and the bound holds
// for every lane whatever the launch width. A lane id on its own has no
// bound. A kernel argument, a loaded value or any other operation leaves the
// proof, as does a negative constant: the remainder op is defined for
// non-negative values only.
static bool loom_launch_lane_index_bound(const loom_module_t* module,
                                         loom_value_id_t value, uint8_t depth,
                                         uint64_t* out_bound) {
  if (depth == 0) {
    return false;
  }
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition || loom_value_is_block_arg(definition)) {
    return false;
  }
  const loom_op_t* def = loom_launch_defining_op(definition);
  if (!def) {
    return false;
  }
  if (loom_kernel_workitem_id_isa(def)) {
    *out_bound = UINT64_MAX;
    return loom_kernel_workitem_id_dimension(def) == LOOM_KERNEL_DIMENSION_X;
  }
  if (loom_index_constant_isa(def)) {
    const int64_t constant = loom_attr_as_i64(loom_index_constant_value(def));
    if (constant < 0) {
      return false;
    }
    *out_bound = (uint64_t)constant + 1;
    return true;
  }
  const uint8_t inner = (uint8_t)(depth - 1);
  if (loom_index_rem_isa(def)) {
    const loom_op_t* divisor = loom_launch_defining_op(loom_module_value(
        module, loom_index_rem_rhs(def)));
    if (!divisor || !loom_index_constant_isa(divisor)) {
      return false;
    }
    const int64_t count = loom_attr_as_i64(loom_index_constant_value(divisor));
    uint64_t lhs = 0;
    if (count <= 0 ||
        !loom_launch_lane_index_bound(module, loom_index_rem_lhs(def), inner,
                                      &lhs)) {
      return false;
    }
    *out_bound = (uint64_t)count;
    return true;
  }
  if (loom_index_min_isa(def)) {
    uint64_t lhs = 0, rhs = 0;
    if (!loom_launch_lane_index_bound(module, loom_index_min_lhs(def), inner,
                                      &lhs) ||
        !loom_launch_lane_index_bound(module, loom_index_min_rhs(def), inner,
                                      &rhs)) {
      return false;
    }
    *out_bound = iree_min(lhs, rhs);
    return true;
  }
  return false;
}

loom_kernel_lane_access_t loom_kernel_launch_lane_access(
    const loom_module_t* module, const loom_block_t* entry, const loom_op_t* op,
    bool store) {
  loom_kernel_lane_access_t access = {0};
  const bool vector_store = store && loom_vector_store_isa(op);
  const bool vector_load = !store && loom_vector_load_isa(op);
  const bool vector = vector_store || vector_load;
  loom_value_id_t view = LOOM_VALUE_ID_INVALID;
  loom_value_slice_t indices = {0};
  loom_attribute_t static_indices = {0};
  uint8_t memory_flags = 0;
  if (store) {
    if (loom_view_store_isa(op)) {
      view = loom_view_store_view(op);
      indices = loom_view_store_indices(op);
      static_indices = loom_view_store_static_indices(op);
      memory_flags = loom_view_store_memory_flags(op);
    } else if (vector_store) {
      view = loom_vector_store_view(op);
      indices = loom_vector_store_indices(op);
      static_indices = loom_vector_store_static_indices(op);
      memory_flags = loom_vector_store_memory_flags(op);
    } else {
      return access;
    }
  } else if (loom_view_load_isa(op)) {
    view = loom_view_load_view(op);
    indices = loom_view_load_indices(op);
    static_indices = loom_view_load_static_indices(op);
    memory_flags = loom_view_load_memory_flags(op);
  } else if (vector_load) {
    view = loom_vector_load_view(op);
    indices = loom_vector_load_indices(op);
    static_indices = loom_vector_load_static_indices(op);
    memory_flags = loom_vector_load_memory_flags(op);
  } else {
    return access;
  }
  const loom_type_t type = loom_module_value_type(module, view);
  if (!loom_type_is_view(type) || loom_type_rank(type) == 0 ||
      loom_type_has_encoding(type) || loom_type_has_reference_element(type) ||
      loom_scalar_type_bitwidth(loom_type_element_type(type)) < 8 ||
      memory_flags) {
    return access;
  }
  if (!vector && loom_type_rank(type) != 1) {
    return access;
  }
  loom_value_id_t argument = view;
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, view));
  if (def && loom_buffer_view_isa(def)) {
    const loom_op_t* offset = loom_launch_defining_op(
        loom_module_value(module, loom_buffer_view_byte_offset(def)));
    if (!offset || !loom_index_constant_isa(offset) ||
        loom_attr_as_i64(loom_index_constant_value(offset)) != 0) {
      return access;
    }
    argument = loom_buffer_view_buffer(def);
  }
  if (!loom_launch_assumed_argument(module, entry, argument,
                                    &access.parameter)) {
    return access;
  }
  access.element = loom_type_element_type(type);
  access.view_hash = loom_type_hash(type);
  if (!vector) {
    access.element_count = 1;
    access.access_hash =
        loom_type_hash(loom_type_scalar(access.element));
    if (indices.count == 0 && static_indices.i64_array &&
        static_indices.i64_array[0] == 0) {
      access.index = LOOM_KERNEL_LANE_INDEX_ZERO;
    } else if (indices.count == 1) {
      const loom_op_t* id =
          loom_launch_defining_op(loom_module_value(module, indices.values[0]));
      if (id && loom_kernel_workitem_dispatch_id_isa(id) &&
          loom_kernel_workitem_dispatch_id_dimension(id) ==
              LOOM_KERNEL_DIMENSION_X) {
        access.index = LOOM_KERNEL_LANE_INDEX_GLOBAL_X;
      }
      if (id && loom_kernel_workitem_id_isa(id) &&
          loom_kernel_workitem_id_dimension(id) == LOOM_KERNEL_DIMENSION_X) {
        access.index = LOOM_KERNEL_LANE_INDEX_LOCAL_X;
      } else {
        access.permute =
            loom_launch_lane_permute(module, id, &access.permute_offset);
        if (access.permute != LOOM_KERNEL_LANE_PERMUTE_NONE) {
          access.index = LOOM_KERNEL_LANE_INDEX_LOCAL_X;
        } else {
          // Any other index that is a function of the lane alone and stays
          // below a known bound gathers from a lane of the same workgroup.
          uint64_t bound = 0;
          if (loom_launch_lane_index_bound(module, indices.values[0],
                                           LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH,
                                           &bound) &&
              bound != UINT64_MAX && bound <= UINT32_MAX) {
            access.index = LOOM_KERNEL_LANE_INDEX_LOCAL_X;
            access.permute = LOOM_KERNEL_LANE_PERMUTE_INDEX;
            access.permute_offset = (uint32_t)bound;
          }
        }
      }
    }
    return access;
  }

  const loom_value_id_t access_value =
      vector_store ? loom_vector_store_value(op)
                   : loom_vector_load_result(op);
  const loom_type_t access_type =
      loom_module_value_type(module, access_value);
  if (!loom_type_is_vector(access_type) ||
      loom_type_has_encoding(access_type)) {
    return access;
  }
  const uint8_t view_rank = loom_type_rank(type);
  const uint8_t vector_rank = loom_type_rank(access_type);
  if (vector_rank == 0 || vector_rank > view_rank ||
      static_indices.kind != LOOM_ATTR_I64_ARRAY ||
      static_indices.count != view_rank || !static_indices.i64_array) {
    return access;
  }
  uint64_t element_count = 0;
  if (!loom_type_static_element_count(access_type, &element_count) ||
      element_count == 0 || element_count > UINT32_MAX) {
    return access;
  }
  const uint8_t leading_axes = (uint8_t)(view_rank - vector_rank);
  uint16_t dynamic_ordinal = 0;
  bool has_lane = false;
  loom_kernel_lane_index_t lane = LOOM_KERNEL_LANE_INDEX_UNKNOWN;
  for (uint8_t axis = 0; axis < view_rank; ++axis) {
    const int64_t literal = static_indices.i64_array[axis];
    if (literal != INT64_MIN) {
      if (literal != 0) {
        return access;
      }
      continue;
    }
    if (dynamic_ordinal >= indices.count) {
      return access;
    }
    const loom_value_id_t index_id = indices.values[dynamic_ordinal++];
    const loom_op_t* index_op =
        loom_launch_defining_op(loom_module_value(module, index_id));
    if (axis >= leading_axes) {
      if (!index_op || !loom_index_constant_isa(index_op) ||
          loom_attr_as_i64(loom_index_constant_value(index_op)) != 0) {
        return access;
      }
      continue;
    }
    loom_kernel_lane_index_t classified = LOOM_KERNEL_LANE_INDEX_UNKNOWN;
    if (index_op && loom_kernel_workitem_dispatch_id_isa(index_op) &&
        loom_kernel_workitem_dispatch_id_dimension(index_op) ==
            LOOM_KERNEL_DIMENSION_X) {
      classified = LOOM_KERNEL_LANE_INDEX_GLOBAL_X;
    } else if (index_op && loom_kernel_workitem_id_isa(index_op) &&
               loom_kernel_workitem_id_dimension(index_op) ==
                   LOOM_KERNEL_DIMENSION_X) {
      classified = LOOM_KERNEL_LANE_INDEX_LOCAL_X;
    } else if (index_op && loom_index_constant_isa(index_op) &&
               loom_attr_as_i64(loom_index_constant_value(index_op)) == 0) {
      classified = LOOM_KERNEL_LANE_INDEX_ZERO;
    } else {
      access.permute =
          loom_launch_lane_permute(module, index_op, &access.permute_offset);
      if (access.permute != LOOM_KERNEL_LANE_PERMUTE_NONE) {
        classified = LOOM_KERNEL_LANE_INDEX_LOCAL_X;
      }
    }
    if (classified == LOOM_KERNEL_LANE_INDEX_UNKNOWN) {
      return access;
    }
    if (classified != LOOM_KERNEL_LANE_INDEX_ZERO) {
      if (has_lane) {
        return access;
      }
      has_lane = true;
      lane = classified;
    }
  }
  if (dynamic_ordinal != indices.count) {
    return access;
  }
  access.index = has_lane ? lane : LOOM_KERNEL_LANE_INDEX_ZERO;
  access.vector = true;
  access.element_count = (uint32_t)element_count;
  access.vector_rank = vector_rank;
  access.access_hash = loom_type_hash(access_type);
  return access;
}

// Hashes the view construction path below the storage root without including
// the root's launch-argument ordinal. Two endpoints mapping the same actual
// argument through equivalent projections therefore share a key even when the
// enclosing kernels list that argument at different positions.
// For a view that a projection op produced, yields the projected source: the
// chain of views, subviews, refinements, bitcasts and assumptions that ends
// at a buffer argument. False for any other producer.
// True for an assumption op whose results pair one to one with its
// operands. A result then names the same buffer or view as its own operand;
// the other operands belong to the other results and say nothing about it.
static bool loom_launch_projection_pairs_operands(const loom_op_t* def) {
  switch (def->kind) {
    case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
    case LOOM_OP_BUFFER_ASSUME_NOALIAS:
    case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
    case LOOM_OP_VIEW_DUPLICATE:
      return true;
    default:
      return false;
  }
}

static bool loom_launch_projection_source(const loom_op_t* def,
                                           loom_value_id_t value,
                                           loom_value_id_t* out_source) {
  *out_source = LOOM_VALUE_ID_INVALID;
  switch (def->kind) {
    case LOOM_OP_BUFFER_VIEW:
      *out_source = loom_buffer_view_buffer(def);
      break;
    case LOOM_OP_VIEW_SUBVIEW:
      *out_source = loom_view_subview_source(def);
      break;
    case LOOM_OP_VIEW_REFINE:
      *out_source = loom_view_refine_source(def);
      break;
    case LOOM_OP_VIEW_BITCAST:
      *out_source = loom_view_bitcast_source(def);
      break;
    case LOOM_OP_BUFFER_ASSUME_MEMORY_SPACE:
      *out_source = loom_buffer_assume_memory_space_buffer(def);
      break;
    case LOOM_OP_BUFFER_ASSUME_SAME_ROOT:
      *out_source = loom_buffer_assume_same_root_buffer(def);
      break;
    case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
    case LOOM_OP_BUFFER_ASSUME_NOALIAS:
    case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
    case LOOM_OP_VIEW_DUPLICATE: {
      const loom_value_id_t* operands = loom_op_const_operands(def);
      const loom_value_id_t* results = loom_op_const_results(def);
      if (def->result_count == def->operand_count) {
        for (uint16_t i = 0; i < def->result_count; ++i) {
          if (results[i] == value) {
            *out_source = operands[i];
            break;
          }
        }
      }
      break;
    }
    default:
      return false;
  }
  return true;
}

static uint64_t loom_launch_view_projection_hash(
    loom_launch_canonical_hash_t* map, loom_value_id_t value_id,
    uint8_t depth) {
  if (value_id == LOOM_VALUE_ID_INVALID || depth == 0 ||
      value_id >= map->module->values.count) {
    return UINT64_C(0x452821e638d01377);
  }
  const loom_value_t* value = loom_module_value(map->module, value_id);
  if (!value) {
    return UINT64_C(0xbe5466cf34e90c6c);
  }
  if (loom_value_is_block_arg(value)) {
    return UINT64_C(0xc0ac29b7c97c50dd);
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (!def) {
    return loom_launch_canonical_value_hash(map, value_id, depth);
  }
  loom_value_id_t source = LOOM_VALUE_ID_INVALID;
  if (!loom_launch_projection_source(def, value_id, &source)) {
    return loom_launch_canonical_value_hash(map, value_id, depth);
  }
  uint64_t hash = UINT64_C(0x3f84d5b5b5470917);
  hash = loom_launch_hash_mix(hash, (uint64_t)def->kind);
  hash = loom_launch_hash_mix(
      hash, loom_type_hash(loom_module_value_type(map->module, value_id)));
  for (uint16_t i = 0; i < def->attribute_count; ++i) {
    hash = loom_launch_hash_mix(
        hash, loom_attribute_hash(&loom_op_const_attrs(def)[i]));
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  const bool paired = loom_launch_projection_pairs_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (paired || operands[i] == source) {
      continue;
    }
    const uint64_t operand_hash =
        operands[i] == LOOM_VALUE_ID_INVALID
            ? UINT64_C(0x9e3779b97f4a7c15)
            : loom_launch_canonical_value_hash(
                  map, operands[i], depth > 0 ? (uint8_t)(depth - 1) : 0);
    hash = loom_launch_hash_mix(hash, operand_hash);
  }
  return loom_launch_hash_mix(
      hash, loom_launch_view_projection_hash(
                map, source, (uint8_t)(depth > 0 ? depth - 1 : 0)));
}

// Collects the entry arguments a value reads, one bit per argument ordinal,
// along the operand chains the canonical hash follows. Returns false when the
// value leaves the proof: another block's argument, a region result, a
// missing definition, or a chain longer than the hash follows.
static bool loom_launch_value_argument_mask(const loom_module_t* module,
                                            const loom_block_t* entry,
                                            loom_value_id_t value,
                                            uint8_t depth, uint64_t* mask) {
  const loom_value_t* definition = loom_module_value(module, value);
  if (!definition) {
    return false;
  }
  if (loom_value_is_block_arg(definition)) {
    for (uint16_t i = 0; i < entry->arg_count; ++i) {
      if (entry->arg_ids[i] == value) {
        if (i >= 64) {
          return false;
        }
        *mask |= UINT64_C(1) << i;
        return true;
      }
    }
    return false;
  }
  const loom_op_t* def = loom_value_def_op(definition);
  if (!def || def->region_count != 0 || depth == 0) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        !loom_launch_value_argument_mask(module, entry, operands[i],
                                         (uint8_t)(depth - 1), mask)) {
      return false;
    }
  }
  return true;
}

// Collects the entry arguments a view reads through its projection chain:
// the offsets, lengths and strides beside the root, which is not counted. It
// follows the operands the projection hash follows.
static bool loom_launch_view_argument_mask(const loom_module_t* module,
                                            const loom_block_t* entry,
                                            loom_value_id_t view,
                                            uint8_t depth, uint64_t* mask) {
  if (depth == 0) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, view);
  if (!value) {
    return false;
  }
  // The root's identity is the root argument check's to make; its ordinal
  // differs between the two kernels as readily as anything else.
  if (loom_value_is_block_arg(value)) {
    return true;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (!def) {
    return false;
  }
  loom_value_id_t source = LOOM_VALUE_ID_INVALID;
  if (!loom_launch_projection_source(def, view, &source)) {
    return loom_launch_value_argument_mask(module, entry, view, depth, mask);
  }
  if (source == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  const bool paired = loom_launch_projection_pairs_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (paired || operands[i] == source ||
        operands[i] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    if (!loom_launch_value_argument_mask(module, entry, operands[i],
                                         (uint8_t)(depth - 1), mask)) {
      return false;
    }
  }
  return loom_launch_view_argument_mask(module, entry, source,
                                        (uint8_t)(depth - 1), mask);
}



static bool loom_launch_endpoint_kind(const loom_module_t* module,
                                      const loom_op_t* op, bool* out_store,
                                      bool* out_vector, bool* out_masked,
                                      loom_value_id_t* out_view,
                                      loom_value_slice_t* out_indices,
                                      loom_attribute_t* out_static_indices,
                                      loom_type_t* out_access_type) {
  *out_vector = false;
  *out_masked = false;
  *out_access_type = loom_type_scalar(LOOM_SCALAR_TYPE_NONE);
  switch (op->kind) {
    case LOOM_OP_VIEW_LOAD:
      *out_store = false;
      *out_view = loom_view_load_view(op);
      *out_indices = loom_view_load_indices(op);
      *out_static_indices = loom_view_load_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_view_load_result(op));
      return true;
    case LOOM_OP_VIEW_STORE:
      *out_store = true;
      *out_view = loom_view_store_view(op);
      *out_indices = loom_view_store_indices(op);
      *out_static_indices = loom_view_store_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_view_store_value(op));
      return true;
    case LOOM_OP_VECTOR_LOAD:
      *out_store = false;
      *out_vector = true;
      *out_view = loom_vector_load_view(op);
      *out_indices = loom_vector_load_indices(op);
      *out_static_indices = loom_vector_load_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_vector_load_result(op));
      return true;
    case LOOM_OP_VECTOR_STORE:
      *out_store = true;
      *out_vector = true;
      *out_view = loom_vector_store_view(op);
      *out_indices = loom_vector_store_indices(op);
      *out_static_indices = loom_vector_store_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_vector_store_value(op));
      return true;
    case LOOM_OP_VECTOR_LOAD_MASK:
      *out_store = false;
      *out_vector = true;
      *out_masked = true;
      *out_view = loom_vector_load_mask_view(op);
      *out_indices = loom_vector_load_mask_indices(op);
      *out_static_indices = loom_vector_load_mask_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_vector_load_mask_result(op));
      return true;
    case LOOM_OP_VECTOR_STORE_MASK:
      *out_store = true;
      *out_vector = true;
      *out_masked = true;
      *out_view = loom_vector_store_mask_view(op);
      *out_indices = loom_vector_store_mask_indices(op);
      *out_static_indices = loom_vector_store_mask_static_indices(op);
      *out_access_type =
          loom_module_value_type(module, loom_vector_store_mask_value(op));
      return true;
    default:
      return false;
  }
}

static bool loom_launch_store_value_workgroup_uniform(
    const loom_module_t* module, const loom_op_t* store);

// True when an index value derives from a workitem or workgroup id, through
// casts and arithmetic, so that different lanes address different elements.
// Unresolved values count as varying.
static bool loom_launch_index_depends_on_lane(const loom_module_t* module,
                                              loom_value_id_t value,
                                              uint8_t depth) {
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (def == NULL) {
    return true;
  }
  if (loom_kernel_workitem_id_isa(def) ||
      loom_kernel_workitem_dispatch_id_isa(def) ||
      loom_kernel_workgroup_id_isa(def)) {
    return true;
  }
  if (depth == 0) {
    return true;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        loom_launch_index_depends_on_lane(module, operands[i],
                                          (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

static void loom_launch_record_endpoint(loom_launch_summary_context_t* context,
                                        const loom_block_t* block,
                                        const loom_op_t* op) {
  bool store = false, vector = false, masked = false;
  loom_value_id_t view = LOOM_VALUE_ID_INVALID;
  loom_value_slice_t indices = {0};
  loom_attribute_t static_indices = {0};
  loom_type_t access_type = {0};
  if (!loom_launch_endpoint_kind(context->module, op, &store, &vector, &masked,
                                 &view, &indices, &static_indices,
                                 &access_type)) {
    return;
  }
  if (block == context->body_block) {
    ++context->next_memory_ordinal;
  }
  loom_kernel_body_summary_t* summary = context->summary;
  if (summary->memory_endpoints_overflow) {
    return;
  }
  if (summary->memory_endpoint_count >=
      LOOM_KERNEL_LAUNCH_GRAPH_MAX_ENDPOINTS) {
    summary->memory_endpoints_overflow = true;
    return;
  }
  uint16_t parameter = UINT16_MAX;
  bool internal = false;
  if (!loom_kernel_launch_graph_trace_view_root(context->module,
                                                context->body_block, view,
                                                &parameter, &internal, 0) ||
      internal || parameter >= summary->parameter_count) {
    return;
  }
  const loom_type_t view_type = loom_module_value_type(context->module, view);
  if (!loom_type_is_view(view_type) ||
      loom_type_has_reference_element(view_type)) {
    return;
  }
  const loom_type_t accessed_type = access_type;
  uint32_t element_count = 1;
  if (vector) {
    uint64_t count = 0;
    if (!loom_type_static_element_count(accessed_type, &count) ||
        count > UINT32_MAX) {
      return;
    }
    element_count = (uint32_t)count;
  }
  const loom_scalar_type_t element = loom_type_element_type(view_type);
  const uint8_t rank = loom_type_rank(view_type);
  uint64_t index_hash = UINT64_C(0x8979fb1bd690d8a7);
  index_hash = loom_launch_hash_mix(index_hash, rank);
  uint16_t dynamic_ordinal = 0;
  for (uint8_t axis = 0; axis < rank; ++axis) {
    uint64_t axis_hash = 0;
    const int64_t literal =
        static_indices.i64_array && axis < static_indices.count
            ? static_indices.i64_array[axis]
            : INT64_MIN;
    if (literal != INT64_MIN) {
      axis_hash =
          loom_launch_hash_mix(UINT64_C(0x16a4c8df16a4c8df), (uint64_t)literal);
    } else if (dynamic_ordinal < indices.count) {
      axis_hash = loom_launch_canonical_value_hash(
          &context->canonical, indices.values[dynamic_ordinal++],
          LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
    } else {
      return;
    }
    index_hash = loom_launch_hash_mix(index_hash, axis_hash);
  }
  const uint64_t projection_hash = loom_launch_view_projection_hash(
      &context->canonical, view, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
  uint64_t layout_hash = UINT64_C(0x9e3779b97f4a7c15);
  layout_hash = loom_launch_hash_mix(layout_hash, projection_hash);
  layout_hash = loom_launch_hash_mix(layout_hash, index_hash);
  layout_hash = loom_launch_hash_mix(layout_hash, (uint64_t)element);
  layout_hash = loom_launch_hash_mix(layout_hash, element_count);
  layout_hash =
      loom_launch_hash_mix(layout_hash, loom_type_hash(accessed_type));
  uint64_t key_hash = layout_hash;
  key_hash = loom_launch_hash_mix(key_hash, (uint64_t)store);
  key_hash = loom_launch_hash_mix(key_hash, (uint64_t)vector);
  key_hash = loom_launch_hash_mix(key_hash, (uint64_t)masked);
  const int32_t bitwidth = loom_scalar_type_bitwidth(element);
  uint64_t byte_count = 0;
  if (bitwidth >= 8 && bitwidth % 8 == 0 &&
      element_count <= UINT64_MAX / (uint64_t)(bitwidth / 8)) {
    byte_count = (uint64_t)element_count * (uint64_t)(bitwidth / 8);
  }
  if (summary->memory_endpoints == NULL) {
    loom_kernel_memory_endpoint_t* endpoints = NULL;
    iree_status_t status = iree_arena_allocate_array(
        context->arena, LOOM_KERNEL_LAUNCH_GRAPH_MAX_ENDPOINTS,
        sizeof(*endpoints), (void**)&endpoints);
    if (!iree_status_is_ok(status)) {
      summary->memory_endpoints_overflow = true;
      return;
    }
    summary->memory_endpoints = endpoints;
  }
  bool lane_varying = false;
  for (iree_host_size_t i = 0; i < indices.count; ++i) {
    lane_varying |= loom_launch_index_depends_on_lane(
        context->module, indices.values[i],
        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
  }
  const bool uniform_value =
      store && loom_view_store_isa(op) &&
      loom_launch_store_value_workgroup_uniform(context->module, op);
  uint64_t index_argument_mask = 0;
  bool index_arguments_known = loom_launch_view_argument_mask(
      context->module, context->body_block, view,
      LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, &index_argument_mask);
  for (iree_host_size_t i = 0; index_arguments_known && i < indices.count;
       ++i) {
    index_arguments_known = loom_launch_value_argument_mask(
        context->module, context->body_block, indices.values[i],
        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH, &index_argument_mask);
  }
  // The linear forms of the access over the arguments and coordinates, for
  // accesses outside any loop; inside one, the induction variable has no
  // partner in another body's loop to be compared against here.
  loom_launch_affine_form_t affine_offset = {0};
  loom_launch_affine_form_t affine_indices[4] = {{0}, {0}, {0}, {0}};
  uint8_t affine_index_count = 0;
  const bool affine_known =
      context->loop_depth == 0 &&
      loom_launch_access_affine_forms(context->module, context->body_block,
                                      NULL, op, &affine_offset,
                                      affine_indices, &affine_index_count);
  ((loom_kernel_memory_endpoint_t*)
       summary->memory_endpoints)[summary->memory_endpoint_count++] =
      (loom_kernel_memory_endpoint_t){
          .affine_known = affine_known,
          .affine_index_count = affine_index_count,
          .affine_offset = affine_offset,
          .affine_indices = {affine_indices[0], affine_indices[1],
                             affine_indices[2], affine_indices[3]},
          .lane_varying_index = lane_varying,
          .uniform_value = uniform_value,
          .key_hash = key_hash,
          .layout_hash = layout_hash,
          .index_hash = index_hash,
          .element_count = element_count,
          .element = element,
          .parameter = parameter,
          .store = store,
          .vector = vector,
          .masked = masked,
          .byte_count = byte_count,
          .index_argument_mask = index_argument_mask,
          .index_arguments_known = index_arguments_known,
          .ordinal = context->next_memory_ordinal > 0
                         ? (uint16_t)(context->next_memory_ordinal - 1)
                         : 0,
      };
}

static bool loom_launch_view_root_operand(const loom_op_t* defining_op,
                                          loom_value_id_t result,
                                          loom_value_id_t* out_source) {
  const loom_value_id_t* operands = loom_op_const_operands(defining_op);
  const loom_value_id_t* results = loom_op_const_results(defining_op);
  if (defining_op->result_count != defining_op->operand_count) {
    return false;
  }
  for (uint16_t i = 0; i < defining_op->result_count; ++i) {
    if (results[i] == result) {
      *out_source = operands[i];
      return true;
    }
  }
  return false;
}

// Returns the private allocation behind a vertical pair's intermediate.
// Both argument values are walked toward it through view-producing ops; every
// use of every chain value must be one of the two launches or a chain op of
// either walk, so a third consumer of the allocation disqualifies it. A chain
// op asserting a memory space disqualifies it too, since the exchange would
// move the storage to the workgroup space. The allocation must have a static
// byte length, which |out_bytes| and |out_alignment| receive.
static const loom_op_t* loom_launch_private_intermediate_allocation(
    const loom_module_t* module, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second, loom_value_id_t producer_value,
    loom_value_id_t consumer_value, uint64_t* out_bytes,
    uint32_t* out_alignment) {
  *out_bytes = 0;
  *out_alignment = 0;
  const loom_op_t* chain_ops[2 * LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH];
  loom_value_id_t chain_values[IREE_ARRAYSIZE(chain_ops)];
  uint16_t chain_count = 0;
  const loom_op_t* allocas[2] = {NULL, NULL};
  for (uint8_t which = 0; which < 2; ++which) {
    loom_value_id_t current = which == 0 ? producer_value : consumer_value;
    for (uint8_t depth = 0; depth < LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH;
         ++depth) {
      const loom_value_t* value = loom_module_value(module, current);
      if (!value || loom_value_is_block_arg(value)) {
        return NULL;
      }
      const loom_op_t* def = loom_value_def_op(value);
      if (!def) {
        return NULL;
      }
      loom_value_id_t source = LOOM_VALUE_ID_INVALID;
      switch (def->kind) {
        case LOOM_OP_BUFFER_VIEW:
          source = loom_buffer_view_buffer(def);
          break;
        case LOOM_OP_VIEW_SUBVIEW:
          source = loom_view_subview_source(def);
          break;
        case LOOM_OP_VIEW_REFINE:
          source = loom_view_refine_source(def);
          break;
        case LOOM_OP_VIEW_BITCAST:
          source = loom_view_bitcast_source(def);
          break;
        case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
        case LOOM_OP_BUFFER_ASSUME_NOALIAS:
        case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
        case LOOM_OP_VIEW_DUPLICATE:
          if (!loom_launch_view_root_operand(def, current, &source)) {
            return NULL;
          }
          break;
        case LOOM_OP_BUFFER_ALLOCA:
          allocas[which] = def;
          current = LOOM_VALUE_ID_INVALID;
          break;
        default:
          return NULL;
      }
      if (current == LOOM_VALUE_ID_INVALID) {
        break;
      }
      if (source == LOOM_VALUE_ID_INVALID ||
          chain_count == IREE_ARRAYSIZE(chain_ops)) {
        return NULL;
      }
      chain_values[chain_count] = current;
      chain_ops[chain_count] = def;
      ++chain_count;
      current = source;
    }
    if (allocas[which] == NULL) {
      return NULL;
    }
  }
  if (allocas[0] != allocas[1]) {
    return NULL;
  }
  for (uint16_t i = 0; i < chain_count; ++i) {
    const loom_value_t* value = loom_module_value(module, chain_values[i]);
    if (!value || loom_value_has_attribute_uses(value)) {
      return NULL;
    }
    for (uint32_t u = 0; u < value->use_count; ++u) {
      const loom_op_t* user = loom_use_user_op(loom_value_uses(value)[u]);
      bool allowed = user == first->launch_op || user == second->launch_op;
      for (uint16_t k = 0; !allowed && k < chain_count; ++k) {
        allowed = user == chain_ops[k];
      }
      if (!allowed) {
        return NULL;
      }
    }
  }
  const loom_op_t* length = loom_launch_defining_op(loom_module_value(
      module, loom_buffer_alloca_byte_length(allocas[0])));
  if (length == NULL || !loom_index_constant_isa(length)) {
    return NULL;
  }
  const loom_attribute_t bytes = loom_index_constant_value(length);
  if (bytes.kind != LOOM_ATTR_I64 || loom_attr_as_i64(bytes) <= 0 ||
      loom_attr_as_i64(bytes) > INT64_MAX) {
    return NULL;
  }
  *out_bytes = (uint64_t)loom_attr_as_i64(bytes);
  *out_alignment = (uint32_t)loom_buffer_alloca_base_alignment(allocas[0]);
  return allocas[0];
}

static bool loom_launch_all_uses_are_fusion_arguments(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_op_t* first_launch, const loom_op_t* second_launch,
    const loom_op_t* allowed_chain_op) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (!value || loom_value_has_attribute_uses(value)) {
    return false;
  }
  for (uint32_t i = 0; i < value->use_count; ++i) {
    const loom_op_t* user = loom_use_user_op(loom_value_uses(value)[i]);
    if (user == first_launch || user == second_launch ||
        user == allowed_chain_op) {
      continue;
    }
    return false;
  }
  return true;
}

bool loom_kernel_launch_forward_is_private(
    const loom_module_t* module, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_forward_binding_t* binding) {
  if (!module || !first || !second || !binding ||
      binding->producer_parameter >= first->arguments.count ||
      binding->consumer_parameter >= second->arguments.count) {
    return false;
  }
  loom_value_id_t current =
      first->arguments.values[binding->producer_parameter];
  const loom_op_t* allowed_chain_op = NULL;
  for (uint8_t depth = 0; depth < LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH;
       ++depth) {
    if (!loom_launch_all_uses_are_fusion_arguments(
            module, current, first->launch_op, second->launch_op,
            allowed_chain_op)) {
      return false;
    }
    const loom_value_t* value = loom_module_value(module, current);
    if (!value || loom_value_is_block_arg(value)) {
      return false;
    }
    const loom_op_t* defining_op = loom_value_def_op(value);
    if (!defining_op) {
      return false;
    }
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    switch (defining_op->kind) {
      case LOOM_OP_BUFFER_VIEW:
        source = loom_buffer_view_buffer(defining_op);
        break;
      case LOOM_OP_VIEW_SUBVIEW:
        source = loom_view_subview_source(defining_op);
        break;
      case LOOM_OP_VIEW_REFINE:
        source = loom_view_refine_source(defining_op);
        break;
      case LOOM_OP_VIEW_BITCAST:
        source = loom_view_bitcast_source(defining_op);
        break;
      case LOOM_OP_BUFFER_ASSUME_MEMORY_SPACE:
        source = loom_buffer_assume_memory_space_buffer(defining_op);
        break;
      case LOOM_OP_BUFFER_ASSUME_SAME_ROOT:
        source = loom_buffer_assume_same_root_buffer(defining_op);
        break;
      case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
      case LOOM_OP_BUFFER_ASSUME_NOALIAS:
      case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
      case LOOM_OP_VIEW_DUPLICATE:
        if (!loom_launch_view_root_operand(defining_op, current, &source)) {
          return false;
        }
        break;
      case LOOM_OP_BUFFER_ALLOCA:
      case LOOM_OP_BUFFER_ALLOCA_INIT:
      case LOOM_OP_VIEW_ALLOCA:
        return true;
      default:
        return false;
    }
    if (source == LOOM_VALUE_ID_INVALID) {
      return false;
    }
    allowed_chain_op = defining_op;
    current = source;
  }
  return false;
}

// True when |value|, which indexes an access, was itself read or chosen: it
// descends, through pure operations, from a load, a selection or a call.
// A kernel argument or a loop's induction variable is neither.
static bool loom_launch_index_is_routed(const loom_module_t* module,
                                        loom_value_id_t value, uint8_t depth) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (!def) {
    return false;
  }
  if (loom_view_load_isa(def) || loom_vector_load_isa(def) ||
      loom_scf_select_isa(def) || loom_func_call_isa(def)) {
    return true;
  }
  if (def->region_count != 0 ||
      !iree_all_bits_set(loom_op_effective_traits(module, def),
                         LOOM_TRAIT_PURE)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (loom_launch_index_is_routed(module, operands[i],
                                    (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// True when a load or store reads or writes at a routed index, through its
// indices or through the byte offset of the view it addresses.
static bool loom_launch_access_is_routed(const loom_module_t* module,
                                         const loom_op_t* op) {
  loom_value_slice_t indices;
  loom_value_id_t view;
  if (loom_view_load_isa(op)) {
    indices = loom_view_load_indices(op);
    view = loom_view_load_view(op);
  } else if (loom_vector_load_isa(op)) {
    indices = loom_vector_load_indices(op);
    view = loom_vector_load_view(op);
  } else if (loom_view_store_isa(op)) {
    indices = loom_view_store_indices(op);
    view = loom_view_store_view(op);
  } else if (loom_vector_store_isa(op)) {
    indices = loom_vector_store_indices(op);
    view = loom_vector_store_view(op);
  } else {
    return false;
  }
  for (iree_host_size_t i = 0; i < indices.count; ++i) {
    if (loom_launch_index_is_routed(module, indices.values[i],
                                    LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH)) {
      return true;
    }
  }
  const loom_op_t* view_def =
      loom_launch_defining_op(loom_module_value(module, view));
  return loom_buffer_view_isa(view_def) &&
         loom_launch_index_is_routed(module,
                                     loom_buffer_view_byte_offset(view_def),
                                     LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
}

// True when |value| descends, through pure operations, from a load.
static bool loom_launch_descends_from_load(const loom_module_t* module,
                                           loom_value_id_t value, bool routed,
                                           uint8_t depth) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (!def) {
    return false;
  }
  if (loom_view_load_isa(def) || loom_vector_load_isa(def)) {
    return !routed || loom_launch_access_is_routed(module, def);
  }
  if (def->region_count != 0 ||
      !iree_all_bits_set(loom_op_effective_traits(module, def),
                         LOOM_TRAIT_PURE)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (loom_launch_descends_from_load(module, operands[i], routed,
                                       (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

static bool loom_launch_is_compare(const loom_op_t* op) {
  return loom_scalar_cmpf_isa(op) || loom_scalar_cmpi_isa(op) ||
         loom_vector_cmpf_isa(op) || loom_vector_cmpi_isa(op);
}

// Records a selection update at a comparison: several selections share its
// result as their condition, one of them moves a value the comparison
// itself reads, and the compared values are not both constants, so the
// selections track a tuple of values through the comparison, as a running
// best and its identifier do.
static void loom_launch_record_selection(
    loom_launch_summary_context_t* context, const loom_op_t* compare) {
  const loom_module_t* module = context->module;
  const loom_value_id_t compared[2] = {loom_op_const_operands(compare)[0],
                                       loom_op_const_operands(compare)[1]};
  const loom_value_id_t result = loom_op_const_results(compare)[0];
  const loom_value_t* definition = loom_module_value(module, result);
  uint16_t selects = 0;
  bool moves_compared = false;
  for (uint32_t use_index = 0; definition && use_index < definition->use_count;
       ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(definition)[use_index]);
    if (!user || !loom_scf_select_isa(user) ||
        loom_scf_select_condition(user) != result) {
      continue;
    }
    ++selects;
    for (uint16_t i = 0; i < 2; ++i) {
      moves_compared |=
          loom_scf_select_true_value(user) == compared[i] ||
          loom_scf_select_false_value(user) == compared[i];
    }
  }
  if (selects < 2 || !moves_compared) {
    return;
  }
  bool constant[2] = {false, false};
  for (uint16_t i = 0; i < 2; ++i) {
    const loom_op_t* def =
        loom_launch_defining_op(loom_module_value(module, compared[i]));
    constant[i] = def && loom_launch_is_constant_value(def);
  }
  if (constant[0] && constant[1]) {
    return;
  }
  ++context->summary->selection_updates;
  const loom_op_t** grown = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          context->arena,
          (iree_host_size_t)context->selection_compare_count + 1,
          sizeof(*grown), (void**)&grown))) {
    return;
  }
  memcpy(grown, context->selection_compares,
         context->selection_compare_count * sizeof(*grown));
  context->selection_compares = grown;
  grown[context->selection_compare_count++] = compare;
}

// True when |value| descends from a selection that an update other than
// |exclude| drives, which makes the two one run of updates.
static bool loom_launch_descends_from_other_update(
    const loom_module_t* module, loom_value_id_t value,
    const loom_op_t* exclude, const loom_op_t* const* compares,
    uint16_t compare_count, uint8_t depth) {
  if (depth == 0 || value == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  if (!def) {
    return false;
  }
  if (loom_scf_select_isa(def)) {
    const loom_op_t* condition =
        loom_launch_defining_op(loom_module_value(
            module, loom_scf_select_condition(def)));
    for (uint16_t i = 0; i < compare_count; ++i) {
      if (compares[i] == condition) {
        return condition != exclude;
      }
    }
  } else if (loom_view_load_isa(def) || loom_vector_load_isa(def) ||
             loom_func_call_isa(def)) {
    return false;
  }
  if (def->region_count != 0 ||
      !iree_all_bits_set(loom_op_effective_traits(module, def),
                         LOOM_TRAIT_PURE)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def);
  for (uint16_t i = 0; i < def->operand_count; ++i) {
    if (loom_launch_descends_from_other_update(module, operands[i], exclude,
                                               compares, compare_count,
                                               (uint8_t)(depth - 1))) {
      return true;
    }
  }
  return false;
}

// Counts the runs of selection updates: an update whose compared values and
// selections all descend from no other update begins one.
static uint32_t loom_launch_count_selection_chains(
    const loom_launch_summary_context_t* context) {
  const loom_module_t* module = context->module;
  uint32_t chains = 0;
  for (uint16_t i = 0; i < context->selection_compare_count; ++i) {
    const loom_op_t* compare = context->selection_compares[i];
    bool linked = false;
    for (uint16_t k = 0; k < 2 && !linked; ++k) {
      linked = loom_launch_descends_from_other_update(
          module, loom_op_const_operands(compare)[k], compare,
          context->selection_compares, context->selection_compare_count,
          LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
    }
    const loom_value_t* result =
        loom_module_value(module, loom_op_const_results(compare)[0]);
    for (uint32_t use_index = 0;
         result && !linked && use_index < result->use_count; ++use_index) {
      const loom_op_t* user =
          loom_use_user_op(loom_value_uses(result)[use_index]);
      if (!user || !loom_scf_select_isa(user) ||
          loom_scf_select_condition(user) !=
              loom_op_const_results(compare)[0]) {
        continue;
      }
      for (uint16_t k = 1; k < 3 && !linked; ++k) {
        linked = loom_launch_descends_from_other_update(
            module, loom_op_const_operands(user)[k], compare,
            context->selection_compares, context->selection_compare_count,
            LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      }
    }
    chains += !linked;
  }
  return chains;
}

// The vector a lane of which |value| is, through one extraction, or
// INVALID when it is no lane.
static loom_value_id_t loom_launch_lane_source(const loom_module_t* module,
                                               loom_value_id_t value) {
  const loom_op_t* def =
      loom_launch_defining_op(loom_module_value(module, value));
  return def && loom_vector_extract_isa(def) ? loom_op_const_operands(def)[0]
                                             : LOOM_VALUE_ID_INVALID;
}

// True when a user of |value| continues a product chain from it: a fused
// multiply-add taking it as the addend, or an add of it and a product.
static bool loom_launch_continues_dot_chain(const loom_module_t* module,
                                            loom_value_id_t value) {
  const loom_value_t* definition = loom_module_value(module, value);
  for (uint32_t use_index = 0; definition && use_index < definition->use_count;
       ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(definition)[use_index]);
    if (!user) {
      continue;
    }
    const loom_value_id_t* operands = loom_op_const_operands(user);
    if (loom_scalar_fmaf_isa(user) && operands[2] == value) {
      return true;
    }
    if (loom_scalar_addf_isa(user) && user->operand_count == 2) {
      const loom_value_id_t other = operands[0] == value ? operands[1]
                                                        : operands[0];
      const loom_op_t* other_def =
          loom_launch_defining_op(loom_module_value(module, other));
      if (other_def && loom_scalar_mulf_isa(other_def)) {
        return true;
      }
    }
  }
  return false;
}

// Splits one term of a product chain into its two lanes. A fused
// multiply-add names them; an add names a product and the term before.
static bool loom_launch_dot_chain_term(const loom_module_t* module,
                                       const loom_op_t* op,
                                       loom_value_id_t* out_left,
                                       loom_value_id_t* out_right,
                                       loom_value_id_t* out_before) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  if (loom_scalar_fmaf_isa(op) && op->operand_count == 3) {
    *out_left = operands[0];
    *out_right = operands[1];
    *out_before = operands[2];
    return true;
  }
  if (loom_scalar_addf_isa(op) && op->operand_count == 2) {
    const loom_op_t* product =
        loom_launch_defining_op(loom_module_value(module, operands[0]));
    const bool first = product && loom_scalar_mulf_isa(product);
    const loom_op_t* other_def =
        loom_launch_defining_op(loom_module_value(module, operands[1]));
    if (!first && !(other_def && loom_scalar_mulf_isa(other_def))) {
      return false;
    }
    const loom_value_id_t product_value = first ? operands[0] : operands[1];
    const loom_op_t* product_def =
        loom_launch_defining_op(loom_module_value(module, product_value));
    const loom_value_id_t* lanes = loom_op_const_operands(product_def);
    *out_left = lanes[0];
    *out_right = lanes[1];
    *out_before = first ? operands[1] : operands[0];
    return true;
  }
  return false;
}

// Recognizes an unrolled dot ending at |top|, the last of a chain of fused
// multiply-adds or adds of products: every term is a product of a lane of
// one vector and the corresponding lane of another, down to the first
// product of two lanes. Records the chain.
static void loom_launch_record_dot_chain(loom_launch_summary_context_t* context,
                                         const loom_op_t* top) {
  const loom_module_t* module = context->module;
  if ((!loom_scalar_fmaf_isa(top) && !loom_scalar_addf_isa(top)) ||
      loom_launch_continues_dot_chain(module, loom_op_const_results(top)[0])) {
    return;
  }
  loom_value_id_t weights = LOOM_VALUE_ID_INVALID;
  loom_value_id_t activation = LOOM_VALUE_ID_INVALID;
  uint32_t terms = 0;
  const loom_op_t* cursor = top;
  while (terms < 64) {
    loom_value_id_t left, right, before;
    if (!loom_launch_dot_chain_term(module, cursor, &left, &right, &before)) {
      return;
    }
    const loom_value_id_t left_source = loom_launch_lane_source(module, left);
    const loom_value_id_t right_source =
        loom_launch_lane_source(module, right);
    if (left_source == LOOM_VALUE_ID_INVALID ||
        right_source == LOOM_VALUE_ID_INVALID ||
        left_source == right_source) {
      return;
    }
    if (terms == 0) {
      weights = left_source;
      activation = right_source;
    } else if (left_source != weights || right_source != activation) {
      return;
    }
    ++terms;
    const loom_op_t* before_def =
        loom_launch_defining_op(loom_module_value(module, before));
    if (!before_def) {
      return;
    }
    if (loom_scalar_mulf_isa(before_def)) {
      const loom_value_id_t* lanes = loom_op_const_operands(before_def);
      if (loom_launch_lane_source(module, lanes[0]) != weights ||
          loom_launch_lane_source(module, lanes[1]) != activation) {
        return;
      }
      ++terms;
      break;
    }
    if (!loom_scalar_fmaf_isa(before_def) &&
        !loom_scalar_addf_isa(before_def)) {
      return;
    }
    cursor = before_def;
  }
  if (terms < 2) {
    return;
  }
  loom_kernel_body_summary_t* summary = context->summary;
  ++summary->unrolled_dots;
  // A dot is a dot to the idiom, however it was spelled.
  ++summary->dots;
  if (terms > summary->unrolled_dot_terms) {
    summary->unrolled_dot_terms = terms;
  }
  const loom_op_t* weights_def =
      loom_launch_defining_op(loom_module_value(module, weights));
  const loom_op_t* activation_def =
      loom_launch_defining_op(loom_module_value(module, activation));
  // The weights are the decoded side; when neither is, the first stays.
  bool decoded = false;
  if (loom_launch_is_integer_to_float(weights_def)) {
    decoded = true;
  } else if (loom_launch_is_integer_to_float(activation_def)) {
    decoded = true;
    const loom_value_id_t swap = weights;
    weights = activation;
    activation = swap;
  }
  summary->unrolled_dot_decoded += decoded;
  // The scale, when the dot's result is multiplied straight away.
  const loom_value_t* result =
      loom_module_value(module, loom_op_const_results(top)[0]);
  for (uint32_t use_index = 0; result && use_index < result->use_count;
       ++use_index) {
    const loom_op_t* user =
        loom_use_user_op(loom_value_uses(result)[use_index]);
    if (!user || !loom_scalar_mulf_isa(user) || user->operand_count != 2) {
      continue;
    }
    const loom_value_id_t* operands = loom_op_const_operands(user);
    const loom_value_id_t scale =
        operands[0] == loom_op_const_results(top)[0] ? operands[1]
                                                     : operands[0];
    switch (loom_launch_scale_kind(module, scale)) {
      case LOOM_LAUNCH_SCALE_CONSTANT:
        ++summary->unrolled_dot_scaled_constant;
        break;
      case LOOM_LAUNCH_SCALE_LOADED:
        ++summary->unrolled_dot_scaled_loaded;
        break;
      default:
        break;
    }
    break;
  }
}

// Records routing: a comparison that heads a selection update, an access at
// a routed index, and the product of a routed load and a loaded weight
// inside a loop.
static void loom_launch_record_routing(
    loom_launch_summary_context_t* context, const loom_op_t* op, bool in_loop) {
  loom_kernel_body_summary_t* summary = context->summary;
  if (loom_launch_is_compare(op)) {
    loom_launch_record_selection(context, op);
    return;
  }
  if (loom_scalar_fmaf_isa(op) || loom_scalar_addf_isa(op)) {
    loom_launch_record_dot_chain(context, op);
    return;
  }
  if (loom_view_load_isa(op) || loom_vector_load_isa(op) ||
      loom_view_store_isa(op) || loom_vector_store_isa(op)) {
    if (loom_launch_access_is_routed(context->module, op)) {
      if (loom_view_store_isa(op) || loom_vector_store_isa(op)) {
        ++summary->routing_scatters;
      } else {
        ++summary->routing_gathers;
      }
    }
    return;
  }
  if (in_loop &&
      (loom_scalar_mulf_isa(op) || loom_vector_mulf_isa(op)) &&
      op->operand_count == 2) {
    const loom_value_id_t* operands = loom_op_const_operands(op);
    if ((loom_launch_descends_from_load(context->module, operands[0], true,
                                        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH) &&
         loom_launch_descends_from_load(context->module, operands[1], false,
                                        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH)) ||
        (loom_launch_descends_from_load(context->module, operands[1], true,
                                        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH) &&
         loom_launch_descends_from_load(context->module, operands[0], false,
                                        LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH))) {
      ++summary->routed_accumulations;
    }
  }
}

// True when a scalar store carries the direct result of an operation whose
// result is workgroup-uniform by contract: a workgroup reduction or vote.
// Every lane of the workgroup then stores the same value, so a consumer of
// that element may use each lane's own copy instead of reloading it.
static bool loom_launch_store_value_workgroup_uniform(
    const loom_module_t* module, const loom_op_t* store) {
  const loom_op_t* definition = loom_launch_defining_op(
      loom_module_value(module, loom_view_store_value(store)));
  return definition != NULL &&
         (loom_kernel_workgroup_reduce_isa(definition) ||
          loom_kernel_workgroup_vote_any_isa(definition) ||
          loom_kernel_workgroup_vote_all_isa(definition) ||
          loom_kernel_workgroup_vote_count_isa(definition));
}

static iree_status_t loom_kernel_launch_graph_summarize_region(
    loom_launch_summary_context_t* context, const loom_region_t* region) {
  const loom_module_t* module = context->module;
  const loom_block_t* body_block = context->body_block;
  loom_kernel_body_summary_t* summary = context->summary;
  loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      if (block == body_block) {
        loom_launch_record_endpoint(context, block, op);
      }
      if (loom_kernel_workgroup_id_isa(op)) {
        const uint8_t dimension =
            (uint8_t)loom_kernel_workgroup_id_dimension(op);
        if (dimension < 3) {
          summary->workgroup_id_axes_mask |= (uint8_t)(1u << dimension);
        }
      } else if (loom_kernel_workitem_dispatch_id_isa(op)) {
        const uint8_t dimension =
            (uint8_t)loom_kernel_workitem_dispatch_id_dimension(op);
        if (dimension < 3) {
          summary->workgroup_id_axes_mask |= (uint8_t)(1u << dimension);
          summary->workitem_id_axes_mask |= (uint8_t)(1u << dimension);
        }
      } else if (loom_kernel_workitem_id_isa(op)) {
        const uint8_t dimension =
            (uint8_t)loom_kernel_workitem_id_dimension(op);
        if (dimension < 3) {
          summary->workitem_id_axes_mask |= (uint8_t)(1u << dimension);
        }
      }
      if (loom_kernel_barrier_isa(op) ||
          iree_any_bit_set(loom_op_effective_traits(module, op),
                           LOOM_TRAIT_MEMORY_FENCE)) {
        summary->has_barrier = true;
      }
      if (loom_kernel_launch_graph_op_is_atomic(op)) {
        summary->has_atomic = true;
      }
      if (loom_kernel_launch_graph_op_is_async(op)) {
        summary->has_async = true;
        summary->has_opaque_memory = true;
      }
      if (loom_kernel_exit_isa(op)) {
        summary->has_opaque_memory = true;
      }
      if (loom_kernel_launch_graph_op_is_collective(op)) {
        summary->has_collective = true;
      }
      if (op->kind == LOOM_OP_KERNEL_CLUSTER_ID ||
          op->kind == LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID ||
          op->kind == LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID ||
          op->kind == LOOM_OP_KERNEL_CLUSTER_SIZE ||
          op->kind == LOOM_OP_KERNEL_CLUSTER_COUNT) {
        summary->has_cluster = true;
      }
      if (loom_vector_fragment_load_isa(op) ||
          loom_vector_fragment_store_isa(op) || loom_vector_mma_isa(op)) {
        summary->has_matrix_operations = true;
      }
      if (loom_buffer_alloca_isa(op) &&
          loom_buffer_alloca_memory_space(op) ==
              LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
        const loom_value_id_t length_value = loom_buffer_alloca_byte_length(op);
        const loom_value_t* length = loom_module_value(module, length_value);
        const loom_op_t* length_def =
            length != NULL ? loom_launch_defining_op(length) : NULL;
        if (length_def != NULL && length_def->kind == LOOM_OP_INDEX_CONSTANT) {
          const loom_attribute_t length_attr =
              loom_index_constant_value(length_def);
          if (length_attr.kind == LOOM_ATTR_I64) {
            const int64_t bytes = loom_attr_as_i64(length_attr);
            if (bytes > 0) {
              if (UINT64_MAX - summary->workgroup_storage_bytes <
                  (uint64_t)bytes) {
                summary->has_dynamic_workgroup_storage = true;
              } else {
                summary->workgroup_storage_bytes += (uint64_t)bytes;
              }
            }
          } else {
            summary->has_dynamic_workgroup_storage = true;
          }
        } else {
          summary->has_dynamic_workgroup_storage = true;
        }
      }
      if (loom_view_alloca_isa(op) &&
          loom_view_alloca_memory_space(op) ==
              LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
        const loom_type_t type =
            loom_module_value_type(module, loom_view_alloca_result(op));
        uint64_t count = 0;
        const uint32_t bits =
            loom_type_has_reference_element(type)
                ? 0
                : loom_scalar_type_bitwidth(loom_type_element_type(type));
        if (!bits || bits % 8 || loom_type_has_encoding(type) ||
            !loom_type_static_element_count(type, &count) ||
            count >
                (UINT64_MAX - summary->workgroup_storage_bytes) / (bits / 8)) {
          summary->has_dynamic_workgroup_storage = true;
        } else {
          summary->workgroup_storage_bytes += count * (bits / 8);
        }
      }
      if (loom_vector_load_isa(op) || loom_vector_store_isa(op) ||
          op->kind == LOOM_OP_VECTOR_LOAD_MASK ||
          op->kind == LOOM_OP_VECTOR_STORE_MASK) {
        summary->has_vector_memory = true;
      }

      if (loom_view_store_isa(op)) {
        if (block == body_block) {
          // The forwarded store is the body's last store. One to kernel-
          // private storage classifies as unknown and keeps the pair on
          // its synchronization boundary.
          summary->output =
              loom_kernel_launch_lane_access(module, body_block, op, true);
          summary->output_uniform =
              loom_launch_store_value_workgroup_uniform(module, op);
        }
      } else if (loom_vector_store_isa(op)) {
        if (block == body_block) {
          summary->output =
              loom_kernel_launch_lane_access(module, body_block, op, true);
        }
      } else if (loom_view_load_isa(op) || loom_vector_load_isa(op)) {
        if (block == body_block && !context->input_recorded &&
            !summary->stores) {
          // The forwarded load is the body's first load before any store.
          // Later loads, such as one from kernel-private staging, never
          // replace it.
          summary->input = loom_kernel_launch_lane_access(
              module, body_block, op, false);
          context->input_recorded = true;
        }
      }
      loom_launch_record_structure(module, op, body_block,
                                   context->loop_depth > 0, summary);
      loom_launch_record_routing(context, op, context->loop_depth > 0);
      ++summary->operation_count;
      // The structural identity sums each op's canonical hash, so the order
      // of independent definitions does not matter while the dataflow, the
      // constant values and the accessed parameters do.
      uint64_t hash = summary->structural_hash;
      hash += loom_launch_canonical_op_hash(
          &context->canonical, op, LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);

      loom_value_id_t view_value = LOOM_VALUE_ID_INVALID;
      loom_view_access_flags_t access_flags = 0;
      uint16_t argument_index = UINT16_MAX;
      bool internal = false;
      const bool has_memory_operand =
          loom_kernel_launch_graph_memory_view_operand(op, &view_value,
                                                       &access_flags);
      if (has_memory_operand) {
        if (!loom_kernel_launch_graph_trace_view_root(
                module, body_block, view_value, &argument_index, &internal,
                0) ||
            (!internal && argument_index >= summary->parameter_count)) {
          summary->has_opaque_memory = true;
          // An access that cannot be traced keeps counting: it may reach the
          // intermediate.
          summary->scalar_load_count += loom_view_load_isa(op);
          summary->scalar_store_count += loom_view_store_isa(op);
        } else if (internal) {
          // Kernel-private allocation: no caller-visible parameter effect,
          // and no part of the intermediate. Staging through it does not
          // disqualify a body from register forwarding.
        } else {
          int64_t begin = 0, end = 0;
          const bool range_known =
              loom_launch_view_byte_range(module, view_value, &begin, &end);
          loom_launch_record_parameter_interval(summary, argument_index,
                                                range_known, begin, end);
          summary->loads +=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ);
          summary->stores +=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE);
          summary->scalar_load_count += loom_view_load_isa(op);
          summary->scalar_store_count += loom_view_store_isa(op);
          summary->vector_load_count += loom_vector_load_isa(op);
          summary->write_parameters[argument_index] |=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE);
          summary->read_parameters[argument_index] |=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ);
          if (iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE) &&
              summary->store_counts_by_parameter != NULL &&
              summary->store_counts_by_parameter[argument_index] !=
                  UINT16_MAX) {
            ++summary->store_counts_by_parameter[argument_index];
          }
          if (iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ) &&
              summary->load_counts_by_parameter != NULL &&
              summary->load_counts_by_parameter[argument_index] != UINT16_MAX) {
            ++summary->load_counts_by_parameter[argument_index];
          }
        }
      } else if (loom_func_call_isa(op) &&
                 loom_launch_merge_call(context, op)) {
        // The callee's effects are the caller's; nothing else to record.
      } else {
        const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
        if (iree_any_bit_set(traits, LOOM_TRAIT_UNKNOWN_EFFECTS |
                                         LOOM_TRAIT_NON_DETERMINISTIC)) {
          summary->has_opaque_memory = true;
        } else if (iree_any_bit_set(traits, LOOM_TRAIT_READS_MEMORY |
                                                LOOM_TRAIT_WRITES_MEMORY)) {
          summary->has_opaque_memory = true;
        }
      }
      summary->structural_hash = hash;
      if (context->loop_depth > 0 && argument_index != UINT16_MAX &&
          !internal) {
        if (iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ)) {
          context->loop_read_parameters[argument_index] = 1;
        }
        if (iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE)) {
          context->loop_write_parameters[argument_index] = 1;
        }
      }
      if (loom_scf_for_isa(op) || loom_scf_while_isa(op)) {
        if (loom_kernel_launch_graph_loop_carries_parameter_update(
                module, body_block, op)) {
          summary->has_recurrent_update = true;
        }
        loom_launch_recognize_loop_contraction(context, op,
                                               block == body_block);
      }

      const bool is_loop = loom_scf_for_isa(op) || loom_scf_while_isa(op);
      if (is_loop) {
        ++context->loop_depth;
      }
      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t r = 0; r < op->region_count; ++r) {
        if (regions[r] && regions[r]->block_count != 0) {
          IREE_RETURN_IF_ERROR(
              loom_kernel_launch_graph_summarize_region(context, regions[r]));
        }
      }
      if (is_loop) {
        --context->loop_depth;
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_kernel_launch_graph_summarize_function(
    const loom_module_t* module, const loom_region_t* body,
    iree_arena_allocator_t* arena, uint8_t depth,
    loom_kernel_body_summary_t* out_summary);

// Finds the summary of a local function, summarizing it over its own
// arguments the first time it is wanted. Nesting is cut off so that a
// recursive callee is not followed.
static bool loom_launch_callee_summary(
    loom_launch_summary_context_t* context, loom_symbol_ref_t callee,
    const loom_region_t* body, const loom_kernel_body_summary_t** out) {
  loom_launch_callee_summary_t* entry = NULL;
  for (uint16_t i = 0; i < context->callee_count; ++i) {
    if (context->callees[i].symbol == callee.symbol_id) {
      entry = &context->callees[i];
      break;
    }
  }
  if (entry == NULL) {
    if (context->callee_depth >= LOOM_KERNEL_LAUNCH_GRAPH_MAX_CALLEE_DEPTH) {
      return false;
    }
    loom_launch_callee_summary_t* grown = NULL;
    if (!iree_status_is_ok(iree_arena_allocate_array(
            context->arena, (iree_host_size_t)context->callee_count + 1,
            sizeof(*grown), (void**)&grown))) {
      return false;
    }
    memcpy(grown, context->callees,
           context->callee_count * sizeof(*grown));
    context->callees = grown;
    entry = &grown[context->callee_count++];
    *entry = (loom_launch_callee_summary_t){.symbol = callee.symbol_id};
    ++context->callee_depth;
    const iree_status_t status = loom_kernel_launch_graph_summarize_function(
        context->module, body, context->arena, context->callee_depth,
        &entry->summary);
    --context->callee_depth;
    if (!iree_status_is_ok(status)) {
      return false;
    }
  }
  *out = &entry->summary;
  return true;
}

// The callee of |call| when it is a local function with a body.
static bool loom_launch_call_callee(loom_launch_summary_context_t* context,
                                    const loom_op_t* call,
                                    const loom_kernel_body_summary_t** out) {
  const loom_module_t* module = context->module;
  const loom_symbol_ref_t callee = loom_func_call_callee(call);
  if (!loom_symbol_ref_is_valid(callee) || callee.module_id != 0 ||
      callee.symbol_id >= module->symbols.count) {
    return false;
  }
  const loom_op_t* definition =
      module->symbols.entries[callee.symbol_id].defining_op;
  if (!definition || !loom_func_def_isa(definition)) {
    return false;
  }
  const loom_region_t* body = loom_func_def_body(definition);
  return body && body->block_count != 0 &&
         loom_launch_callee_summary(context, callee, body, out);
}

// Merges what a call's callee does into the summary being built. The callee
// is summarized over its own arguments, which are its parameters; each
// argument it reads or writes is placed through the call's operand, so an
// effect on a buffer the caller passes lands on the caller's parameter and
// one on a private allocation lands nowhere. False when the callee cannot be
// followed or placed, which leaves the body opaque.
static bool loom_launch_merge_call(loom_launch_summary_context_t* context,
                                   const loom_op_t* call) {
  const loom_module_t* module = context->module;
  const loom_symbol_ref_t callee = loom_func_call_callee(call);
  if (!loom_symbol_ref_is_valid(callee) || callee.module_id != 0 ||
      callee.symbol_id >= module->symbols.count) {
    return false;
  }
  const loom_op_t* definition =
      module->symbols.entries[callee.symbol_id].defining_op;
  if (!definition || !loom_func_def_isa(definition)) {
    return false;
  }
  const loom_region_t* body = loom_func_def_body(definition);
  if (!body || body->block_count == 0) {
    return false;
  }
  const loom_kernel_body_summary_t* callee_summary = NULL;
  if (!loom_launch_callee_summary(context, callee, body,
                                  &callee_summary) ||
      !callee_summary->valid || callee_summary->has_opaque_memory) {
    return false;
  }
  const loom_value_slice_t operands = loom_func_call_operands(call);
  for (uint16_t j = 0; j < callee_summary->parameter_count; ++j) {
    const bool reads = callee_summary->read_parameters[j];
    const bool writes = callee_summary->write_parameters[j];
    if (!reads && !writes) {
      continue;
    }
    uint16_t parameter = UINT16_MAX;
    bool internal = false;
    if (j >= operands.count ||
        !loom_kernel_launch_graph_trace_view_root(
            module, context->body_block, operands.values[j], &parameter,
            &internal, 0)) {
      return false;
    }
    if (internal) {
      continue;
    }
    if (parameter >= context->summary->parameter_count) {
      return false;
    }
    context->summary->read_parameters[parameter] |= reads;
    context->summary->write_parameters[parameter] |= writes;
    loom_launch_record_parameter_interval(
        context->summary, parameter,
        callee_summary->parameter_interval_known != NULL &&
            callee_summary->parameter_interval_known[j],
        callee_summary->parameter_interval_known != NULL
            ? callee_summary->parameter_interval_begin[j]
            : 0,
        callee_summary->parameter_interval_known != NULL
            ? callee_summary->parameter_interval_end[j]
            : 0);
    loom_launch_add_saturating(
        &context->summary->load_counts_by_parameter[parameter],
        callee_summary->load_counts_by_parameter[j]);
    loom_launch_add_saturating(
        &context->summary->store_counts_by_parameter[parameter],
        callee_summary->store_counts_by_parameter[j]);
  }
  loom_kernel_body_summary_t* summary = context->summary;
  // A contraction inside the callee is the caller's when the caller has none
  // of its own: its two parameters are placed like any other effect, and a
  // private staging buffer leaves the weight side unplaced. The loop itself
  // stays in the callee, so the ordinals the fused-loop builder would use
  // are not set; the builder refuses bodies that call.
  if (callee_summary->has_loop_contraction && !summary->has_loop_contraction) {
    uint16_t left = UINT16_MAX, right = UINT16_MAX;
    bool left_internal = false, right_internal = false;
    const bool placed =
        callee_summary->contraction_left_parameter < operands.count &&
        callee_summary->contraction_right_parameter < operands.count &&
        loom_kernel_launch_graph_trace_view_root(
            module, context->body_block,
            operands.values[callee_summary->contraction_left_parameter],
            &left, &left_internal, 0) &&
        loom_kernel_launch_graph_trace_view_root(
            module, context->body_block,
            operands.values[callee_summary->contraction_right_parameter],
            &right, &right_internal, 0) &&
        (left_internal || left < summary->parameter_count) &&
        (right_internal || right < summary->parameter_count);
    if (placed) {
      summary->has_loop_contraction = true;
      summary->contraction_loop_ordinal = UINT32_MAX;
      summary->contraction_left_parameter = left_internal ? UINT16_MAX : left;
      summary->contraction_right_parameter =
          right_internal ? UINT16_MAX : right;
      summary->contraction_row_varying |=
          callee_summary->contraction_row_varying;
      for (uint32_t mask = callee_summary->contraction_coordinate_args; mask;
           mask &= mask - 1) {
        const uint32_t argument = (uint32_t)__builtin_ctz(mask);
        summary->contraction_row_varying |=
            argument < operands.count &&
            loom_launch_follows_thread(module, operands.values[argument],
                                       LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH);
      }
      summary->contraction_count_known =
          callee_summary->contraction_count_known;
      summary->contraction_count = callee_summary->contraction_count;
      summary->contraction_lower = callee_summary->contraction_lower;
      summary->contraction_step = callee_summary->contraction_step;
      summary->contraction_cooperative |=
          callee_summary->contraction_cooperative;
      summary->contraction_activation_lane_indexed |=
          callee_summary->contraction_activation_lane_indexed;
      summary->contraction_body_straight =
          callee_summary->contraction_body_straight;
      summary->contraction_carries = callee_summary->contraction_carries;
    }
  }
  summary->loads += callee_summary->loads;
  summary->stores += callee_summary->stores;
  summary->scalar_load_count += callee_summary->scalar_load_count;
  summary->scalar_store_count += callee_summary->scalar_store_count;
  summary->has_vector_memory |= callee_summary->has_vector_memory;
  summary->reductions += callee_summary->reductions;
  summary->scans += callee_summary->scans;
  summary->dots += callee_summary->dots;
  summary->packed_dots += callee_summary->packed_dots;
  summary->gathers += callee_summary->gathers;
  summary->scatters += callee_summary->scatters;
  summary->activations += callee_summary->activations;
  summary->residual_adds += callee_summary->residual_adds;
  summary->activation_residuals += callee_summary->activation_residuals;
  summary->normalizations += callee_summary->normalizations;
  summary->normalization_epilogues +=
      callee_summary->normalization_epilogues;
  summary->reduction_feeds_rsqrt |= callee_summary->reduction_feeds_rsqrt;
  summary->exp_feeds_reduction |= callee_summary->exp_feeds_reduction;
  summary->has_matrix_operations |= callee_summary->has_matrix_operations;
  summary->has_barrier |= callee_summary->has_barrier;
  summary->has_collective |= callee_summary->has_collective;
  summary->has_atomic |= callee_summary->has_atomic;
  summary->workgroup_id_axes_mask |= callee_summary->workgroup_id_axes_mask;
  summary->workitem_id_axes_mask |= callee_summary->workitem_id_axes_mask;
  summary->loop_regions += callee_summary->loop_regions;
  summary->operation_count += callee_summary->operation_count;
  summary->quantization_ops += callee_summary->quantization_ops;
  summary->dequantization_ops += callee_summary->dequantization_ops;
  summary->dequant_pipelines += callee_summary->dequant_pipelines;
  summary->dequant_scale_loaded |= callee_summary->dequant_scale_loaded;
  summary->dequant_scale_constant |= callee_summary->dequant_scale_constant;
  summary->dequant_in_loop |= callee_summary->dequant_in_loop;
  summary->quant_pipelines += callee_summary->quant_pipelines;
  summary->quant_scale_loaded |= callee_summary->quant_scale_loaded;
  summary->quant_scale_constant |= callee_summary->quant_scale_constant;
  summary->quant_rounds |= callee_summary->quant_rounds;
  summary->quant_clamps |= callee_summary->quant_clamps;
  summary->quant_packs |= callee_summary->quant_packs;
  summary->routing_gathers += callee_summary->routing_gathers;
  summary->routing_scatters += callee_summary->routing_scatters;
  summary->selection_updates += callee_summary->selection_updates;
  summary->selection_chains += callee_summary->selection_chains;
  summary->routed_accumulations += callee_summary->routed_accumulations;
  // The callee's dots are its own; the caller adds them, the longest chain
  // and the decoded and scaled counts.
  summary->unrolled_dots += callee_summary->unrolled_dots;
  if (callee_summary->unrolled_dot_terms > summary->unrolled_dot_terms) {
    summary->unrolled_dot_terms = callee_summary->unrolled_dot_terms;
  }
  summary->unrolled_dot_decoded += callee_summary->unrolled_dot_decoded;
  summary->unrolled_dot_scaled_loaded +=
      callee_summary->unrolled_dot_scaled_loaded;
  summary->unrolled_dot_scaled_constant +=
      callee_summary->unrolled_dot_scaled_constant;
  ++summary->calls;
  return true;
}

// Summarizes a function's body over its entry arguments as parameters. A
// kernel and a function it calls are both summarized this way; |depth| counts
// the callees whose summaries enclose this one.
static iree_status_t loom_kernel_launch_graph_summarize_function(
    const loom_module_t* module, const loom_region_t* body,
    iree_arena_allocator_t* arena, uint8_t depth,
    loom_kernel_body_summary_t* out_summary) {
  *out_summary = (loom_kernel_body_summary_t){
      .structural_hash = UINT64_C(1469598103934665603),
  };
  if (!body || body->block_count == 0) {
    return iree_ok_status();
  }
  const loom_block_t* entry = loom_region_const_entry_block(body);
  const loom_op_t* terminator =
      entry && entry->op_count != 0 ? loom_block_const_last_op(entry) : NULL;
  out_summary->parameter_count = entry->arg_count;
  if (entry->arg_count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, entry->arg_count, sizeof(uint8_t),
                                  (void**)&out_summary->read_parameters));
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, entry->arg_count, sizeof(uint8_t),
                                  (void**)&out_summary->write_parameters));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(uint16_t),
        (void**)&out_summary->load_counts_by_parameter));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(bool),
        (void**)&out_summary->parameter_interval_known));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(int64_t),
        (void**)&out_summary->parameter_interval_begin));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(int64_t),
        (void**)&out_summary->parameter_interval_end));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(uint16_t),
        (void**)&out_summary->store_counts_by_parameter));
    memset(out_summary->read_parameters, 0, entry->arg_count);
    memset(out_summary->write_parameters, 0, entry->arg_count);
    memset(out_summary->parameter_interval_known, 0 ? 0 : 1, entry->arg_count);
    for (uint16_t i = 0; i < entry->arg_count; ++i) {
      out_summary->parameter_interval_begin[i] = INT64_MAX;
      out_summary->parameter_interval_end[i] = INT64_MIN;
    }
    memset(out_summary->load_counts_by_parameter, 0,
           entry->arg_count * sizeof(uint16_t));
    memset(out_summary->store_counts_by_parameter, 0,
           entry->arg_count * sizeof(uint16_t));
  }
  out_summary->single_block = body->block_count == 1 && terminator &&
                              loom_kernel_return_isa(terminator);
  out_summary->valid = true;

  iree_arena_allocator_t hash_arena;
  iree_arena_initialize(arena->block_pool, &hash_arena);
  uint8_t* loop_read_parameters = NULL;
  uint8_t* loop_write_parameters = NULL;
  if (entry->arg_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(uint8_t),
        (void**)&loop_read_parameters));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, entry->arg_count, sizeof(uint8_t),
        (void**)&loop_write_parameters));
    memset(loop_read_parameters, 0, entry->arg_count);
    memset(loop_write_parameters, 0, entry->arg_count);
  }
  loom_launch_summary_context_t context = {
      .module = module,
      .body_block = entry,
      .arena = arena,
      .summary = out_summary,
      .canonical =
          {
              .module = module,
              .arena = &hash_arena,
          },
      .loop_read_parameters = loop_read_parameters,
      .loop_write_parameters = loop_write_parameters,
      .callee_depth = depth,
  };
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < entry->arg_count && iree_status_is_ok(status); ++i) {
    uint64_t hash = loom_launch_hash_mix(UINT64_C(0x13198a2e03707344), i);
    hash = loom_launch_hash_mix(hash, loom_type_hash(loom_module_value_type(
                                          module, entry->arg_ids[i])));
    status = loom_launch_canonical_hash_insert(
        &context.canonical, (uint32_t)entry->arg_ids[i], hash);
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_launch_graph_summarize_region(&context, body);
  }
  if (iree_status_is_ok(status)) {
    // The chains merged from callees were added during the traversal.
    out_summary->selection_chains +=
        loom_launch_count_selection_chains(&context);
  }
  iree_arena_deinitialize(&hash_arena);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  for (uint16_t i = 0; i < entry->arg_count; ++i) {
    if (loop_read_parameters[i] && loop_write_parameters[i]) {
      out_summary->has_recurrent_update = true;
    }
  }
  const bool quantized = out_summary->dequant_pipelines != 0 ||
                         out_summary->quant_pipelines != 0;
  if (out_summary->has_matrix_operations) {
    if (quantized) {
      out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION;
    } else {
      out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_TILED_MATRIX;
    }
  } else if (out_summary->packed_dots || out_summary->dots) {
    if (quantized) {
      out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION;
    } else if (out_summary->packed_dots) {
      out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_PACKED_DOT;
    } else {
      out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_DOT;
    }
  } else if (out_summary->normalization_epilogues) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_NORMALIZATION;
  } else if (out_summary->reduction_feeds_rsqrt) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_REDUCTION_RSQRT;
  } else if (out_summary->exp_feeds_reduction) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_EXP_REDUCTION;
  } else if (out_summary->scans) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_SCAN;
  } else if (out_summary->reductions) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION;
  } else if (out_summary->scatters || out_summary->routing_scatters) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_SCATTER;
  } else if (out_summary->gathers) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_GATHER;
  } else if (out_summary->has_recurrent_update) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_RECURRENT;
  } else if (out_summary->activation_residuals) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ACTIVATION_RESIDUAL;
  } else if (out_summary->activations) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ACTIVATION;
  } else if (out_summary->normalizations) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_NORMALIZATION;
  } else if (out_summary->has_loop_contraction) {
    out_summary->idiom =
        quantized ? LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION
                  : LOOM_KERNEL_BODY_IDIOM_LOOP_CONTRACTION;
  } else if (out_summary->dequant_pipelines != 0 &&
             out_summary->quant_pipelines == 0) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_DEQUANTIZATION;
  } else if (out_summary->quant_pipelines != 0 &&
             out_summary->dequant_pipelines == 0) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_QUANTIZATION;
  } else if (out_summary->routing_gathers != 0 ||
             out_summary->routed_accumulations != 0) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ROUTING;
  } else if (out_summary->selection_chains != 0) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_TOP_K;
  } else if (!out_summary->has_opaque_memory &&
             (out_summary->stores || out_summary->has_vector_memory ||
              out_summary->workgroup_id_axes_mask != 0 ||
              out_summary->workitem_id_axes_mask != 0) &&
             !out_summary->has_atomic && !out_summary->has_async) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE;
  }
  return iree_ok_status();
}

static iree_status_t loom_kernel_launch_graph_summarize_kernel_body(
    const loom_module_t* module, const loom_op_t* kernel_op,
    iree_arena_allocator_t* arena, loom_kernel_body_summary_t* out_summary) {
  if (!kernel_op || !loom_kernel_def_isa(kernel_op)) {
    return iree_ok_status();
  }
  const loom_func_like_t kernel = loom_func_like_const_cast(module, kernel_op);
  if (!loom_func_like_isa(kernel)) {
    return iree_ok_status();
  }
  return loom_kernel_launch_graph_summarize_function(
      module, loom_kernel_def_body(kernel_op), arena, 0, out_summary);
}

iree_status_t loom_kernel_body_summary_build(
    const loom_module_t* module, const loom_op_t* kernel_op,
    iree_arena_allocator_t* arena, loom_kernel_body_summary_t* out_summary) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(kernel_op);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_summary);
  return loom_kernel_launch_graph_summarize_kernel_body(module, kernel_op,
                                                        arena, out_summary);
}

bool loom_kernel_body_summary_is_fusion_safe(
    const loom_kernel_body_summary_t* summary) {
  return summary && summary->valid && summary->single_block &&
         !summary->has_opaque_memory && !summary->has_atomic &&
         !summary->has_async && !summary->has_cluster &&
         !summary->has_dynamic_workgroup_storage;
}

bool loom_kernel_fusion_contracts_match(const loom_module_t* module,
                                        const loom_op_t* a,
                                        const loom_op_t* b) {
  const loom_func_like_t first = loom_func_like_const_cast(module, a);
  const loom_func_like_t second = loom_func_like_const_cast(module, b);
  const loom_symbol_ref_t ta = loom_func_like_target(first);
  const loom_symbol_ref_t tb = loom_func_like_target(second);
  if (ta.module_id != tb.module_id || ta.symbol_id != tb.symbol_id) {
    if (!loom_symbol_ref_is_valid(ta) || !loom_symbol_ref_is_valid(tb) ||
        ta.module_id || tb.module_id || ta.symbol_id >= module->symbols.count ||
        tb.symbol_id >= module->symbols.count) {
      return false;
    }
    const loom_op_t* lhs = module->symbols.entries[ta.symbol_id].defining_op;
    const loom_op_t* rhs = module->symbols.entries[tb.symbol_id].defining_op;
    if (!lhs || !rhs || lhs->kind != rhs->kind ||
        lhs->attribute_count != rhs->attribute_count) {
      return false;
    }
    // Independently linked concrete records have distinct self symbols.
    // Compare every semantic field and never equate unresolved declarations.
    const loom_target_like_vtable_t* target =
        loom_op_vtable(module, lhs)->target_like;
    if (!target || !target->descriptor || lhs->region_count ||
        rhs->region_count || lhs->operand_count || rhs->operand_count) {
      return false;
    }
    for (uint16_t i = 0; i < lhs->attribute_count; ++i) {
      if (i == target->symbol_attr_index) {
        continue;
      }
      if (!loom_attribute_equal(&loom_op_const_attrs(lhs)[i],
                                &loom_op_const_attrs(rhs)[i])) {
        return false;
      }
    }
  }
  const loom_parameterized_attr_array_t ra = loom_func_like_requires(first);
  const loom_parameterized_attr_array_t rb = loom_func_like_requires(second);
  if (ra.count != rb.count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < ra.count; ++i) {
    if (!loom_attribute_equal(&ra.values[i], &rb.values[i])) {
      return false;
    }
  }
  uint16_t na = 0, nb = 0;
  loom_func_like_predicates(first, &na);
  loom_func_like_predicates(second, &nb);
  return (uint32_t)na + nb <= UINT16_MAX;
}

// Project caller facts once per reference. A distinct SSA value alone is
// insufficient to prove that two external bindings have disjoint storage.
static loom_view_region_t loom_launch_storage(
    const loom_value_fact_table_t* facts, loom_value_id_t id) {
  const loom_value_facts_t value = loom_value_fact_table_lookup(facts, id);
  loom_value_fact_buffer_reference_t buffer = {0};
  loom_value_fact_view_reference_t view = {0};
  if (loom_value_facts_query_buffer_reference(&facts->context, value,
                                              &buffer)) {
    return (loom_view_region_t){
        .root_value_id =
            loom_value_fact_buffer_reference_resolve_root_value(buffer, id),
        .alias_scope_id = buffer.alias_scope_id,
        .memory_space = buffer.memory_space,
        .origin = buffer.origin,
        .restrict_access = buffer.restrict_access};
  }
  if (loom_value_facts_query_view_reference(&facts->context, value, &view)) {
    return (loom_view_region_t){
        .root_value_id =
            loom_value_fact_view_reference_resolve_root_value(view, id),
        .alias_scope_id = view.alias_scope_id,
        .memory_space = view.memory_space,
        .origin = view.origin,
        .restrict_access = view.restrict_access};
  }
  return (loom_view_region_t){
      .root_value_id = id,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE};
}

static bool loom_launch_flat_size(uint32_t x, uint32_t y, uint32_t z,
                                  uint32_t* flat) {
  const uint64_t xy = (uint64_t)x * y;
  if (!xy || !z || xy > UINT32_MAX / z) {
    return false;
  }
  *flat = (uint32_t)xy * z;
  return true;
}

static bool loom_launch_endpoint_argument_equal(
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_memory_endpoint_t* producer,
    const loom_kernel_memory_endpoint_t* consumer) {
  return producer->parameter < first->arguments.count &&
         consumer->parameter < second->arguments.count &&
         first->arguments.values[producer->parameter] ==
             second->arguments.values[consumer->parameter];
}

// True when the two bodies read the same activation elements in every
// iteration of their loops: an activation the induction alone selects in
// both, or one whose linear forms agree.
static bool loom_launch_activation_forms_agree(
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second) {
  const loom_kernel_body_summary_t* p = &first->body;
  const loom_kernel_body_summary_t* q = &second->body;
  if (!p->contraction_activation_lane_indexed &&
      !q->contraction_activation_lane_indexed) {
    return true;
  }
  if (!p->contraction_activation_affine_known ||
      !q->contraction_activation_affine_known ||
      p->contraction_activation_index_count !=
          q->contraction_activation_index_count) {
    return false;
  }
  if (!loom_launch_affine_forms_equal(
          first, &p->contraction_activation_offset, second,
          &q->contraction_activation_offset)) {
    return false;
  }
  for (uint8_t i = 0; i < p->contraction_activation_index_count; ++i) {
    if (!loom_launch_affine_forms_equal(
            first, &p->contraction_activation_indices[i], second,
            &q->contraction_activation_indices[i])) {
      return false;
    }
  }
  return true;
}

// True when the two contractions of a shared projection may run as one loop:
// the same workgroup size, so a lane computes the same row of both, loops
// of the same constant bounds and step whose bodies are straight-line and
// only load and compute, and either the same grid or one-dimensional grids,
// where the workgroups the two launches share run the fused loop and the
// rest run the larger projection alone.
static bool loom_launch_loops_fuse(const loom_kernel_launch_site_t* first,
                                   const loom_kernel_launch_site_t* second,
                                   const loom_target_workgroup_size_t* a,
                                   const loom_target_workgroup_size_t* b) {
  const loom_kernel_body_summary_t* p = &first->body;
  const loom_kernel_body_summary_t* q = &second->body;
  const loom_target_dispatch_workgroup_count_t ga = first->workgroup_count;
  const loom_target_dispatch_workgroup_count_t gb = second->workgroup_count;
  const bool same_grid =
      ga.x == gb.x && ga.y == gb.y && ga.z == gb.z;
  const bool one_dimensional =
      ga.y == 1 && ga.z == 1 && gb.y == 1 && gb.z == 1;
  // The loops may carry different numbers of values, as a loop that already
  // fused two projections carries two accumulators; the fused loop carries
  // them all, within what a candidate can bind.
  // The fused loop hands the first body's activation load to the second.
  // The second reads the same element when the induction variable alone
  // selects it, or, for an activation strided by a launch coordinate, when
  // the two loads name the same linear form over the induction, the
  // coordinates and the arguments the launches share.
  const bool activation_agrees =
      loom_launch_activation_forms_agree(first, second);
  return p->calls == 0 && q->calls == 0 &&
         p->contraction_loop_ordinal != UINT32_MAX &&
         q->contraction_loop_ordinal != UINT32_MAX &&
         p->contraction_count_known && q->contraction_count_known &&
         p->contraction_count == q->contraction_count &&
         p->contraction_lower == q->contraction_lower &&
         p->contraction_step == q->contraction_step &&
         activation_agrees &&
         (uint32_t)p->contraction_carries + q->contraction_carries <=
             LOOM_KERNEL_FUSION_MAX_FORWARDS &&
         p->contraction_body_straight && q->contraction_body_straight &&
         a->x == b->x && a->y == b->y && a->z == b->z &&
         (same_grid || one_dimensional);
}

// True when two independent contractions are projections of one activation:
// each reads it as the sequence indexed by the induction variable alone, the
// two read the same actual argument, and they reduce the same dimension.
// Their grids may differ; a projection's output geometry is its own.
static bool loom_launch_pair_shared_projection(
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second) {
  if (!first->body.has_loop_contraction ||
      !second->body.has_loop_contraction ||
      !first->body.contraction_row_varying ||
      !second->body.contraction_row_varying ||
      first->body.contraction_left_parameter >= first->arguments.count ||
      second->body.contraction_left_parameter >= second->arguments.count) {
    return false;
  }
  if (first->arguments.values[first->body.contraction_left_parameter] !=
      second->arguments.values[second->body.contraction_left_parameter]) {
    return false;
  }
  return first->body.contraction_count_known ==
             second->body.contraction_count_known &&
         (!first->body.contraction_count_known ||
          first->body.contraction_count == second->body.contraction_count);
}

// True when |producer| and |consumer| address the same footprint in every
// lane of a pair. The hashes must agree on the projection, the indices and
// the element shape, both views must root at the same actual argument, and
// every scalar argument the indices or the projection read must be the same
// actual argument in both launches. The canonical hashes identify an entry
// argument by its ordinal alone, so the last condition is what tells two
// offsets passed to the same parameter apart.
static bool loom_launch_endpoints_agree(
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_memory_endpoint_t* producer,
    const loom_kernel_memory_endpoint_t* consumer) {
  if (producer->element != consumer->element ||
      producer->element_count != consumer->element_count ||
      producer->vector != consumer->vector || producer->masked ||
      consumer->masked ||
      !loom_launch_endpoint_argument_equal(first, second, producer,
                                            consumer)) {
    return false;
  }
  // The same footprint: the same canonical layout with the same actual
  // argument behind every index argument, or the same linear form, which
  // spells the equality of differently written index expressions.
  if (producer->affine_known && consumer->affine_known &&
      producer->affine_index_count == consumer->affine_index_count) {
    if (!loom_launch_affine_forms_equal(first, &producer->affine_offset,
                                        second, &consumer->affine_offset)) {
      return false;
    }
    for (uint8_t i = 0; i < producer->affine_index_count; ++i) {
      if (!loom_launch_affine_forms_equal(
              first, &producer->affine_indices[i], second,
              &consumer->affine_indices[i])) {
        return false;
      }
    }
    return true;
  }
  if (producer->layout_hash != consumer->layout_hash ||
      !producer->index_arguments_known || !consumer->index_arguments_known ||
      producer->index_argument_mask != consumer->index_argument_mask) {
    return false;
  }
  for (uint64_t mask = producer->index_argument_mask, ordinal = 0;
       mask != 0; ++ordinal, mask >>= 1) {
    if (!(mask & 1)) {
      continue;
    }
    if (ordinal >= first->arguments.count ||
        ordinal >= second->arguments.count ||
        first->arguments.values[ordinal] != second->arguments.values[ordinal]) {
      return false;
    }
  }
  return true;
}

// Pairs every parameter load of the consumer with a distinct parameter load
// of the producer that addresses the same footprint, so that the fused
// workgroup reads each one once. Nothing is paired unless this covers every
// parameter load of both bodies and none of their buffers is written: a load
// only one body performs gives the sequential form no proven benefit.
static bool loom_launch_pair_shared_loads(
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    loom_kernel_launch_fusion_candidate_t* out) {
  out->shared_load_count = 0;
  const loom_kernel_launch_site_t* sites[2] = {first, second};
  uint16_t load_count = 0;
  for (int k = 0; k < 2; ++k) {
    const loom_kernel_body_summary_t* body = &sites[k]->body;
    uint16_t loads = 0;
    for (uint16_t i = 0; i < body->memory_endpoint_count; ++i) {
      const loom_kernel_memory_endpoint_t* endpoint =
          &body->memory_endpoints[i];
      if (!endpoint->store) {
        // A masked load runs for some lanes only; its producer twin need
        // not guard the same ones.
        if (endpoint->masked) {
          return false;
        }
        ++loads;
      }
    }
    // Every parameter load must be a recorded, unmasked endpoint.
    if (body->memory_endpoints_overflow || loads != body->loads) {
      return false;
    }
    if (k == 0) {
      load_count = loads;
    } else if (loads == 0 || loads != load_count) {
      return false;
    }
  }
  if (load_count > LOOM_KERNEL_FUSION_MAX_FORWARDS) {
    return false;
  }
  bool used[LOOM_KERNEL_LAUNCH_GRAPH_MAX_ENDPOINTS] = {false};
  for (uint16_t q = 0; q < second->body.memory_endpoint_count; ++q) {
    const loom_kernel_memory_endpoint_t* consumer =
        &second->body.memory_endpoints[q];
    if (consumer->store) {
      continue;
    }
    const loom_kernel_memory_endpoint_t* producer = NULL;
    for (uint16_t p = 0; p < first->body.memory_endpoint_count; ++p) {
      const loom_kernel_memory_endpoint_t* candidate =
          &first->body.memory_endpoints[p];
      if (candidate->store || used[p] ||
          candidate->parameter >= first->body.parameter_count ||
          first->body.write_parameters[candidate->parameter] ||
          !loom_launch_endpoints_agree(first, second, candidate, consumer)) {
        continue;
      }
      used[p] = true;
      producer = candidate;
      break;
    }
    if (producer == NULL ||
        consumer->parameter >= second->body.parameter_count ||
        second->body.write_parameters[consumer->parameter]) {
      return false;
    }
    loom_kernel_forward_binding_t* binding =
        &out->shared_load[out->shared_load_count++];
    *binding = (loom_kernel_forward_binding_t){
        .producer_ordinal = producer->ordinal,
        .consumer_ordinal = consumer->ordinal,
        .producer_parameter = producer->parameter,
        .consumer_parameter = consumer->parameter,
        .layout_hash = producer->layout_hash,
        .element_count = consumer->element_count,
        .byte_count = consumer->byte_count,
    };
  }
  return out->shared_load_count != 0;
}

void loom_kernel_launch_classify_pair(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    loom_kernel_launch_fusion_candidate_t* out) {
  *out = (loom_kernel_launch_fusion_candidate_t){
      .intermediate_value = LOOM_VALUE_ID_INVALID,
      .producer_write_argument = UINT16_MAX,
      .consumer_read_argument = UINT16_MAX};
  const loom_kernel_launch_site_t* sites[2] = {first, second};
  uint32_t grids[2], threads[2];
  for (int k = 0; k < 2; k++) {
    const loom_kernel_launch_site_t* site = sites[k];
    const loom_kernel_body_summary_t* body = &site->body;
    if (!body->valid) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_UNAVAILABLE;
      return;
    }
    if (!body->single_block) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_NOT_SINGLE_BLOCK;
      return;
    }
    if (body->has_opaque_memory) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OPAQUE_MEMORY;
      return;
    }
    if (!loom_kernel_body_summary_is_fusion_safe(body)) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_UNSUPPORTED_EFFECT;
      return;
    }
    const loom_target_dispatch_workgroup_count_t g = site->workgroup_count;
    const loom_target_workgroup_size_t size = site->workgroup_size;
    if (!site->has_static_geometry || site->config_parameter_count ||
        site->workloads.count ||
        !loom_launch_flat_size(g.x, g.y, g.z, &grids[k]) ||
        !loom_launch_flat_size(size.x, size.y, size.z, &threads[k])) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH;
      return;
    }
    if (body->parameter_count != site->arguments.count) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH;
      return;
    }
    bool memory = false;
    for (uint16_t i = 0; i < body->parameter_count; ++i) {
      memory |= body->write_parameters[i] || body->read_parameters[i];
    }
    if (!memory) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_DEPENDENCY;
      return;
    }
  }
  if ((uint32_t)first->arguments.count + second->arguments.count > UINT16_MAX) {
    out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_REPLACEMENT_LIMIT;
    return;
  }
  uint32_t conflicts = 0;
  for (uint16_t i = 0; i < first->arguments.count; ++i) {
    const bool write_a = first->body.write_parameters[i];
    if (!write_a && !first->body.read_parameters[i]) {
      continue;
    }
    const loom_value_id_t a = first->arguments.values[i];
    const loom_view_region_t lhs = loom_launch_storage(facts, a);
    for (uint16_t j = 0; j < second->arguments.count; ++j) {
      const bool write_b = second->body.write_parameters[j];
      if (!write_b && (!write_a || !second->body.read_parameters[j])) {
        continue;
      }
      const loom_value_id_t b = second->arguments.values[j];
      const loom_view_region_t rhs = loom_launch_storage(facts, b);
      if (loom_view_region_roots_are_disjoint(&lhs, &rhs) ||
          (lhs.root_value_id != rhs.root_value_id &&
           loom_value_fact_restrict_accesses_are_independent(
               lhs.restrict_access, rhs.restrict_access))) {
        continue;
      }
      // One buffer, but the two bodies may touch disjoint bytes of it: a
      // write to one range neither feeds nor conflicts with an access to
      // another. Unknown ranges keep the conflict.
      if (lhs.root_value_id == rhs.root_value_id &&
          loom_launch_accesses_are_disjoint(facts, first, i, second, j)) {
        continue;
      }
      ++conflicts;
      if (write_a && second->body.read_parameters[j] && !write_b &&
          lhs.root_value_id == rhs.root_value_id) {
        out->producer_write_argument = i;
        out->consumer_read_argument = j;
        out->intermediate_value = a;
        out->intermediate_allocation =
            loom_launch_private_intermediate_allocation(
                module, first, second, a, b, &out->intermediate_bytes,
                &out->intermediate_alignment);
      }
    }
  }
  if (out->intermediate_value != LOOM_VALUE_ID_INVALID) {
    const loom_target_workgroup_size_t a = first->workgroup_size,
                                       b = second->workgroup_size;
    const loom_kernel_lane_access_t producer = first->body.output;
    const loom_kernel_lane_access_t consumer = second->body.input;
    const bool single = grids[0] == 1 && threads[0] == 1;
    // Identical dispatch-x addressing is injective for a dense 1-D view.
    // Local IDs repeat across workgroups. Any other conflicting access
    // still requires the original synchronization boundary. A store whose
    // value is workgroup-uniform needs no addressing proof within a single
    // workgroup: every lane holds the value any lane would reload, which is
    // how a reduction result stored at one element reaches its consumer.
    // A permuted consumer index is a lane-to-lane exchange, not a forward.
    if (producer.index != LOOM_KERNEL_LANE_INDEX_UNKNOWN &&
        producer.index == consumer.index &&
        producer.permute == LOOM_KERNEL_LANE_PERMUTE_NONE &&
        consumer.permute == LOOM_KERNEL_LANE_PERMUTE_NONE &&
        producer.element == consumer.element &&
        producer.parameter == out->producer_write_argument &&
        consumer.parameter == out->consumer_read_argument &&
        first->arguments.values[producer.parameter] ==
            second->arguments.values[consumer.parameter] &&
        first->body.calls == 0 && second->body.calls == 0 &&
        first->body.scalar_store_count == 1 && first->body.stores == 1 &&
        second->body.scalar_load_count == 1 && second->body.loads == 1 &&
        (single || (conflicts == 1 &&
                    !first->body.read_parameters[producer.parameter])) &&
        a.x == b.x && a.y == 1 && b.y == 1 && a.z == 1 && b.z == 1 &&
        first->workgroup_count.x == grids[0] &&
        second->workgroup_count.x == grids[1] && grids[0] == grids[1] &&
        (single || producer.index == LOOM_KERNEL_LANE_INDEX_GLOBAL_X ||
         (grids[0] == 1 &&
          (producer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X ||
           first->body.output_uniform)))) {
      out->kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL;
      out->scope = LOOM_KERNEL_DEPENDENCY_WORKITEM;
      out->exchange = LOOM_KERNEL_EXCHANGE_REGISTER;
      out->legal = true;
      return;
    }
    // General register forwarding: pair every consumer load whose actual
    // argument is written by the producer with the unique producer store
    // having the same canonical multidimensional footprint. Scalar and
    // vector forms share this proof when both geometries are identical.
    // A callee's accesses are not endpoints; a body that calls into one
    // keeps its launch boundary for the accesses a forwarding would replace.
    if (grids[0] == grids[1] && threads[0] == threads[1] && a.x == b.x &&
        a.y == b.y && a.z == b.z && first->workgroup_count.x == grids[0] &&
        second->workgroup_count.x == grids[1] &&
        first->body.calls == 0 && second->body.calls == 0 &&
        !first->body.memory_endpoints_overflow &&
        !second->body.memory_endpoints_overflow &&
        first->body.memory_endpoint_count != 0 &&
        second->body.memory_endpoint_count != 0) {
      bool any_masked = false;
      for (uint16_t i = 0; i < first->body.memory_endpoint_count; ++i) {
        any_masked |= first->body.memory_endpoints[i].masked;
      }
      for (uint16_t i = 0; i < second->body.memory_endpoint_count; ++i) {
        any_masked |= second->body.memory_endpoints[i].masked;
      }
      bool all_forwarded = !any_masked;
      bool any_vector = false;
      loom_kernel_forward_binding_t bindings[LOOM_KERNEL_FUSION_MAX_FORWARDS];
      uint16_t binding_count = 0;
      if (all_forwarded) {
        for (uint16_t q = 0; q < second->body.memory_endpoint_count; ++q) {
          const loom_kernel_memory_endpoint_t* consumer =
              &second->body.memory_endpoints[q];
          bool depends_on_producer = false;
          for (uint16_t p = 0; p < first->arguments.count; ++p) {
            if (!first->body.write_parameters[p]) {
              continue;
            }
            if (p < first->arguments.count &&
                consumer->parameter < second->arguments.count &&
                first->arguments.values[p] ==
                    second->arguments.values[consumer->parameter]) {
              depends_on_producer = true;
              break;
            }
          }
          if (!depends_on_producer) {
            continue;
          }
          if (consumer->store) {
            // The consumer writes a buffer the producer also writes. With the
            // launch boundary gone, this workitem's store interleaves with
            // other workitems' producer stores to the same buffer, and the
            // original program's final contents are not preserved. Keep the
            // synchronization boundary.
            all_forwarded = false;
            break;
          }
          const loom_kernel_memory_endpoint_t* producer = NULL;
          for (uint16_t p = 0; p < first->body.memory_endpoint_count; ++p) {
            const loom_kernel_memory_endpoint_t* candidate =
                &first->body.memory_endpoints[p];
            if (!candidate->store || candidate->masked ||
                !loom_launch_endpoints_agree(first, second, candidate,
                                             consumer)) {
              continue;
            }
            if (producer != NULL) {
              producer = NULL;
              break;
            }
            producer = candidate;
          }
          if (producer == NULL) {
            all_forwarded = false;
            break;
          }
          // A store and a load that both address one constant element meet in
          // every lane. Forwarding then hands each lane its own stored value,
          // which is the reloaded value only when the store is workgroup-
          // uniform; otherwise the original's reload picks a winner.
          if (threads[0] > 1 && !producer->lane_varying_index &&
              !consumer->lane_varying_index && !producer->uniform_value) {
            all_forwarded = false;
            break;
          }
          any_vector |= consumer->vector || producer->vector;
          if (binding_count == LOOM_KERNEL_FUSION_MAX_FORWARDS) {
            all_forwarded = false;
            break;
          }
          bindings[binding_count++] = (loom_kernel_forward_binding_t){
              .producer_ordinal = producer->ordinal,
              .consumer_ordinal = consumer->ordinal,
              .producer_parameter = producer->parameter,
              .consumer_parameter = consumer->parameter,
              .layout_hash = producer->layout_hash,
              .element_count = consumer->element_count,
              .byte_count = consumer->byte_count,
          };
        }
      }
      // Multiple consumer loads may share one producer store: forwarding the
      // same SSA value to each load is the redundant-load elimination. Only
      // an ambiguous producer *store* footprint is unsafe; duplicate consumer
      // loads of one store are intentionally retained as separate bindings.
      // A single scalar binding is as sound as several: the geometry is
      // identical, the footprint matches, every other read of a producer-
      // written buffer is bound and the consumer stores into none of them.
      // It is what lets a consumer with its own bias, scale or residual
      // loads keep an epilogue in registers.
      if (all_forwarded && binding_count != 0) {
        out->kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL;
        out->scope = LOOM_KERNEL_DEPENDENCY_WORKITEM;
        out->exchange = any_vector ? LOOM_KERNEL_EXCHANGE_VECTOR_REGISTER
                                   : LOOM_KERNEL_EXCHANGE_REGISTER;
        out->legal = true;
        out->forward_count = binding_count;
        for (uint16_t i = 0; i < binding_count; ++i) {
          out->forward[i] = bindings[i];
        }
        out->producer_write_argument = bindings[0].producer_parameter;
        out->consumer_read_argument = bindings[0].consumer_parameter;
        out->intermediate_value =
            first->arguments.values[bindings[0].producer_parameter];
        return;
      }
    }
    if (grids[0] != 1 || grids[1] != 1 || a.x != b.x || a.y != b.y ||
        a.z != b.z) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT;
      out->scope = LOOM_KERNEL_DEPENDENCY_GRID;
      return;
    }
    const bool scalar_broadcast =
        !producer.vector && !consumer.vector &&
        (producer.element == LOOM_SCALAR_TYPE_I32 ||
         producer.element == LOOM_SCALAR_TYPE_F32) &&
        first->body.scalar_store_count == 1 && first->body.stores == 1 &&
        second->body.scalar_load_count == 1 && second->body.loads == 1;
    const bool vector_broadcast =
        producer.vector && consumer.vector && producer.vector_rank == 1 &&
        consumer.vector_rank == 1 && producer.element_count != 0 &&
        producer.element_count == consumer.element_count &&
        producer.view_hash == consumer.view_hash &&
        producer.access_hash == consumer.access_hash &&
        first->body.scalar_store_count == 0 && first->body.stores == 1 &&
        second->body.scalar_load_count == 0 && second->body.loads == 1;
    out->broadcasts_first =
        conflicts == 1 && threads[0] > 1 && a.y == 1 && a.z == 1 &&
        (producer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X ||
         producer.index == LOOM_KERNEL_LANE_INDEX_GLOBAL_X) &&
        consumer.index == LOOM_KERNEL_LANE_INDEX_ZERO &&
        producer.element == consumer.element &&
        (scalar_broadcast || vector_broadcast) &&
        producer.parameter == out->producer_write_argument &&
        consumer.parameter == out->consumer_read_argument &&
        first->arguments.values[producer.parameter] ==
            second->arguments.values[consumer.parameter] &&
        !first->body.read_parameters[producer.parameter];
    // A permuted exchange: the producer writes lane i's element and the
    // consumer reads the element of a permuted lane. A reversal permutes the
    // lane range only when its constant is the last lane; an xor permutes a
    // power-of-two range only below the width.
    const bool permute_permutes_range =
        consumer.permute == LOOM_KERNEL_LANE_PERMUTE_REVERSE
            ? consumer.permute_offset + 1 == threads[0]
        : consumer.permute == LOOM_KERNEL_LANE_PERMUTE_INDEX
            // A gather, not a permutation: every source lane must exist.
            ? consumer.permute_offset != 0 &&
                  consumer.permute_offset <= threads[0]
            : consumer.permute == LOOM_KERNEL_LANE_PERMUTE_XOR &&
                  consumer.permute_offset < threads[0] &&
                  threads[0] != 0 && (threads[0] & (threads[0] - 1)) == 0;
    out->permutes_first =
        conflicts == 1 && threads[0] > 1 && a.y == 1 && a.z == 1 &&
        producer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X &&
        consumer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X &&
        consumer.permute != LOOM_KERNEL_LANE_PERMUTE_NONE &&
        permute_permutes_range && producer.element == consumer.element &&
        (scalar_broadcast || vector_broadcast) &&
        producer.parameter == out->producer_write_argument &&
        consumer.parameter == out->consumer_read_argument &&
        first->arguments.values[producer.parameter] ==
            second->arguments.values[consumer.parameter] &&
        !first->body.read_parameters[producer.parameter];
    out->scope = threads[0] == 1 ? LOOM_KERNEL_DEPENDENCY_WORKITEM
                                 : LOOM_KERNEL_DEPENDENCY_WORKGROUP;
    out->kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL;
  } else {
    if (conflicts) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_ALIAS_CONFLICT;
      return;
    }
    if (grids[0] > UINT32_MAX - grids[1]) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH;
      return;
    }
    if (threads[0] != threads[1]) {
      const loom_kernel_body_summary_t* guarded =
          &sites[threads[0] < threads[1] ? 0 : 1]->body;
      if (guarded->has_barrier || guarded->has_collective) {
        out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT;
        return;
      }
    }
    // Two independent maps may share their loads only when the actual
    // handle and every coordinate agree. A shared allocation alone is
    // insufficient, and so is a matching footprint whose index reads a
    // scalar argument the two launches pass differently.
    const loom_target_workgroup_size_t a = first->workgroup_size,
                                       b = second->workgroup_size;
    const loom_target_dispatch_workgroup_count_t ga = first->workgroup_count,
                                                 gb = second->workgroup_count;
    if (a.x == b.x && a.y == b.y && a.z == b.z && ga.x == gb.x &&
        ga.y == gb.y && ga.z == gb.z &&
        // Collectives in either body are fine: the fused workgroup runs
        // both bodies in sequence and each collective converges on its own.
        // An explicit barrier keeps the pair on the combined grid, where
        // each workgroup places its own rendezvous.
        !first->body.has_barrier && !second->body.has_barrier &&
        first->body.calls == 0 && second->body.calls == 0 &&
        loom_launch_pair_shared_loads(first, second, out)) {
      out->exchange = LOOM_KERNEL_EXCHANGE_SHARED_LOAD;
    }
    out->shared_projection = loom_launch_pair_shared_projection(first, second);
    if (out->shared_projection &&
        loom_launch_loops_fuse(first, second, &a, &b)) {
      out->exchange = LOOM_KERNEL_EXCHANGE_FUSED_LOOPS;
    }
    out->scope = LOOM_KERNEL_DEPENDENCY_INDEPENDENT;
    out->kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL;
  }
  out->legal = true;
}

iree_status_t loom_kernel_launch_graph_build(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    iree_arena_allocator_t* arena, loom_kernel_launch_graph_t* out_graph) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_graph);
  *out_graph = (loom_kernel_launch_graph_t){.module = module};

  // First pass: count launch sites.
  iree_host_size_t site_capacity = 0;
  loom_block_t* module_block = loom_module_block(module);
  loom_op_t* module_op = NULL;
  loom_block_for_each_op(module_block, module_op) {
    const loom_func_like_t function =
        loom_func_like_const_cast(module, module_op);
    if (!loom_func_like_isa(function)) {
      continue;
    }
    loom_region_t* body = loom_func_like_body(function);
    if (!body) {
      continue;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(body, block) {
      loom_op_t* op = NULL;
      loom_block_for_each_op(block, op) {
        if (loom_kernel_launch_isa(op)) {
          ++site_capacity;
        }
      }
    }
  }
  if (site_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, site_capacity,
                                                   sizeof(*out_graph->sites),
                                                   (void**)&out_graph->sites));
  }

  if (!site_capacity) {
    return iree_ok_status();
  }
  loom_kernel_body_summary_t* summaries = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, module->symbols.count, sizeof(*summaries), (void**)&summaries));
  memset(summaries, 0, module->symbols.count * sizeof(*summaries));
  // Second pass: collect launch sites in function/block order.
  loom_block_for_each_op(module_block, module_op) {
    const loom_func_like_t function =
        loom_func_like_const_cast(module, module_op);
    if (!loom_func_like_isa(function)) {
      continue;
    }
    loom_region_t* body = loom_func_like_body(function);
    if (!body) {
      continue;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(body, block) {
      loom_op_t* op = NULL;
      loom_block_for_each_op(block, op) {
        if (!loom_kernel_launch_isa(op)) {
          continue;
        }
        loom_kernel_launch_site_t* site =
            &out_graph->sites[out_graph->site_count++];
        *site = (loom_kernel_launch_site_t){
            .launch_op = op,
            .parent_block = block,
            .parent_function_op = module_op,
            .callee = loom_kernel_launch_callee(op),
            .workloads = loom_kernel_launch_workloads(op),
            .arguments = loom_kernel_launch_arguments(op),
        };
        if (loom_symbol_ref_is_valid(site->callee) &&
            site->callee.module_id == 0 &&
            site->callee.symbol_id < module->symbols.count) {
          loom_op_t* defining_op =
              module->symbols.entries[site->callee.symbol_id].defining_op;
          if (defining_op && loom_kernel_def_isa(defining_op)) {
            site->kernel_def_op = defining_op;
            site->config_parameter_count =
                loom_kernel_workload_arg_ids(module, defining_op).count;
            loom_kernel_body_summary_t* summary =
                &summaries[site->callee.symbol_id];
            if (!summary->valid) {
              IREE_RETURN_IF_ERROR(loom_kernel_body_summary_build(
                  module, defining_op, arena, summary));
            }
            site->body = *summary;
            if (loom_kernel_def_static_workgroup_count(
                    module, defining_op, &site->workgroup_count) &&
                loom_kernel_def_static_workgroup_size(module, defining_op,
                                                      &site->workgroup_size)) {
              site->has_static_geometry = true;
            }
          }
        }
      }
    }
  }

  if (site_capacity > UINT32_MAX / LOOM_KERNEL_LAUNCH_MAX_DISTANCE) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "launch window exceeds site ordinal capacity");
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, site_capacity * LOOM_KERNEL_LAUNCH_MAX_DISTANCE,
      sizeof(*out_graph->candidates), (void**)&out_graph->candidates));
  uint32_t independent = 0;
  for (uint32_t i = 1; i < out_graph->site_count; ++i) {
    const loom_kernel_launch_site_t* prev = &out_graph->sites[i - 1];
    const loom_kernel_launch_site_t* b = &out_graph->sites[i];
    const uint32_t window = loom_kernel_launch_window_advance(
        independent, prev->parent_block == b->parent_block &&
                         prev->launch_op->next_op == b->launch_op);
    independent = 0;
    for (uint32_t d = 1; d <= LOOM_KERNEL_LAUNCH_MAX_DISTANCE; ++d) {
      const uint32_t bit = 1u << (d - 1);
      if (!(window & bit)) {
        continue;
      }
      const loom_kernel_launch_site_t* a = &out_graph->sites[i - d];
      loom_kernel_launch_fusion_candidate_t* candidate =
          &out_graph->candidates[out_graph->candidate_count++];
      loom_kernel_launch_classify_pair(module, facts, a, b, candidate);
      if (candidate->legal && !loom_kernel_fusion_contracts_match(
                                  module, a->kernel_def_op, b->kernel_def_op)) {
        candidate->legal = false;
        candidate->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH;
      }
      if (candidate->legal &&
          candidate->scope == LOOM_KERNEL_DEPENDENCY_INDEPENDENT) {
        independent |= bit;
      }
      candidate->first_site_ordinal = i - d;
      candidate->second_site_ordinal = i;
    }
  }
  return iree_ok_status();
}
