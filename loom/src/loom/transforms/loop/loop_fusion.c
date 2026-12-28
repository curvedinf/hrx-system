// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/loop/loop_fusion.h"

#include "loom/analysis/availability.h"
#include "loom/analysis/loop_domain.h"
#include "loom/analysis/view_regions.h"
#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/function_version.h"
#include "loom/util/reference_facts.h"

//===----------------------------------------------------------------------===//
// Statistics
//===----------------------------------------------------------------------===//

#define LOOM_LOOP_FUSION_STATISTICS(V, statistics_type)          \
  V(statistics_type, loops_visited, "loops-visited",             \
    "Number of scf.for operations inspected.")                   \
  V(statistics_type, loops_fused, "loops-fused",                 \
    "Number of candidate loop pairs fused.")                     \
  V(statistics_type, candidates_rejected, "candidates-rejected", \
    "Number of candidate loop pairs rejected by preflight.")

LOOM_PASS_STATISTICS_DEFINE(loom_loop_fusion_statistics,
                            loom_loop_fusion_statistics_t,
                            LOOM_LOOP_FUSION_STATISTICS)

static const loom_pass_info_t loom_loop_fusion_pass_info_storage = {
    .name = IREE_SVL("loop-fusion"),
    .description = IREE_SVL("Fuse compatible nearby scf.for loops."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_loop_fusion_statistics_layout,
};

const loom_pass_info_t* loom_loop_fusion_pass_info(void) {
  return &loom_loop_fusion_pass_info_storage;
}

//===----------------------------------------------------------------------===//
// Scratch stacks
//===----------------------------------------------------------------------===//

#define LOOM_LOOP_FUSION_INITIAL_REGION_STACK_CAPACITY 16

typedef struct loom_loop_fusion_region_stack_t {
  // Region pointers waiting to be processed.
  loom_region_t** regions;
  // Number of queued region pointers.
  iree_host_size_t count;
  // Allocated region pointer capacity.
  iree_host_size_t capacity;
} loom_loop_fusion_region_stack_t;

static iree_status_t loom_loop_fusion_region_stack_initialize(
    iree_arena_allocator_t* arena, loom_loop_fusion_region_stack_t* stack) {
  stack->count = 0;
  stack->capacity = LOOM_LOOP_FUSION_INITIAL_REGION_STACK_CAPACITY;
  return iree_arena_allocate_array(
      arena, stack->capacity, sizeof(loom_region_t*), (void**)&stack->regions);
}

static iree_status_t loom_loop_fusion_region_stack_push(
    iree_arena_allocator_t* arena, loom_loop_fusion_region_stack_t* stack,
    loom_region_t* region) {
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }
  if (stack->count >= stack->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, stack->count, stack->count + 1, sizeof(loom_region_t*),
        &stack->capacity, (void**)&stack->regions));
  }
  stack->regions[stack->count++] = region;
  return iree_ok_status();
}

static loom_region_t* loom_loop_fusion_region_stack_pop(
    loom_loop_fusion_region_stack_t* stack) {
  return stack->count > 0 ? stack->regions[--stack->count] : NULL;
}

//===----------------------------------------------------------------------===//
// Candidate state
//===----------------------------------------------------------------------===//

typedef struct loom_loop_fusion_for_info_t {
  // scf.for operation.
  loom_op_t* op;
  // Body region of the loop.
  loom_region_t* body;
  // Single entry/body block.
  loom_block_t* block;
  // Body terminator. Must be scf.yield.
  loom_op_t* yield_op;
  // Variadic loop initial values.
  loom_value_slice_t iter_args;
  // Variadic loop result values.
  loom_value_slice_t results;
  // Counted loop domain.
  loom_loop_domain_t domain;
  // Induction variable block argument.
  loom_value_id_t induction_variable;
} loom_loop_fusion_for_info_t;

typedef struct loom_loop_fusion_context_t {
  // Pass instance owning statistics and scratch memory.
  loom_pass_t* pass;
  // Typed statistics storage for the current pass invocation.
  loom_loop_fusion_statistics_t* statistics;
  // Module being transformed.
  loom_module_t* module;
  // Rewriter used for all IR mutation.
  loom_rewriter_t* rewriter;
  // Per-candidate transient arena for remaps and temporary value arrays.
  iree_arena_allocator_t* fusion_arena;
  // Lazily prepared analysis shared by topology-preserving body moves.
  struct {
    // Function body containing every fusion candidate.
    loom_region_t* scope;
    // Availability and CFG dominance state for scope.
    loom_availability_analysis_t analysis;
    // True after analysis has been initialized.
    bool initialized;
  } availability;
  // Region DFS stack for function traversal.
  loom_loop_fusion_region_stack_t region_stack;
} loom_loop_fusion_context_t;

static iree_status_t loom_loop_fusion_prepare_availability(
    loom_loop_fusion_context_t* context) {
  if (context->availability.initialized) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_availability_analysis_initialize_region(
      context->module, context->availability.scope, context->pass->arena,
      &context->availability.analysis));
  context->availability.initialized = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Structural queries
//===----------------------------------------------------------------------===//

static bool loom_loop_fusion_op_is_under_op(const loom_op_t* root,
                                            const loom_op_t* op) {
  for (const loom_op_t* current = op; current; current = current->parent_op) {
    if (current == root) {
      return true;
    }
  }
  return false;
}

static bool loom_loop_fusion_block_is_under_op(const loom_op_t* root,
                                               const loom_block_t* block) {
  if (!block || !block->first_op) {
    return false;
  }
  return loom_loop_fusion_op_is_under_op(root, block->first_op->parent_op);
}

static bool loom_loop_fusion_value_is_type_used_under_op(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_op_t* root) {
  if (value_id >= module->values.count) {
    return false;
  }
  loom_type_use_iterator_t type_users;
  loom_module_value_type_users(module, value_id, &type_users);
  for (loom_value_id_t user_value_id = loom_type_users_next(&type_users);
       user_value_id != LOOM_VALUE_ID_INVALID;
       user_value_id = loom_type_users_next(&type_users)) {
    const loom_value_t* user_value = loom_module_value(module, user_value_id);
    if (loom_value_is_block_arg(user_value)) {
      if (loom_loop_fusion_block_is_under_op(
              root, loom_value_def_block(user_value))) {
        return true;
      }
    } else if (loom_loop_fusion_op_is_under_op(root,
                                               loom_value_def_op(user_value))) {
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Pattern-based memory effect legality
//===----------------------------------------------------------------------===//

// A pattern candidate retains only a bounded set of ordinary memory effects.
// More complex bodies keep their original loop structure until a dedicated
// cost model can evaluate them.
#define LOOM_LOOP_FUSION_MAX_MEMORY_EFFECTS 32

typedef struct loom_loop_fusion_memory_effect_t {
  // Read or write access bit.
  loom_view_access_flags_t access_flags;
  // True when view-reference facts were available for this memory operand.
  bool has_reference;
  // Target-independent memory space of the accessed view root.
  loom_value_fact_memory_space_t memory_space;
  // Resolved storage root identity.
  loom_value_id_t root_value_id;
  // Comparable alias scope, or NONE.
  loom_value_fact_alias_scope_id_t alias_scope_id;
  // Source restrict association.
  loom_value_fact_restrict_access_t restrict_access;
  // Storage origin guarantee.
  loom_value_fact_reference_origin_t origin;
} loom_loop_fusion_memory_effect_t;

typedef struct loom_loop_fusion_block_effects_t {
  // Ordinary read effects in source order.
  loom_loop_fusion_memory_effect_t
      reads[LOOM_LOOP_FUSION_MAX_MEMORY_EFFECTS];
  // Ordinary write effects in source order.
  loom_loop_fusion_memory_effect_t
      writes[LOOM_LOOP_FUSION_MAX_MEMORY_EFFECTS];
  // Number of populated read records.
  uint16_t read_count;
  // Number of populated write records.
  uint16_t write_count;
} loom_loop_fusion_block_effects_t;

static bool loom_loop_fusion_op_is_ordinary_memory_access(
    const loom_op_t* op, loom_view_access_flags_t* out_access_flags,
    loom_value_id_t* out_view_value, uint8_t* out_memory_flags) {
  switch (op->kind) {
    case LOOM_OP_VIEW_LOAD:
      *out_access_flags = LOOM_VIEW_ACCESS_READ;
      *out_view_value = loom_view_load_view(op);
      *out_memory_flags = loom_view_load_memory_flags(op);
      return true;
    case LOOM_OP_VIEW_STORE:
      *out_access_flags = LOOM_VIEW_ACCESS_WRITE;
      *out_view_value = loom_view_store_view(op);
      *out_memory_flags = loom_view_store_memory_flags(op);
      return true;
    case LOOM_OP_VECTOR_LOAD:
      *out_access_flags = LOOM_VIEW_ACCESS_READ;
      *out_view_value = loom_vector_load_view(op);
      *out_memory_flags = loom_vector_load_memory_flags(op);
      return true;
    case LOOM_OP_VECTOR_STORE:
      *out_access_flags = LOOM_VIEW_ACCESS_WRITE;
      *out_view_value = loom_vector_store_view(op);
      *out_memory_flags = loom_vector_store_memory_flags(op);
      return true;
    case LOOM_OP_VECTOR_FRAGMENT_LOAD:
      *out_access_flags = LOOM_VIEW_ACCESS_READ;
      *out_view_value = loom_vector_fragment_load_view(op);
      *out_memory_flags = loom_vector_fragment_load_memory_flags(op);
      return true;
    case LOOM_OP_VECTOR_FRAGMENT_STORE:
      *out_access_flags = LOOM_VIEW_ACCESS_WRITE;
      *out_view_value = loom_vector_fragment_store_view(op);
      *out_memory_flags = loom_vector_fragment_store_memory_flags(op);
      return true;
    default:
      return false;
  }
}

static bool loom_loop_fusion_append_memory_effect(
    const loom_loop_fusion_context_t* context,
    loom_view_access_flags_t access_flags, loom_value_id_t view_value,
    uint8_t memory_flags, loom_loop_fusion_block_effects_t* effects) {
  // Volatile and atomic observations carry ordering or indivisibility
  // contracts that loop fusion does not reorder.
  if (iree_any_bit_set(memory_flags,
                       LOOM_MEMORY_ACCESS_FLAG_VOLATILE |
                           LOOM_MEMORY_ACCESS_FLAG_ATOMIC)) {
    return false;
  }
  const bool is_write = iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE);
  const uint16_t effect_count =
      is_write ? effects->write_count : effects->read_count;
  if (effect_count >= LOOM_LOOP_FUSION_MAX_MEMORY_EFFECTS) {
    return false;
  }
  loom_loop_fusion_memory_effect_t effect = {
      .access_flags = access_flags,
      .has_reference = false,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
      .root_value_id = LOOM_VALUE_ID_INVALID,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
  };
  if (context->rewriter->fact_table != NULL &&
      view_value != LOOM_VALUE_ID_INVALID) {
    loom_value_fact_view_reference_t reference = {0};
    if (loom_value_facts_query_view_reference(
            &context->rewriter->fact_table->context,
            loom_rewriter_value_facts(context->rewriter, view_value),
            &reference)) {
      effect.has_reference = true;
      effect.memory_space = (loom_value_fact_memory_space_t)
          reference.memory_space;
      effect.root_value_id =
          loom_value_fact_view_reference_resolve_root_value(reference,
                                                            view_value);
      effect.alias_scope_id = reference.alias_scope_id;
      effect.restrict_access = reference.restrict_access;
      effect.origin = reference.origin;
    }
  }
  if (is_write) {
    effects->writes[effects->write_count++] = effect;
  } else {
    effects->reads[effects->read_count++] = effect;
  }
  return true;
}

static bool loom_loop_fusion_collect_op_effects(
    const loom_loop_fusion_context_t* context, const loom_op_t* op,
    loom_loop_fusion_block_effects_t* effects) {
  const loom_trait_flags_t traits =
      loom_op_effective_traits(context->module, op);
  if (iree_any_bit_set(traits, LOOM_TRAIT_HINT | LOOM_TRAIT_UNKNOWN_EFFECTS |
                                   LOOM_TRAIT_NON_DETERMINISTIC |
                                   LOOM_TRAIT_CONVERGENT |
                                   LOOM_TRAIT_OBSERVABLE_EFFECT |
                                   LOOM_TRAIT_MEMORY_FENCE)) {
    return false;
  }

  loom_view_access_flags_t access_flags = 0;
  loom_value_id_t view_value = LOOM_VALUE_ID_INVALID;
  uint8_t memory_flags = 0;
  if (loom_loop_fusion_op_is_ordinary_memory_access(
          op, &access_flags, &view_value, &memory_flags)) {
    if (!loom_loop_fusion_append_memory_effect(context, access_flags,
                                              view_value, memory_flags,
                                              effects)) {
      return false;
    }
  } else if (iree_any_bit_set(traits, LOOM_TRAIT_READS_MEMORY |
                                          LOOM_TRAIT_WRITES_MEMORY)) {
    // Unknown memory forms include atomics, fences, gather/scatter, and
    // opaque effects whose cross-loop aliasing cannot be bounded here.
    return false;
  }

  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t region_index = 0; region_index < op->region_count;
       ++region_index) {
    loom_region_t* region = regions[region_index];
    if (!region) {
      continue;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* child_op = NULL;
      loom_block_for_each_op(block, child_op) {
        if (!loom_loop_fusion_collect_op_effects(context, child_op, effects)) {
          return false;
        }
      }
    }
  }
  return true;
}

static bool loom_loop_fusion_collect_block_effects(
    const loom_loop_fusion_context_t* context, const loom_block_t* block,
    loom_loop_fusion_block_effects_t* out_effects) {
  *out_effects = (loom_loop_fusion_block_effects_t){0};
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (!loom_loop_fusion_collect_op_effects(context, op, out_effects)) {
      return false;
    }
  }
  return true;
}

static bool loom_loop_fusion_memory_effects_are_disjoint(
    const loom_loop_fusion_memory_effect_t* left,
    const loom_loop_fusion_memory_effect_t* right) {
  if (!left->has_reference || !right->has_reference) {
    return false;
  }
  if (loom_value_fact_reference_origins_are_disjoint(left->origin,
                                                     right->origin)) {
    return true;
  }
  if (loom_value_fact_restrict_accesses_are_independent(left->restrict_access,
                                                        right->restrict_access)) {
    return true;
  }
  if (left->root_value_id == LOOM_VALUE_ID_INVALID ||
      right->root_value_id == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  if (loom_view_memory_spaces_are_disjoint(left->memory_space,
                                           right->memory_space)) {
    return true;
  }
  if (left->root_value_id != right->root_value_id &&
      left->alias_scope_id != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
      right->alias_scope_id != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
      left->alias_scope_id != right->alias_scope_id) {
    return true;
  }
  return false;
}

static bool loom_loop_fusion_block_effects_fuse_safely(
    const loom_loop_fusion_block_effects_t* first,
    const loom_loop_fusion_block_effects_t* second) {
  const bool first_has_memory =
      first->read_count != 0 || first->write_count != 0;
  const bool second_has_memory =
      second->read_count != 0 || second->write_count != 0;
  if (!first_has_memory || !second_has_memory) {
    return true;
  }
  // Pure readers commute with one another.
  if (first->write_count == 0 && second->write_count == 0) {
    return true;
  }
  // A writing producer with any memory-accessing consumer can reorder writes
  // across the consumer's operations; leave that case to a future proof.
  if (first->write_count != 0) {
    return false;
  }
  // Producer reads followed by disjoint epilogue writes are safe when every
  // write is proven disjoint from every producer read.
  for (uint16_t i = 0; i < second->write_count; ++i) {
    const loom_loop_fusion_memory_effect_t* write = &second->writes[i];
    for (uint16_t j = 0; j < first->read_count; ++j) {
      if (!loom_loop_fusion_memory_effects_are_disjoint(&first->reads[j],
                                                        write)) {
        return false;
      }
    }
  }
  return true;
}

// Reads the counted-loop subset accepted by this pass. scf.while remains a
// LoopLike op for generic analyses such as LICM, but it has no counted domain
// until a separate analysis proves one.
static bool loom_loop_fusion_read_for_info(loom_op_t* op,
                                           loom_loop_fusion_for_info_t* info) {
  if (!loom_scf_for_isa(op)) {
    return false;
  }
  if (op->tied_result_count != 0) {
    return false;
  }
  // Authored schedules belong to this iteration domain and body. Their
  // consumers must materialize them before fusion changes either.
  if (loom_scf_for_pipeline_depth_is_present(op) ||
      loom_scf_for_unroll_factor_is_present(op) ||
      loom_scf_for_has_unroll_policy(op) ||
      loom_scf_for_has_unroll_schedule(op)) {
    return false;
  }

  loom_region_t* body = loom_scf_for_body(op);
  if (!body || body->block_count != 1) {
    return false;
  }
  loom_block_t* block = loom_region_entry_block(body);
  if (!block || block->op_count == 0) {
    return false;
  }

  loom_op_t* yield_op = block->last_op;
  if (!yield_op || !loom_scf_yield_isa(yield_op)) {
    return false;
  }

  loom_value_slice_t iter_args = loom_scf_for_iter_args(op);
  loom_value_slice_t results = loom_scf_for_results(op);
  loom_value_slice_t yielded = loom_scf_yield_values(yield_op);
  if (iter_args.count != results.count || yielded.count != results.count) {
    return false;
  }
  if (block->arg_count != (uint16_t)(1 + iter_args.count)) {
    return false;
  }

  *info = (loom_loop_fusion_for_info_t){
      .op = op,
      .body = body,
      .block = block,
      .yield_op = yield_op,
      .iter_args = iter_args,
      .results = results,
      .domain =
          {
              .lower_bound = loom_scf_for_lower_bound(op),
              .upper_bound = loom_scf_for_upper_bound(op),
              .step = loom_scf_for_step(op),
          },
      .induction_variable = loom_region_entry_arg_id(body, 0),
  };
  return true;
}

//===----------------------------------------------------------------------===//
// Lane-local forwarding legality
//===----------------------------------------------------------------------===//

static bool loom_loop_fusion_index_list_is_single_dynamic_iv(
    loom_value_slice_t dynamic_indices, loom_attribute_t static_indices,
    loom_value_id_t induction_variable) {
  if (dynamic_indices.count != 1) {
    return false;
  }
  if (dynamic_indices.values[0] != induction_variable) {
    return false;
  }
  if (static_indices.kind != LOOM_ATTR_I64_ARRAY || static_indices.count != 1) {
    return false;
  }
  return static_indices.i64_array[0] == INT64_MIN;
}

static bool loom_loop_fusion_first_yield_is_lane_insert(
    const loom_module_t* module, const loom_loop_fusion_for_info_t* first,
    uint16_t result_ordinal) {
  loom_value_slice_t yielded = loom_scf_yield_values(first->yield_op);
  loom_value_id_t yielded_value = yielded.values[result_ordinal];
  if (yielded_value == LOOM_VALUE_ID_INVALID) {
    return false;
  }

  const loom_value_t* yielded_value_def =
      loom_module_value(module, yielded_value);
  if (loom_value_is_block_arg(yielded_value_def)) {
    return false;
  }
  loom_op_t* insert_op = loom_value_def_op(yielded_value_def);
  if (!insert_op || !loom_vector_insert_isa(insert_op)) {
    return false;
  }
  if (loom_vector_insert_result(insert_op) != yielded_value) {
    return false;
  }
  if (loom_vector_insert_dest(insert_op) !=
      loom_region_entry_arg_id(first->body, (uint16_t)(1 + result_ordinal))) {
    return false;
  }
  return loom_loop_fusion_index_list_is_single_dynamic_iv(
      loom_vector_insert_indices(insert_op),
      loom_vector_insert_static_indices(insert_op), first->induction_variable);
}

static bool loom_loop_fusion_second_use_is_lane_extract(
    const loom_loop_fusion_for_info_t* second, loom_value_id_t first_result,
    loom_use_t use) {
  loom_op_t* user_op = loom_use_user_op(use);
  if (!loom_vector_extract_isa(user_op)) {
    return false;
  }
  if (loom_use_operand_index(use) != 0) {
    return false;
  }
  if (loom_vector_extract_source(user_op) != first_result) {
    return false;
  }
  return loom_loop_fusion_index_list_is_single_dynamic_iv(
      loom_vector_extract_indices(user_op),
      loom_vector_extract_static_indices(user_op), second->induction_variable);
}

static bool loom_loop_fusion_first_result_uses_are_lane_local(
    const loom_module_t* module, const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second, uint16_t result_ordinal) {
  loom_value_id_t first_result = first->results.values[result_ordinal];
  if (first_result == LOOM_VALUE_ID_INVALID ||
      first_result >= module->values.count) {
    return false;
  }
  if (loom_loop_fusion_value_is_type_used_under_op(module, first_result,
                                                   second->op)) {
    return false;
  }

  bool needs_lane_forwarding = false;
  const loom_value_t* value = loom_module_value(module, first_result);
  const loom_use_t* uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    loom_op_t* user_op = loom_use_user_op(uses[i]);
    if (!loom_loop_fusion_op_is_under_op(second->op, user_op)) {
      continue;
    }
    needs_lane_forwarding = true;
    if (!loom_loop_fusion_second_use_is_lane_extract(second, first_result,
                                                     uses[i])) {
      return false;
    }
  }
  if (!needs_lane_forwarding) {
    return true;
  }
  return loom_loop_fusion_first_yield_is_lane_insert(module, first,
                                                     result_ordinal);
}

static bool loom_loop_fusion_first_results_are_legal_for_second_body(
    const loom_module_t* module, const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second) {
  for (uint16_t i = 0; i < first->results.count; ++i) {
    if (!loom_loop_fusion_first_result_uses_are_lane_local(module, first,
                                                           second, i)) {
      return false;
    }
  }
  return true;
}

static bool loom_loop_fusion_second_iter_args_do_not_use_first_results(
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second) {
  for (uint16_t i = 0; i < second->iter_args.count; ++i) {
    for (uint16_t j = 0; j < first->results.count; ++j) {
      if (second->iter_args.values[i] == first->results.values[j]) {
        return false;
      }
    }
  }
  return true;
}

// A short scalar epilogue of the first projection often separates two
// reductions of the same input. The fused loop is inserted at the first
// site. Nothing between the sites may supply a value (including a dependent
// type) to the second loop. Stores may be crossed only after an alias proof.
static bool loom_loop_fusion_can_cross_epilogue(
    const loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    const loom_loop_fusion_block_effects_t* first_effects,
    const loom_loop_fusion_block_effects_t* second_effects) {
  if (first->op->next_op == second->op) {
    return true;
  }
  if (first_effects->write_count || second_effects->write_count ||
      !first->results.count || !second->results.count ||
      first->results.count + second->results.count > 4 ||
      first->block->op_count + second->block->op_count > 32) {
    return false;
  }
  const loom_module_t* module = context->module;
  loom_loop_fusion_block_effects_t between = {0};
  for (loom_op_t* it = first->op->next_op; it != second->op; it = it->next_op) {
    if (!loom_loop_fusion_collect_op_effects(context, it, &between)) {
      return false;
    }
    for (uint16_t i = 0; i < it->result_count; ++i) {
      const loom_value_id_t id = loom_op_results(it)[i];
      if (loom_loop_fusion_value_is_type_used_under_op(module, id,
                                                       second->op)) {
        return false;
      }
      const loom_value_t* value = loom_module_value(module, id);
      const loom_use_t* uses = loom_value_uses(value);
      for (uint32_t j = 0; j < value->use_count; ++j) {
        if (loom_loop_fusion_op_is_under_op(second->op,
                                            loom_use_user_op(uses[j]))) {
          return false;
        }
      }
    }
  }
  if (!loom_loop_fusion_block_effects_fuse_safely(second_effects, &between)) {
    return false;
  }

  // Require a common read at the induction variable. The subsequent CSE
  // pass shares the activation without reassociating either accumulator.
  loom_op_t* a = NULL;
  loom_block_for_each_op(first->block, a) {
    if (!loom_view_load_isa(a) ||
        !loom_loop_fusion_index_list_is_single_dynamic_iv(
            loom_view_load_indices(a), loom_view_load_static_indices(a),
            first->induction_variable)) {
      continue;
    }
    loom_op_t* b = NULL;
    loom_block_for_each_op(second->block, b) {
      if (loom_view_load_isa(b) &&
          loom_view_load_view(a) == loom_view_load_view(b) &&
          loom_loop_fusion_index_list_is_single_dynamic_iv(
              loom_view_load_indices(b), loom_view_load_static_indices(b),
              second->induction_variable)) {
        return true;
      }
    }
  }
  return false;
}

static loom_op_t* loom_loop_fusion_next_candidate(
    const loom_loop_fusion_context_t* context, loom_op_t* next) {
  for (unsigned i = 0; i < 4 && next && !loom_scf_for_isa(next); ++i) {
    if (next->region_count || next->successor_count ||
        (!loom_view_store_isa(next) &&
         !iree_all_bits_set(loom_op_effective_traits(context->module, next),
                            LOOM_TRAIT_PURE | LOOM_TRAIT_SAFE_TO_SPECULATE))) {
      return NULL;
    }
    next = next->next_op;
  }
  return next;
}

static bool loom_loop_fusion_candidate_is_legal(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second) {
  uint32_t combined_iter_arg_count =
      (uint32_t)first->iter_args.count + (uint32_t)second->iter_args.count;
  if (combined_iter_arg_count > UINT16_MAX) {
    return false;
  }
  uint32_t combined_result_count =
      (uint32_t)first->results.count + (uint32_t)second->results.count;
  if (combined_result_count > UINT16_MAX) {
    return false;
  }
  if (!loom_value_fact_table_values_equal(context->rewriter->fact_table,
                                          first->domain.lower_bound,
                                          second->domain.lower_bound) ||
      !loom_value_fact_table_values_equal(context->rewriter->fact_table,
                                          first->domain.upper_bound,
                                          second->domain.upper_bound) ||
      !loom_value_fact_table_values_equal(context->rewriter->fact_table,
                                          first->domain.step,
                                          second->domain.step)) {
    return false;
  }
  loom_loop_fusion_block_effects_t first_effects;
  loom_loop_fusion_block_effects_t second_effects;
  if (!loom_loop_fusion_collect_block_effects(context, first->block,
                                              &first_effects) ||
      !loom_loop_fusion_collect_block_effects(context, second->block,
                                              &second_effects) ||
      !loom_loop_fusion_block_effects_fuse_safely(&first_effects,
                                                  &second_effects) ||
      !loom_loop_fusion_can_cross_epilogue(context, first, second,
                                           &first_effects, &second_effects)) {
    return false;
  }
  if (!loom_loop_fusion_second_iter_args_do_not_use_first_results(first,
                                                                  second)) {
    return false;
  }
  return loom_loop_fusion_first_results_are_legal_for_second_body(
      context->module, first, second);
}

//===----------------------------------------------------------------------===//
// Fusion
//===----------------------------------------------------------------------===//

typedef struct loom_loop_fusion_column_plan_t {
  // True when the producer's carried vector column can be removed after
  // forwarding its inserted lane value directly to consumer extracts.
  bool elide;
  // Lane value inserted on each producer iteration.
  loom_value_id_t lane_value;
  // Producer vector.insert operation retired after forwarding.
  loom_op_t* insert_op;
} loom_loop_fusion_column_plan_t;

static iree_status_t loom_loop_fusion_plan_lane_forwarding(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    loom_loop_fusion_column_plan_t** out_plan) {
  *out_plan = NULL;
  if (first->results.count == 0) {
    return iree_ok_status();
  }
  loom_loop_fusion_column_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->fusion_arena, first->results.count, sizeof(*plan),
      (void**)&plan));
  for (uint16_t i = 0; i < first->results.count; ++i) {
    plan[i] = (loom_loop_fusion_column_plan_t){0};
  }
  *out_plan = plan;
  for (uint16_t i = 0; i < first->results.count; ++i) {
    if (!loom_loop_fusion_first_yield_is_lane_insert(context->module, first,
                                                     i)) {
      continue;
    }
    const loom_value_id_t first_result = first->results.values[i];
    const loom_value_id_t yielded =
        loom_scf_yield_values(first->yield_op).values[i];
    loom_op_t* insert_op =
        loom_value_def_op(loom_module_value(context->module, yielded));
    if (loom_vector_insert_result(insert_op) != yielded) {
      continue;
    }
    const loom_value_id_t lane_value = loom_vector_insert_value(insert_op);
    const loom_value_id_t block_arg =
        loom_region_entry_arg_id(first->body, (uint16_t)(1 + i));
    const loom_value_t* block_arg_value =
        loom_module_value(context->module, block_arg);
    if (loom_value_has_attribute_uses(block_arg_value) ||
        loom_module_value_has_type_uses(context->module, block_arg) ||
        block_arg_value->use_count != 1) {
      continue;
    }
    const loom_use_t block_arg_use = loom_value_uses(block_arg_value)[0];
    if (loom_use_user_op(block_arg_use) != insert_op ||
        loom_use_operand_index(block_arg_use) != 1) {
      continue;
    }
    const loom_value_t* yielded_value =
        loom_module_value(context->module, yielded);
    if (loom_value_has_attribute_uses(yielded_value) ||
        loom_module_value_has_type_uses(context->module, yielded) ||
        yielded_value->use_count != 1) {
      continue;
    }
    const loom_use_t yielded_use = loom_value_uses(yielded_value)[0];
    if (loom_use_user_op(yielded_use) != first->yield_op ||
        loom_use_operand_index(yielded_use) != i) {
      continue;
    }
    const loom_value_t* result_value =
        loom_module_value(context->module, first_result);
    if (loom_value_has_attribute_uses(result_value) ||
        loom_module_value_has_type_uses(context->module, first_result)) {
      continue;
    }
    bool elidable = result_value->use_count != 0;
    for (uint32_t use_index = 0; use_index < result_value->use_count;
         ++use_index) {
      const loom_use_t use = loom_value_uses(result_value)[use_index];
      loom_op_t* user_op = loom_use_user_op(use);
      if (!loom_loop_fusion_op_is_under_op(second->op, user_op) ||
          !loom_vector_extract_isa(user_op) ||
          !loom_loop_fusion_index_list_is_single_dynamic_iv(
              loom_vector_extract_indices(user_op),
              loom_vector_extract_static_indices(user_op),
              second->induction_variable) ||
          !loom_type_equal(
              loom_module_value_type(context->module,
                                     loom_vector_extract_result(user_op)),
              loom_module_value_type(context->module, lane_value))) {
        elidable = false;
        break;
      }
    }
    if (elidable) {
      plan[i] = (loom_loop_fusion_column_plan_t){
          .elide = true,
          .lane_value = lane_value,
          .insert_op = insert_op,
      };
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_build_iter_args(
    iree_arena_allocator_t* arena, const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    const loom_loop_fusion_column_plan_t* plan,
    uint16_t* first_iter_to_fused, uint16_t* out_first_kept_count,
    loom_value_id_t** out_iter_args, uint16_t* out_count) {
  uint16_t first_kept_count = 0;
  for (uint16_t i = 0; i < first->iter_args.count; ++i) {
    const bool elide =
        plan != NULL && i < first->results.count && plan[i].elide;
    if (!elide) {
      ++first_kept_count;
    }
  }
  *out_first_kept_count = first_kept_count;
  const uint32_t combined_count =
      (uint32_t)first_kept_count + (uint32_t)second->iter_args.count;
  *out_count = (uint16_t)combined_count;
  *out_iter_args = NULL;
  if (combined_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, combined_count, sizeof(loom_value_id_t), (void**)out_iter_args));
  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < first->iter_args.count; ++i) {
    const bool elide =
        plan != NULL && i < first->results.count && plan[i].elide;
    if (elide) {
      if (first_iter_to_fused != NULL) {
        first_iter_to_fused[i] = UINT16_MAX;
      }
      continue;
    }
    if (first_iter_to_fused != NULL) {
      first_iter_to_fused[i] = kept_ordinal;
    }
    (*out_iter_args)[kept_ordinal++] = first->iter_args.values[i];
  }
  for (uint16_t i = 0; i < second->iter_args.count; ++i) {
    (*out_iter_args)[first_kept_count + i] = second->iter_args.values[i];
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_build_result_map(
    iree_arena_allocator_t* arena, uint16_t result_count,
    const loom_loop_fusion_column_plan_t* plan,
    uint16_t** out_result_to_fused) {
  *out_result_to_fused = NULL;
  if (result_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, result_count, sizeof(uint16_t), (void**)out_result_to_fused));
  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < result_count; ++i) {
    if (plan != NULL && plan[i].elide) {
      (*out_result_to_fused)[i] = UINT16_MAX;
      continue;
    }
    (*out_result_to_fused)[i] = kept_ordinal++;
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_prepare_fused_result_types(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    const loom_loop_fusion_column_plan_t* plan, uint16_t first_kept_count,
    const loom_value_id_t* fused_results, loom_type_t* fused_result_types) {
  loom_ir_remap_t remap = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      context->module, context->module, context->fusion_arena,
      &(loom_ir_remap_options_t){
          .allow_unmapped_values = true,
      },
      &remap));
  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < first->results.count; ++i) {
    if (plan != NULL && plan[i].elide) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &remap, first->results.values[i], fused_results[kept_ordinal]));
    IREE_RETURN_IF_ERROR(loom_ir_remap_type(
        &remap, loom_module_value_type(context->module,
                                       first->results.values[i]),
        &fused_result_types[kept_ordinal]));
    ++kept_ordinal;
  }
  for (uint16_t i = 0; i < second->results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &remap, second->results.values[i],
        fused_results[first_kept_count + i]));
    IREE_RETURN_IF_ERROR(loom_ir_remap_type(
        &remap, loom_module_value_type(context->module,
                                       second->results.values[i]),
        &fused_result_types[first_kept_count + i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_copy_result_names(
    loom_module_t* module, const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    const loom_loop_fusion_column_plan_t* plan, uint16_t first_kept_count,
    loom_op_t* fused_loop) {
  loom_value_slice_t fused_results = loom_scf_for_results(fused_loop);
  uint16_t kept_ordinal = 0;
  for (uint16_t i = 0; i < first->results.count; ++i) {
    if (plan != NULL && plan[i].elide) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_module_copy_value_name(
        module, first->results.values[i], fused_results.values[kept_ordinal]));
    ++kept_ordinal;
  }
  for (uint16_t i = 0; i < second->results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_module_copy_value_name(
        module, second->results.values[i],
        fused_results.values[first_kept_count + i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_bind_first_remap(
    const loom_loop_fusion_for_info_t* first, loom_op_t* fused_loop,
    const loom_loop_fusion_column_plan_t* plan,
    const uint16_t* first_iter_to_fused, loom_ir_remap_t* remap) {
  loom_region_t* fused_body = loom_scf_for_body(fused_loop);
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_map_value(remap, first->induction_variable,
                              loom_region_entry_arg_id(fused_body, 0)));
  for (uint16_t i = 0; i < first->iter_args.count; ++i) {
    loom_value_id_t target = LOOM_VALUE_ID_INVALID;
    if (plan != NULL && i < first->results.count && plan[i].elide) {
      // Retire the producer vector column. Mapping its body argument to the
      // initial value keeps the now-dead insert well-formed until erased.
      target = first->iter_args.values[i];
    } else {
      IREE_ASSERT(first_iter_to_fused[i] != UINT16_MAX);
      target = loom_region_entry_arg_id(
          fused_body, (uint16_t)(1 + first_iter_to_fused[i]));
    }
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        remap, loom_region_entry_arg_id(first->body, (uint16_t)(1 + i)),
        target));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_forward_elided_lane_value(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second, uint16_t result_ordinal,
    loom_value_id_t lane_value) {
  const loom_value_id_t first_result = first->results.values[result_ordinal];
  const loom_value_t* result_value =
      loom_module_value(context->module, first_result);
  while (result_value->use_count != 0) {
    const loom_use_t use = loom_value_uses(result_value)[0];
    loom_op_t* extract_op = loom_use_user_op(use);
    if (!loom_loop_fusion_op_is_under_op(second->op, extract_op) ||
        !loom_vector_extract_isa(extract_op) ||
        loom_vector_extract_source(extract_op) != first_result) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "retained producer result gained a non-lane use before forwarding");
    }
    const loom_value_id_t extract_result =
        loom_vector_extract_result(extract_op);
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        context->rewriter, extract_result, lane_value));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(context->rewriter, extract_op));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_bind_remap_for_loop_body(
    const loom_loop_fusion_for_info_t* source_loop, loom_op_t* fused_loop,
    uint16_t fused_iter_arg_offset, loom_ir_remap_t* remap) {
  loom_region_t* fused_body = loom_scf_for_body(fused_loop);
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_map_value(remap, source_loop->induction_variable,
                              loom_region_entry_arg_id(fused_body, 0)));
  for (uint16_t i = 0; i < source_loop->iter_args.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        remap, loom_region_entry_arg_id(source_loop->body, (uint16_t)(1 + i)),
        loom_region_entry_arg_id(fused_body,
                                 (uint16_t)(1 + fused_iter_arg_offset + i))));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_resolve_yield_values(
    loom_ir_remap_t* remap, const loom_loop_fusion_for_info_t* loop,
    loom_value_id_t* values) {
  loom_value_slice_t yielded = loom_scf_yield_values(loop->yield_op);
  for (uint16_t i = 0; i < yielded.count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_resolve_value(remap, yielded.values[i], &values[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_move_body_before_yield(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* loop, loom_op_t* yield_op,
    loom_ir_remap_t* remap) {
  loom_ir_move_block_options_t options = {
      .omit_terminators = true,
  };
  return loom_ir_move_block_ops_before(context->rewriter,
                                       &context->availability.analysis,
                                       loop->block, yield_op, remap, &options);
}

static iree_status_t loom_loop_fusion_clear_result_names(loom_module_t* module,
                                                         loom_op_t* op) {
  loom_value_id_t* results = loom_op_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (results[i] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_module_clear_value_name(module, results[i]));
  }

  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t region_index = 0; region_index < op->region_count;
       ++region_index) {
    loom_region_t* region = regions[region_index];
    if (!region) {
      continue;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* child_op = NULL;
      loom_block_for_each_op(block, child_op) {
        IREE_RETURN_IF_ERROR(
            loom_loop_fusion_clear_result_names(module, child_op));
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_clear_block_result_names(
    loom_module_t* module, loom_block_t* block) {
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (loom_scf_yield_isa(op)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_loop_fusion_clear_result_names(module, op));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_replace_yield_values(
    loom_loop_fusion_context_t* context, loom_op_t* yield_op,
    const loom_value_id_t* values, uint16_t count) {
  for (uint16_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_rewriter_set_operand(context->rewriter, yield_op, i, values[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_replace_old_loop_results(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second,
    const loom_loop_fusion_column_plan_t* plan, uint16_t first_kept_count,
    const uint16_t* first_result_to_fused, loom_op_t* fused_loop) {
  loom_value_slice_t fused_results = loom_scf_for_results(fused_loop);
  for (uint16_t i = 0; i < first->results.count; ++i) {
    if (plan != NULL && plan[i].elide) {
      if (loom_module_value_has_uses(context->module,
                                     first->results.values[i])) {
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "elided producer result retained uses after lane forwarding");
      }
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        context->rewriter, first->results.values[i],
        fused_results.values[first_result_to_fused[i]]));
  }
  for (uint16_t i = 0; i < second->results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        context->rewriter, second->results.values[i],
        fused_results.values[first_kept_count + i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_build_provisional_yield_values(
    loom_op_t* fused_loop, loom_value_id_t* values, uint16_t count) {
  loom_region_t* body = loom_scf_for_body(fused_loop);
  for (uint16_t i = 0; i < count; ++i) {
    values[i] = loom_region_entry_arg_id(body, (uint16_t)(1 + i));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_fuse_pair(
    loom_loop_fusion_context_t* context,
    const loom_loop_fusion_for_info_t* first,
    const loom_loop_fusion_for_info_t* second, loom_op_t** out_fused_loop) {
  *out_fused_loop = NULL;
  iree_arena_allocator_t* scratch_arena = context->fusion_arena;
  iree_arena_reset(scratch_arena);
  IREE_RETURN_IF_ERROR(loom_loop_fusion_prepare_availability(context));

  loom_loop_fusion_column_plan_t* column_plan = NULL;
  IREE_RETURN_IF_ERROR(loom_loop_fusion_plan_lane_forwarding(
      context, first, second, &column_plan));

  uint16_t* first_iter_to_fused = NULL;
  if (first->iter_args.count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, first->iter_args.count, sizeof(uint16_t),
        (void**)&first_iter_to_fused));
  }
  uint16_t first_kept_count = 0;
  uint16_t iter_arg_count = 0;
  loom_value_id_t* iter_args = NULL;
  IREE_RETURN_IF_ERROR(loom_loop_fusion_build_iter_args(
      scratch_arena, first, second, column_plan, first_iter_to_fused,
      &first_kept_count, &iter_args, &iter_arg_count));

  uint16_t* first_result_to_fused = NULL;
  IREE_RETURN_IF_ERROR(loom_loop_fusion_build_result_map(
      scratch_arena, first->results.count, column_plan,
      &first_result_to_fused));

  const uint16_t result_count = iter_arg_count;

  loom_value_id_t* reserved_results = NULL;
  loom_type_t* result_types = NULL;
  if (result_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(scratch_arena, result_count,
                                                   sizeof(*reserved_results),
                                                   (void**)&reserved_results));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(scratch_arena, result_count,
                                                   sizeof(*result_types),
                                                   (void**)&result_types));
  }

  loom_value_id_t* provisional_yield_values = NULL;
  if (result_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, result_count, sizeof(loom_value_id_t),
        (void**)&provisional_yield_values));
  }

  loom_value_id_t* first_yield_values = NULL;
  if (first->results.count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, first->results.count, sizeof(loom_value_id_t),
        (void**)&first_yield_values));
  }

  loom_value_id_t* second_yield_values = NULL;
  if (second->results.count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, second->results.count, sizeof(loom_value_id_t),
        (void**)&second_yield_values));
  }

  loom_value_id_t* final_yield_values = NULL;
  if (result_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, result_count, sizeof(loom_value_id_t),
        (void**)&final_yield_values));
  }

  loom_ir_remap_t first_remap = {0};
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_initialize(context->module, context->module, scratch_arena,
                               &(loom_ir_remap_options_t){
                                   .allow_unmapped_values = true,
                               },
                               &first_remap));

  loom_ir_remap_t second_remap = {0};
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_initialize(context->module, context->module, scratch_arena,
                               &(loom_ir_remap_options_t){
                                   .allow_unmapped_values = true,
                               },
                               &second_remap));

  loom_builder_t* builder = &context->rewriter->builder;
  loom_builder_ip_t saved_ip = loom_builder_save(builder);
  loom_builder_set_before(builder, first->op);

  loom_op_t* fused_loop = NULL;
  iree_status_t status = iree_ok_status();
  if (result_count > 0) {
    status =
        loom_builder_reserve_values(builder, result_count, reserved_results);
  }
  if (iree_status_is_ok(status) && result_count > 0) {
    status = loom_loop_fusion_prepare_fused_result_types(
        context, first, second, column_plan, first_kept_count, reserved_results,
        result_types);
  }
  if (iree_status_is_ok(status)) {
    status = loom_scf_for_build(
        builder, /*build_flags=*/0, first->domain.lower_bound,
        first->domain.upper_bound, first->domain.step, iter_args,
        iter_arg_count, result_types, NULL, 0,
        /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
        /*unroll_policy=*/0, /*unroll_schedule=*/0, first->op->location,
        &fused_loop);
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_copy_result_names(
        context->module, first, second, column_plan, first_kept_count,
        fused_loop);
  }

  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_build_provisional_yield_values(
        fused_loop, provisional_yield_values, result_count);
  }

  loom_op_t* fused_yield = NULL;
  if (iree_status_is_ok(status)) {
    loom_builder_ip_t body_ip = loom_builder_enter_region(
        builder, fused_loop, loom_scf_for_body(fused_loop));
    status =
        loom_scf_yield_build(builder, provisional_yield_values, result_count,
                             first->op->location, &fused_yield);
    loom_builder_restore(builder, body_ip);
  }

  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_bind_first_remap(
        first, fused_loop, column_plan, first_iter_to_fused, &first_remap);
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_move_body_before_yield(context, first,
                                                     fused_yield, &first_remap);
  }

  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_resolve_yield_values(&first_remap, first,
                                                   first_yield_values);
  }
  if (iree_status_is_ok(status) && column_plan != NULL) {
    for (uint16_t i = 0; i < first->results.count; ++i) {
      if (!column_plan[i].elide) {
        continue;
      }
      status = loom_loop_fusion_forward_elided_lane_value(
          context, first, second, i, column_plan[i].lane_value);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }

  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_bind_remap_for_loop_body(
        second, fused_loop, first_kept_count, &second_remap);
  }
  if (iree_status_is_ok(status)) {
    for (uint16_t i = 0; i < first->results.count; ++i) {
      if (column_plan != NULL && column_plan[i].elide) {
        continue;
      }
      status = loom_ir_remap_map_value(&second_remap, first->results.values[i],
                                       first_yield_values[i]);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_clear_block_result_names(context->module,
                                                       second->block);
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_move_body_before_yield(
        context, second, fused_yield, &second_remap);
  }

  if (iree_status_is_ok(status)) {
    for (uint16_t i = 0; i < first->results.count; ++i) {
      if (column_plan != NULL && column_plan[i].elide) {
        continue;
      }
      final_yield_values[first_result_to_fused[i]] = first_yield_values[i];
    }
    if (second->results.count > 0) {
      status = loom_loop_fusion_resolve_yield_values(
          &second_remap, second, second_yield_values);
      for (uint16_t i = 0; iree_status_is_ok(status) &&
                           i < second->results.count;
           ++i) {
        final_yield_values[first_kept_count + i] = second_yield_values[i];
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_replace_yield_values(
        context, fused_yield, final_yield_values, result_count);
  }
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_replace_old_loop_results(
        context, first, second, column_plan, first_kept_count,
        first_result_to_fused, fused_loop);
  }
  if (iree_status_is_ok(status)) {
    status = loom_rewriter_erase(context->rewriter, second->op);
  }
  if (iree_status_is_ok(status)) {
    status = loom_rewriter_erase(context->rewriter, first->op);
  }
  if (iree_status_is_ok(status) && column_plan != NULL) {
    for (uint16_t i = 0; i < first->results.count; ++i) {
      if (!column_plan[i].elide) {
        continue;
      }
      loom_op_t* insert_op = column_plan[i].insert_op;
      const loom_value_id_t insert_result = loom_vector_insert_result(insert_op);
      if (!iree_any_bit_set(insert_op->flags, LOOM_OP_FLAG_DEAD) &&
          !loom_module_value_has_uses(context->module, insert_result)) {
        status = loom_rewriter_erase(context->rewriter, insert_op);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
    }
  }

  loom_builder_restore(builder, saved_ip);
  if (iree_status_is_ok(status)) {
    *out_fused_loop = fused_loop;
  }
  iree_arena_reset(scratch_arena);
  return status;
}

//===----------------------------------------------------------------------===//
// Traversal
//===----------------------------------------------------------------------===//

static iree_status_t loom_loop_fusion_push_child_regions(
    loom_loop_fusion_context_t* context, loom_op_t* op) {
  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t i = 0; i < op->region_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_loop_fusion_region_stack_push(
        context->pass->arena, &context->region_stack, regions[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_process_block(
    loom_loop_fusion_context_t* context, loom_block_t* block,
    bool* out_changed) {
  loom_op_t* op = block->first_op;
  while (op) {
    loom_op_t* next_op = op->next_op;
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      op = next_op;
      continue;
    }

    loom_loop_fusion_for_info_t first = {0};
    loom_loop_fusion_for_info_t second = {0};
    if (next_op && loom_loop_fusion_read_for_info(op, &first)) {
      ++context->statistics->loops_visited;
      loom_op_t* candidate = loom_loop_fusion_next_candidate(context, next_op);
      if (candidate && loom_loop_fusion_read_for_info(candidate, &second)) {
        IREE_RETURN_IF_ERROR(
            loom_rewriter_propagate_value_facts(context->rewriter));
        if (loom_loop_fusion_candidate_is_legal(context, &first, &second)) {
          loom_op_t* fused_loop = NULL;
          IREE_RETURN_IF_ERROR(loom_loop_fusion_fuse_pair(
              context, &first, &second, &fused_loop));
          ++context->statistics->loops_fused;
          *out_changed = true;
          op = fused_loop;
          continue;
        }
        ++context->statistics->candidates_rejected;
      }
    }

    IREE_RETURN_IF_ERROR(loom_loop_fusion_push_child_regions(context, op));
    op = next_op;
  }
  return iree_ok_status();
}

static iree_status_t loom_loop_fusion_process_function_once(
    loom_loop_fusion_context_t* context, loom_func_like_t function,
    bool* out_changed) {
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }

  context->region_stack.count = 0;
  IREE_RETURN_IF_ERROR(loom_loop_fusion_region_stack_push(
      context->pass->arena, &context->region_stack, body));

  while (true) {
    loom_region_t* region =
        loom_loop_fusion_region_stack_pop(&context->region_stack);
    if (!region) {
      break;
    }

    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      IREE_RETURN_IF_ERROR(
          loom_loop_fusion_process_block(context, block, out_changed));
    }
  }

  return iree_ok_status();
}

iree_status_t loom_loop_fusion_run(loom_pass_t* pass, loom_module_t* module,
                                   loom_func_like_t function) {
  if (!loom_func_like_body(function)) {
    return iree_ok_status();
  }

  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_value_fact_table_t* facts = NULL;
  iree_status_t status = loom_pass_value_facts_prepare(
      pass, module,
      loom_pass_value_fact_scope_function_for_target(
          function,
          loom_target_function_version_target_facts(pass->function_version)),
      &facts);
  if (iree_status_is_ok(status)) {
    status = loom_rewriter_enable_analysis(&rewriter, function, facts);
  }

  iree_arena_allocator_t fusion_arena = {0};
  bool fusion_arena_initialized = false;
  if (iree_status_is_ok(status)) {
    iree_arena_initialize(pass->arena->block_pool, &fusion_arena);
    fusion_arena_initialized = true;
  }

  loom_loop_fusion_context_t context = {
      .pass = pass,
      .statistics = loom_loop_fusion_statistics(pass),
      .module = module,
      .rewriter = &rewriter,
      .fusion_arena = &fusion_arena,
      .availability =
          {
              .scope = loom_func_like_body(function),
          },
  };
  if (iree_status_is_ok(status)) {
    status = loom_loop_fusion_region_stack_initialize(pass->arena,
                                                      &context.region_stack);
  }

  bool changed = true;
  bool any_changed = false;
  while (iree_status_is_ok(status) && changed) {
    changed = false;
    status =
        loom_loop_fusion_process_function_once(&context, function, &changed);
    any_changed |= changed;
  }

  if (iree_status_is_ok(status) && any_changed) {
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&rewriter);
  if (!iree_status_is_ok(status)) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
  }
  if (fusion_arena_initialized) {
    iree_arena_deinitialize(&fusion_arena);
  }
  return status;
}
