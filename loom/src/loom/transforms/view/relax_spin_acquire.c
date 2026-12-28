// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/view/relax_spin_acquire.h"

#include <stdint.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/module.h"
#include "loom/ops/atomic.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/pass_environment.h"
#include "loom/util/walk.h"

// A wait loop whose only memory observation is an acquire load exists to
// poll a publication word. On AMDGPU an acquire load performs cache
// maintenance on every iteration, while the loop itself performs no other
// memory access that could observe the acquired writes. Poll with a relaxed
// load and acquire once after the loop exits instead: the last relaxed
// observation synchronizes through that fence before any post-loop access.
// Other orderings, scopes, and loops with additional work stay unchanged.

static const loom_pass_info_t loom_relax_spin_acquire_pass_info_storage = {
    .name = IREE_SVL("relax-spin-acquire"),
    .description = IREE_SVL(
        "Relax canonical acquire-poll spin loads and acquire once after the "
        "loop."),
    .kind = LOOM_PASS_FUNCTION,
};

const loom_pass_info_t* loom_relax_spin_acquire_pass_info(void) {
  return &loom_relax_spin_acquire_pass_info_storage;
}

typedef struct loom_relax_spin_acquire_candidate_t {
  loom_op_t* while_op;
  loom_op_t* load_op;
  loom_op_t* seed;
  loom_atomic_scope_t scope;
} loom_relax_spin_acquire_candidate_t;

typedef struct loom_relax_spin_acquire_candidates_t {
  const loom_module_t* module;
  iree_arena_allocator_t* arena;
  loom_relax_spin_acquire_candidate_t* values;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_relax_spin_acquire_candidates_t;

static bool loom_relax_spin_acquire_op_is_pure(const loom_module_t* module,
                                               const loom_op_t* op) {
  if (!op || op->region_count != 0 || op->successor_count != 0 ||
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
  return iree_any_bit_set(traits, LOOM_TRAIT_PURE | LOOM_TRAIT_FACT_IDENTITY |
                                      LOOM_TRAIT_VALUE_ALIAS);
}

// Bound the total traversal even for predicates with shared subexpressions.
static bool loom_relax_spin_acquire_predicate_uses(
    const loom_module_t* module, loom_value_id_t value,
    const loom_block_t* before_block, loom_value_id_t observation,
    uint32_t* remaining) {
  if (value == LOOM_VALUE_ID_INVALID || !*remaining) {
    return false;
  }
  --*remaining;
  if (value == observation) {
    return true;
  }
  const loom_value_t* value_info = loom_module_value(module, value);
  if (loom_value_is_block_arg(value_info)) {
    return false;
  }
  const loom_op_t* def_op = loom_value_def_op(value_info);
  if (!def_op || def_op->parent_block != before_block ||
      !loom_relax_spin_acquire_op_is_pure(module, def_op)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(def_op);
  for (uint16_t i = 0; i < def_op->operand_count; ++i) {
    if (loom_relax_spin_acquire_predicate_uses(
            module, operands[i], before_block, observation, remaining)) {
      return true;
    }
  }
  return false;
}

static bool loom_relax_spin_acquire_match(
    const loom_module_t* module, const loom_op_t* while_op,
    const loom_op_t** out_load_op, loom_atomic_scope_t* out_scope) {
  *out_load_op = NULL;
  *out_scope = LOOM_ATOMIC_SCOPE_THREAD;
  if (!loom_scf_while_isa(while_op)) {
    return false;
  }
  const loom_region_t* before_region = loom_scf_while_before(while_op);
  const loom_region_t* after_region = loom_scf_while_after(while_op);
  if (!before_region || !after_region ||
      before_region->block_count != 1 || after_region->block_count != 1) {
    return false;
  }
  const loom_block_t* before_block = loom_region_const_entry_block(before_region);
  const loom_block_t* after_block = loom_region_const_entry_block(after_region);
  if (!before_block || !after_block) {
    return false;
  }
  const loom_op_t* condition_op = before_block->last_op;
  const loom_op_t* yield_op = after_block->last_op;
  if (!condition_op || !loom_scf_condition_isa(condition_op) || !yield_op ||
      !loom_scf_yield_isa(yield_op)) {
    return false;
  }

  // Both do-while and condition-first waits must have exactly one
  // observation per iteration. Other memory operations, fences, nested
  // control flow and convergent operations prohibit acquire sinking.
  const loom_op_t* load_op = NULL;
  const loom_block_t* blocks[] = {before_block, after_block};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(blocks); ++i) {
    for (const loom_op_t* cursor = blocks[i]->first_op;
         cursor != blocks[i]->last_op; cursor = cursor->next_op) {
      if (loom_view_atomic_load_isa(cursor)) {
        if (load_op) {
          return false;
        }
        load_op = cursor;
      } else if (!loom_relax_spin_acquire_op_is_pure(module, cursor)) {
        return false;
      }
    }
  }
  if (load_op == NULL ||
      loom_view_atomic_load_ordering(load_op) !=
          LOOM_ATOMIC_ORDERING_ACQUIRE) {
    return false;
  }
  const loom_atomic_scope_t scope = loom_view_atomic_load_scope(load_op);
  if (scope != LOOM_ATOMIC_SCOPE_DEVICE && scope != LOOM_ATOMIC_SCOPE_SYSTEM) {
    return false;
  }
  loom_value_id_t observation = loom_view_atomic_load_result(load_op);
  if (load_op->parent_block == after_block) {
    const loom_value_slice_t yielded = loom_scf_yield_values(yield_op);
    if (before_block->arg_count != 1 || after_block->arg_count != 1 ||
        yielded.count != 1 || yielded.values[0] != observation) {
      return false;
    }
    observation = loom_block_arg_id(before_block, 0);
  }
  uint32_t remaining = 64;
  if (!loom_relax_spin_acquire_predicate_uses(
          module, loom_scf_condition_condition(condition_op), before_block,
          observation, &remaining)) {
    return false;
  }
  *out_load_op = (loom_op_t*)load_op;
  *out_scope = scope;
  return true;
}

// An immediately preceding acquire of the same publication word can
// share the exit fence, including a wait that executes zero iterations.
// Never move the acquire past an intervening operation or a different poll.
static loom_op_t* loom_relax_spin_acquire_seed(const loom_module_t* module,
                                               loom_op_t* loop,
                                               const loom_op_t* load) {
  loom_op_t* seed = loop->prev_op;
  if (!seed || !loom_view_atomic_load_isa(seed) ||
      load->parent_block !=
          loom_region_const_entry_block(loom_scf_while_after(loop)) ||
      loom_view_atomic_load_ordering(seed) != LOOM_ATOMIC_ORDERING_ACQUIRE ||
      loom_view_atomic_load_scope(seed) != loom_view_atomic_load_scope(load) ||
      seed->operand_count != load->operand_count ||
      loom_scf_while_iter_args(loop).count != 1 ||
      loom_scf_while_iter_args(loop).values[0] !=
          loom_view_atomic_load_result(seed) ||
      !loom_value_has_single_use(
          loom_module_value(module, loom_view_atomic_load_result(seed)))) {
    return NULL;
  }
  for (uint16_t i = 0; i < seed->operand_count; ++i) {
    if (loom_op_const_operands(seed)[i] != loom_op_const_operands(load)[i]) {
      return NULL;
    }
  }
  const loom_attribute_t a = loom_view_atomic_load_static_indices(seed);
  const loom_attribute_t b = loom_view_atomic_load_static_indices(load);
  if (a.count != b.count) {
    return NULL;
  }
  for (uint32_t i = 0; i < a.count; ++i) {
    if (a.i64_array[i] != b.i64_array[i]) {
      return NULL;
    }
  }
  return seed;
}

static iree_status_t loom_relax_spin_acquire_collect_callback(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_relax_spin_acquire_candidates_t* candidates =
      (loom_relax_spin_acquire_candidates_t*)user_data;
  const loom_op_t* load_op = NULL;
  loom_atomic_scope_t scope = LOOM_ATOMIC_SCOPE_THREAD;
  if (!loom_relax_spin_acquire_match(candidates->module, op, &load_op,
                                     &scope)) {
    return iree_ok_status();
  }
  if (candidates->count == candidates->capacity) {
    const iree_host_size_t new_capacity = candidates->capacity == 0
                                              ? 4
                                              : candidates->capacity * 2;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        candidates->arena, candidates->count, new_capacity,
        sizeof(*candidates->values), &candidates->capacity,
        (void**)&candidates->values));
  }
  candidates->values[candidates->count++] =
      (loom_relax_spin_acquire_candidate_t){
          .while_op = op,
          .load_op = (loom_op_t*)load_op,
          .seed = loom_relax_spin_acquire_seed(candidates->module, op, load_op),
          .scope = scope,
      };
  return iree_ok_status();
}

iree_status_t loom_relax_spin_acquire_run(loom_pass_t* pass,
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
  loom_relax_spin_acquire_candidates_t candidates = {
      .module = module,
      .arena = &scratch_arena,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_relax_spin_acquire_collect_callback,
          .user_data = &candidates,
      },
      &walk_result);
  if (iree_status_is_ok(status) && candidates.count != 0) {
    loom_rewriter_t rewriter;
    loom_rewriter_initialize(&rewriter, module, pass->arena);
    for (iree_host_size_t i = 0; i < candidates.count; ++i) {
      const loom_relax_spin_acquire_candidate_t* candidate =
          &candidates.values[i];
      if (iree_any_bit_set(candidate->while_op->flags, LOOM_OP_FLAG_DEAD) ||
          iree_any_bit_set(candidate->load_op->flags, LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      status = loom_rewriter_set_attr(
          &rewriter, candidate->load_op, /*attr_index=*/0,
          loom_attr_enum(LOOM_ATOMIC_ORDERING_RELAXED));
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (candidate->seed) {
        status = loom_rewriter_set_attr(
            &rewriter, candidate->seed, 0,
            loom_attr_enum(LOOM_ATOMIC_ORDERING_RELAXED));
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      loom_builder_set_after(&rewriter.builder, candidate->while_op);
      loom_op_t* fence_op = NULL;
      status = loom_buffer_fence_build(&rewriter.builder, candidate->scope,
                                       LOOM_ATOMIC_ORDERING_ACQUIRE,
                                       candidate->while_op->location,
                                       &fence_op);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    loom_rewriter_deinitialize(&rewriter);
  }
  iree_arena_deinitialize(&scratch_arena);
  if (iree_status_is_ok(status) && candidates.count != 0) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    loom_pass_mark_changed(pass);
  }
  return status;
}
