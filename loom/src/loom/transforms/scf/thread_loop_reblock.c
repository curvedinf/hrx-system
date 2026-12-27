// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scf/thread_loop_reblock.h"

#include <inttypes.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/attribute.h"
#include "loom/ir/context.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ir/types.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/view/ops.h"
#include "loom/ops/view/reference.h"
#include "loom/pass/report.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/function_version.h"
#include "loom/util/fact_table.h"
#include "loom/util/walk.h"

// A per-thread loop `for %i = [%start to %n step %threads)` partitions the
// elements of one workgroup: thread |start| owns start, start + T, ... and the
// union over start in [0, T) covers [0, n) exactly once. Reblocking gives
// thread |start| the consecutive groups V*start + m*V*T + [0, V). The union
// still covers every element exactly once because V*T*m + V*start + k with
// k < V and start < T is a unique mixed-radix decomposition. The lanes of one
// group are adjacent in memory, so the view-access coalescer merges them into
// one 128-bit access. The last group of a thread may be partial; a guarded
// scalar tail loop covers its remainder without reading past %n.
//
// One group is 16 bytes: 2 x 64-bit, 4 x 32-bit, 8 x 16-bit or 16 x 8-bit
// elements. Every thread of the workgroup must reach the loop with the same
// %n, so a multi-threaded loop must sit in workgroup-uniform control flow.
//
// Group origins are multiples of 16 bytes relative to the view base, so the
// lanes are contiguous. The provable base alignment is only reported: like
// the adjacent-access coalescer, this pass keeps the natural element
// alignment of the authored accesses and leaves wider vector accesses legal
// on the targets that consume them.
#define LOOM_THREAD_LOOP_REBLOCK_GROUP_BYTES 16
#define LOOM_THREAD_LOOP_REBLOCK_MAX_LANES 16
// Upper bound on classified body operations; larger bodies stay rolled.
#define LOOM_THREAD_LOOP_REBLOCK_MAX_BODY_OPS 256

#define LOOM_THREAD_LOOP_REBLOCK_STATISTICS(V, statistics_type)          \
  V(statistics_type, loops_reblocked, "loops-reblocked",                 \
    "Number of per-thread loops reblocked into 16-byte element groups.") \
  V(statistics_type, lanes_materialized, "lanes-materialized",           \
    "Number of grouped scalar body copies materialized.")

LOOM_PASS_STATISTICS_DEFINE(loom_thread_loop_reblock_statistics,
                            loom_thread_loop_reblock_statistics_t,
                            LOOM_THREAD_LOOP_REBLOCK_STATISTICS)

static const loom_pass_info_t loom_thread_loop_reblock_pass_info_storage = {
    .name = IREE_SVL("reblock-thread-loops"),
    .description = IREE_SVL(
        "Reblock per-thread unit-stride loops into 16-byte element groups."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_thread_loop_reblock_statistics_layout,
};

const loom_pass_info_t* loom_thread_loop_reblock_pass_info(void) {
  return &loom_thread_loop_reblock_pass_info_storage;
}

//===----------------------------------------------------------------------===//
// Loop classification
//===----------------------------------------------------------------------===//

typedef enum loom_thread_loop_reblock_body_kind_e {
  // view.load whose innermost index is the induction value.
  LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD = 0,
  // Pure region-less value operation.
  LOOM_THREAD_LOOP_REBLOCK_BODY_COMPUTE = 1,
  // view.store whose innermost index is the induction value.
  LOOM_THREAD_LOOP_REBLOCK_BODY_STORE = 2,
  LOOM_THREAD_LOOP_REBLOCK_BODY_KIND_COUNT_ = 3,
} loom_thread_loop_reblock_body_kind_t;

typedef struct loom_thread_loop_reblock_body_t {
  // Live body operations partitioned by kind; each partition keeps source
  // order.
  loom_op_t** ops[LOOM_THREAD_LOOP_REBLOCK_BODY_KIND_COUNT_];
  uint32_t counts[LOOM_THREAD_LOOP_REBLOCK_BODY_KIND_COUNT_];
  // Element type shared by every access.
  loom_scalar_type_t element_type;
  // Elements per group; the lanes fill 16 bytes.
  uint32_t lanes;
  // Log2 of the provable byte alignment at a group origin.
  uint32_t alignment_log2;
} loom_thread_loop_reblock_body_t;

typedef struct loom_thread_loop_reblock_plan_t {
  // Source loop.
  loom_op_t* loop;
  // Single entry block of the loop body.
  loom_block_t* body_block;
  // Terminator of |body_block|.
  loom_op_t* yield;
  // Exact workgroup thread count, or zero when the step reads
  // kernel.workgroup.size.
  int64_t thread_count;
  // True when the step is kernel.workgroup.size.
  bool dynamic_thread_count;
  // Classified body operations.
  loom_thread_loop_reblock_body_t body;
} loom_thread_loop_reblock_plan_t;

typedef struct loom_thread_loop_reblock_context_t {
  // Current pass invocation.
  loom_pass_t* pass;
  // Typed statistics storage for the current pass invocation.
  loom_thread_loop_reblock_statistics_t* statistics;
  // Module being transformed.
  loom_module_t* module;
  // Rewriter used for cloning and erasure.
  loom_rewriter_t* rewriter;
  // Value facts for the original function snapshot.
  loom_value_fact_table_t* fact_table;
  // Function owning the loops.
  loom_func_like_t function;
  // Arena owning plan storage for the complete run.
  iree_arena_allocator_t* plan_arena;
  // Scratch arena reset before each loop rewrite.
  iree_arena_allocator_t* scratch_arena;
} loom_thread_loop_reblock_context_t;

static const loom_op_t* loom_thread_loop_reblock_defining_op(
    const loom_module_t* module, loom_value_id_t value) {
  const loom_value_t* value_ptr = loom_module_value(module, value);
  if (value_ptr == NULL || loom_value_is_block_arg(value_ptr)) {
    return NULL;
  }
  return loom_value_def_op(value_ptr);
}

// Returns true when |value| is a block argument of |block| or a result of an
// operation in |block|.
static bool loom_thread_loop_reblock_value_defined_in_block(
    const loom_module_t* module, loom_value_id_t value,
    const loom_block_t* block) {
  const loom_value_t* value_ptr = loom_module_value(module, value);
  if (value_ptr == NULL) {
    return true;
  }
  if (loom_value_is_block_arg(value_ptr)) {
    return loom_def_block(value_ptr->def) == block;
  }
  const loom_op_t* def = loom_value_def_op(value_ptr);
  return def != NULL && def->parent_block == block;
}

static bool loom_thread_loop_reblock_op_is_pure(const loom_module_t* module,
                                                const loom_op_t* op) {
  if (op->region_count != 0 || op->successor_count != 0) {
    return false;
  }
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (iree_any_bit_set(
          traits, LOOM_TRAIT_READS_MEMORY | LOOM_TRAIT_WRITES_MEMORY |
                      LOOM_TRAIT_UNKNOWN_EFFECTS |
                      LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_MEMORY_FENCE |
                      LOOM_TRAIT_CONVERGENT | LOOM_TRAIT_OBSERVABLE_EFFECT |
                      LOOM_TRAIT_UNIQUE_IDENTITY | LOOM_TRAIT_TERMINATOR |
                      LOOM_TRAIT_HINT | LOOM_TRAIT_CONTEXTUAL |
                      LOOM_TRAIT_CALLABLE_BOUNDARY)) {
    return false;
  }
  return iree_any_bit_set(traits, LOOM_TRAIT_PURE | LOOM_TRAIT_FACT_IDENTITY |
                                      LOOM_TRAIT_VALUE_ALIAS);
}

// Lanes per 16-byte group for one scalar element type, or zero when the
// element is not a byte-aligned integer or float payload.
static uint32_t loom_thread_loop_reblock_lanes_for_element(
    loom_scalar_type_t element_type) {
  if (!loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element_type)) {
    return 0;
  }
  const int32_t bit_count = loom_scalar_type_bitwidth(element_type);
  if (bit_count <= 0 || (bit_count % 8) != 0 ||
      (LOOM_THREAD_LOOP_REBLOCK_GROUP_BYTES * 8) % bit_count != 0) {
    return 0;
  }
  const uint32_t lanes =
      (LOOM_THREAD_LOOP_REBLOCK_GROUP_BYTES * 8) / (uint32_t)bit_count;
  return lanes >= 2 && lanes <= LOOM_THREAD_LOOP_REBLOCK_MAX_LANES ? lanes : 0;
}

// Classifies one memory access. Returns false unless it is an ordinary
// view.load or view.store whose innermost index is exactly |iv|, whose other
// operands are defined outside the body, and whose trailing view axis is
// dense.
static bool loom_thread_loop_reblock_classify_access(
    const loom_thread_loop_reblock_context_t* context, const loom_op_t* op,
    const loom_block_t* body_block, loom_value_id_t iv,
    loom_thread_loop_reblock_body_kind_t* out_kind,
    loom_thread_loop_reblock_body_t* body, uint64_t* io_alignment) {
  const loom_module_t* module = context->module;
  const bool is_load = loom_view_load_isa(op);
  if (!is_load && !loom_view_store_isa(op)) {
    return false;
  }
  const loom_memory_access_t access = loom_memory_access_cast(module, op);
  if (!loom_memory_access_isa(access)) {
    return false;
  }
  // Volatile, atomic and non-temporal observations keep their per-element
  // semantics and are never merged.
  const loom_memory_access_flags_t flags = loom_memory_access_flags(access);
  if (iree_any_bit_set(flags, ~(LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS |
                                LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT))) {
    return false;
  }
  const loom_value_id_t view = loom_memory_access_view(access);
  if (loom_thread_loop_reblock_value_defined_in_block(module, view,
                                                      body_block)) {
    return false;
  }
  const loom_type_t view_type = loom_module_value_type(module, view);
  if (!loom_type_is_view(view_type)) {
    return false;
  }
  const uint8_t rank = loom_type_rank(view_type);
  if (rank == 0 || rank > LOOM_TYPE_MAX_RANK ||
      loom_type_has_encoding(view_type) ||
      loom_type_has_reference_element(view_type)) {
    return false;
  }
  const loom_attribute_t static_indices =
      loom_memory_access_static_indices(access);
  const loom_value_slice_t dynamic_indices =
      loom_memory_access_dynamic_indices(access);
  if (static_indices.i64_array == NULL ||
      static_indices.count != (uint16_t)rank ||
      static_indices.i64_array[rank - 1] != INT64_MIN ||
      dynamic_indices.count == 0 ||
      dynamic_indices.values[dynamic_indices.count - 1] != iv) {
    return false;
  }
  // Leading indices stay loop-invariant so every lane shares one origin.
  for (uint16_t i = 0; i + 1 < dynamic_indices.count; ++i) {
    if (loom_thread_loop_reblock_value_defined_in_block(
            module, dynamic_indices.values[i], body_block)) {
      return false;
    }
  }
  const loom_value_id_t payload =
      is_load ? loom_view_load_result(op) : loom_view_store_value(op);
  const loom_type_t scalar_type = loom_module_value_type(module, payload);
  if (!loom_type_is_scalar(scalar_type)) {
    return false;
  }
  const loom_scalar_type_t element_type = loom_type_element_type(scalar_type);
  const uint32_t lanes =
      loom_thread_loop_reblock_lanes_for_element(element_type);
  if (lanes == 0) {
    return false;
  }
  if (body->element_type == LOOM_SCALAR_TYPE_NONE) {
    body->element_type = element_type;
    body->lanes = lanes;
  } else if (body->element_type != element_type) {
    return false;
  }
  // The lanes of one group must cover one dense trailing axis.
  const loom_type_t vector_type = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, element_type, loom_dim_pack_static((int64_t)lanes), 0);
  loom_vector_memory_access_t description = {0};
  if (!loom_vector_memory_access_describe(&context->fact_table->context, module,
                                          view_type, vector_type,
                                          &description) ||
      description.layout_kind != LOOM_VECTOR_MEMORY_LAYOUT_DENSE ||
      description.first_vector_axis + 1 != rank ||
      description.static_element_byte_count <= 0) {
    return false;
  }
  if (!loom_type_dim_is_dynamic_at(view_type, rank - 1) &&
      loom_type_dim_static_size_at(view_type, rank - 1) < (int64_t)lanes) {
    return false;
  }

  // Alignment of a group origin: the view base displaced by the invariant
  // leading indices. The induction value contributes a multiple of |lanes|
  // elements, which is exactly one 16-byte group.
  int64_t origin_static[LOOM_TYPE_MAX_RANK];
  memcpy(origin_static, static_indices.i64_array,
         (size_t)rank * sizeof(*origin_static));
  origin_static[rank - 1] = 0;
  const loom_value_slice_t origin_dynamic = {
      .values = dynamic_indices.values,
      .count = (uint16_t)(dynamic_indices.count - 1),
  };
  const uint64_t alignment = loom_view_reference_indexed_alignment(
      context->fact_table, module, view,
      loom_attr_i64_array(origin_static, (uint16_t)rank), origin_dynamic);
  *io_alignment = iree_min(*io_alignment, alignment ? alignment : UINT64_C(1));
  *out_kind = is_load ? LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD
                      : LOOM_THREAD_LOOP_REBLOCK_BODY_STORE;
  return true;
}

// Classifies the body. |out_eligible| is false unless the body is a
// straight-line sequence of loads, pure value operations and stores whose
// loads all precede its stores.
static iree_status_t loom_thread_loop_reblock_classify_body(
    const loom_thread_loop_reblock_context_t* context,
    loom_thread_loop_reblock_plan_t* plan, bool* out_eligible) {
  *out_eligible = false;
  const loom_module_t* module = context->module;
  const loom_block_t* block = plan->body_block;
  const loom_value_id_t iv = loom_block_arg_id(block, 0);
  loom_thread_loop_reblock_body_t* body = &plan->body;
  *body = (loom_thread_loop_reblock_body_t){
      .element_type = LOOM_SCALAR_TYPE_NONE,
  };
  uint64_t alignment = UINT64_MAX;
  uint32_t total = 0;
  loom_thread_loop_reblock_body_kind_t
      kinds[LOOM_THREAD_LOOP_REBLOCK_MAX_BODY_OPS];
  bool seen_store = false;
  for (const loom_op_t* op = block->first_op; op != plan->yield;
       op = op->next_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    if (total == LOOM_THREAD_LOOP_REBLOCK_MAX_BODY_OPS) {
      return iree_ok_status();
    }
    loom_thread_loop_reblock_body_kind_t kind =
        LOOM_THREAD_LOOP_REBLOCK_BODY_COMPUTE;
    if (loom_memory_access_isa(loom_memory_access_cast(module, op))) {
      if (!loom_thread_loop_reblock_classify_access(context, op, block, iv,
                                                    &kind, body, &alignment)) {
        return iree_ok_status();
      }
      // Grouped lanes read ahead of all grouped writes of the iteration, so
      // the source must already order every load before the first store.
      if (kind == LOOM_THREAD_LOOP_REBLOCK_BODY_STORE) {
        seen_store = true;
      } else if (seen_store) {
        return iree_ok_status();
      }
    } else {
      if (!loom_thread_loop_reblock_op_is_pure(module, op)) {
        return iree_ok_status();
      }
      const loom_value_id_t* operands = loom_op_const_operands(op);
      for (uint16_t i = 0; i < op->operand_count; ++i) {
        // Any use of the induction value beyond the innermost access index
        // would change the lanes' address arithmetic.
        if (operands[i] == iv) {
          return iree_ok_status();
        }
      }
    }
    kinds[total++] = kind;
    ++body->counts[kind];
  }
  if (body->element_type == LOOM_SCALAR_TYPE_NONE ||
      (body->counts[LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD] == 0 &&
       body->counts[LOOM_THREAD_LOOP_REBLOCK_BODY_STORE] == 0)) {
    return iree_ok_status();
  }
  body->alignment_log2 =
      (uint32_t)iree_math_count_trailing_zeros_u64(alignment);

  // Partition in source order: loads, then computes, then stores.
  loom_op_t** ordered = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->plan_arena, total, sizeof(*ordered), (void**)&ordered));
  uint32_t offsets[LOOM_THREAD_LOOP_REBLOCK_BODY_KIND_COUNT_];
  uint32_t offset = 0;
  for (uint32_t kind = 0; kind < LOOM_THREAD_LOOP_REBLOCK_BODY_KIND_COUNT_;
       ++kind) {
    offsets[kind] = offset;
    body->ops[kind] = ordered + offset;
    offset += body->counts[kind];
  }
  uint32_t position = 0;
  for (const loom_op_t* op = block->first_op; op != plan->yield;
       op = op->next_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    const loom_thread_loop_reblock_body_kind_t kind = kinds[position++];
    ordered[offsets[kind]++] = (loom_op_t*)op;
  }
  *out_eligible = true;
  return iree_ok_status();
}

// Resolves the workgroup thread count from the step and proves the lower
// bound is one thread's position in [0, T).
static bool loom_thread_loop_reblock_resolve_threads(
    const loom_thread_loop_reblock_context_t* context,
    loom_thread_loop_reblock_plan_t* plan) {
  const loom_value_fact_table_t* facts = context->fact_table;
  const loom_module_t* module = context->module;
  const loom_op_t* loop = plan->loop;
  const loom_value_id_t step = loom_scf_for_step(loop);
  const loom_value_id_t lower = loom_scf_for_lower_bound(loop);
  const loom_value_facts_t step_facts =
      loom_value_fact_table_lookup(facts, step);
  const loom_value_facts_t lower_facts =
      loom_value_fact_table_lookup(facts, lower);
  if (loom_value_facts_is_float(step_facts) ||
      loom_value_facts_is_float(lower_facts)) {
    return false;
  }
  int64_t step_value = 0;
  if (loom_value_facts_as_exact_i64(step_facts, &step_value)) {
    if (step_value <= 0 || lower_facts.range_lo < 0 ||
        lower_facts.range_hi >= step_value) {
      return false;
    }
    plan->thread_count = step_value;
    plan->dynamic_thread_count = false;
    return true;
  }
  // A dynamic step must be the workgroup size and the lower bound the
  // matching workitem coordinate, which is in [0, size) by construction.
  const loom_op_t* step_def =
      loom_thread_loop_reblock_defining_op(module, step);
  if (step_def == NULL || !loom_kernel_workgroup_size_isa(step_def) ||
      step_facts.range_lo < 1) {
    return false;
  }
  const loom_op_t* lower_def =
      loom_thread_loop_reblock_defining_op(module, lower);
  if (lower_def == NULL || !loom_kernel_workitem_id_isa(lower_def) ||
      loom_kernel_workitem_id_dimension(lower_def) !=
          loom_kernel_workgroup_size_dimension(step_def)) {
    return false;
  }
  plan->thread_count = 0;
  plan->dynamic_thread_count = true;
  return true;
}

// Every thread of the workgroup must reach a multi-threaded loop with the
// same bound. The bound must be workgroup-uniform and each enclosing region
// must be an scf.if with a workgroup-uniform condition.
static bool loom_thread_loop_reblock_participation_is_uniform(
    const loom_thread_loop_reblock_context_t* context,
    const loom_thread_loop_reblock_plan_t* plan) {
  if (!plan->dynamic_thread_count && plan->thread_count == 1) {
    return true;
  }
  const loom_value_facts_t upper_facts = loom_value_fact_table_lookup(
      context->fact_table, loom_scf_for_upper_bound(plan->loop));
  if (loom_value_facts_uniform_scope(upper_facts) <
      LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP) {
    return false;
  }
  const loom_region_t* region = plan->loop->parent_block->parent_region;
  const loom_region_t* function_body = loom_func_like_body(context->function);
  while (region != function_body) {
    const loom_op_t* parent = loom_region_parent_op(region);
    if (parent == NULL || !loom_scf_if_isa(parent)) {
      return false;
    }
    const loom_value_facts_t condition_facts = loom_value_fact_table_lookup(
        context->fact_table, loom_scf_if_condition(parent));
    if (loom_value_facts_uniform_scope(condition_facts) <
        LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP) {
      return false;
    }
    region = parent->parent_block->parent_region;
  }
  return true;
}

static iree_status_t loom_thread_loop_reblock_plan_loop(
    const loom_thread_loop_reblock_context_t* context, loom_op_t* loop,
    loom_thread_loop_reblock_plan_t* out_plan, bool* out_planned) {
  *out_planned = false;
  *out_plan = (loom_thread_loop_reblock_plan_t){.loop = loop};
  const loom_module_t* module = context->module;
  if (!loom_scf_for_isa(loop) ||
      iree_any_bit_set(loop->flags, LOOM_OP_FLAG_DEAD) || loop->result_count ||
      loom_scf_for_iter_args(loop).count != 0) {
    return iree_ok_status();
  }
  // Authored schedules own the loop's expansion.
  if (loom_scf_for_pipeline_depth_is_present(loop) ||
      loom_scf_for_unroll_factor_is_present(loop) ||
      loom_scf_for_has_unroll_policy(loop) ||
      loom_scf_for_has_unroll_schedule(loop)) {
    return iree_ok_status();
  }
  loom_region_t* body = loom_scf_for_body(loop);
  if (body == NULL || body->block_count != 1) {
    return iree_ok_status();
  }
  loom_block_t* block = loom_region_entry_block(body);
  loom_op_t* yield = block->last_op;
  if (block->arg_count != 1 || yield == NULL || !loom_scf_yield_isa(yield) ||
      loom_scf_yield_values(yield).count != 0) {
    return iree_ok_status();
  }
  const loom_type_t index_type =
      loom_module_value_type(module, loom_scf_for_lower_bound(loop));
  if (loom_type_element_type(index_type) != LOOM_SCALAR_TYPE_INDEX ||
      !loom_type_equal(
          index_type,
          loom_module_value_type(module, loom_scf_for_upper_bound(loop))) ||
      !loom_type_equal(index_type, loom_module_value_type(
                                       module, loom_scf_for_step(loop)))) {
    return iree_ok_status();
  }
  out_plan->body_block = block;
  out_plan->yield = yield;
  if (!loom_thread_loop_reblock_resolve_threads(context, out_plan)) {
    return iree_ok_status();
  }
  bool eligible = false;
  IREE_RETURN_IF_ERROR(
      loom_thread_loop_reblock_classify_body(context, out_plan, &eligible));
  if (!eligible) {
    return iree_ok_status();
  }
  // The grouped step V*T must stay representable in the address carrier.
  int64_t grouped_step = 0;
  if (!out_plan->dynamic_thread_count &&
      (!iree_checked_mul_i64(out_plan->thread_count, out_plan->body.lanes,
                             &grouped_step) ||
       !loom_index_value_facts_fit_signed_target_carrier(
           &context->fact_table->context, LOOM_SCALAR_TYPE_INDEX,
           loom_value_facts_exact_i64(grouped_step)))) {
    return iree_ok_status();
  }
  *out_planned =
      loom_thread_loop_reblock_participation_is_uniform(context, out_plan);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Rewrite
//===----------------------------------------------------------------------===//

// Clones one body operation for the lane owning |remap|. Lane zero keeps the
// source names; other copies derive |suffix|.
static iree_status_t loom_thread_loop_reblock_clone_op(
    loom_thread_loop_reblock_context_t* context, const loom_op_t* source,
    loom_ir_remap_t* remap, const char* suffix) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_op_t* clone = NULL;
  IREE_RETURN_IF_ERROR(
      loom_ir_clone_op(&rewriter->builder, source, remap, &clone));
  const loom_value_id_t* source_results = loom_op_const_results(source);
  const loom_value_id_t* clone_results = loom_op_const_results(clone);
  for (uint16_t i = 0; i < source->result_count; ++i) {
    // Cloning disambiguates a copied name while the source is still live;
    // replace it with a name that describes the copy's role.
    IREE_RETURN_IF_ERROR(
        loom_rewriter_clear_value_name(rewriter, clone_results[i]));
    if (suffix != NULL) {
      IREE_RETURN_IF_ERROR(loom_rewriter_try_set_derived_value_name(
          rewriter, source_results[i], clone_results[i],
          iree_make_cstring_view(suffix)));
    } else {
      IREE_RETURN_IF_ERROR(loom_rewriter_copy_value_name(
          rewriter, source_results[i], clone_results[i]));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_thread_loop_reblock_initialize_remap(
    loom_thread_loop_reblock_context_t* context, loom_value_id_t source_iv,
    loom_value_id_t target_iv, loom_ir_remap_t* out_remap) {
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      context->module, context->module, context->scratch_arena,
      &(loom_ir_remap_options_t){
          .allow_unmapped_values = true,
          .remap_symbol = loom_ir_remap_symbol_callback_empty(),
      },
      out_remap));
  return loom_ir_remap_map_value(out_remap, source_iv, target_iv);
}

static iree_status_t loom_thread_loop_reblock_build_constant(
    loom_thread_loop_reblock_context_t* context, int64_t value,
    loom_type_t type, loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      &context->rewriter->builder, loom_attr_i64(value), type, location, &op));
  *out_value = loom_index_constant_result(op);
  return iree_ok_status();
}

// Builds an empty resultless scf.for over [|lower|, |upper|) and returns its
// induction value.
static iree_status_t loom_thread_loop_reblock_build_loop(
    loom_thread_loop_reblock_context_t* context, loom_value_id_t lower,
    loom_value_id_t upper, loom_value_id_t step, loom_location_id_t location,
    loom_op_t** out_loop, loom_value_id_t* out_iv) {
  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      &context->rewriter->builder, /*build_flags=*/0, lower, upper, step,
      /*iter_args=*/NULL, 0, /*result_types=*/NULL, /*tied_results=*/NULL, 0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID,
      /*unroll_factor=*/LOOM_VALUE_ID_INVALID, /*unroll_policy=*/0,
      /*unroll_schedule=*/0, location, &loop));
  *out_loop = loop;
  *out_iv =
      loom_block_arg_id(loom_region_entry_block(loom_scf_for_body(loop)), 0);
  return iree_ok_status();
}

static iree_status_t loom_thread_loop_reblock_append_report(
    loom_thread_loop_reblock_context_t* context,
    const loom_thread_loop_reblock_plan_t* plan, loom_op_t* loop) {
  if (!loom_pass_report_is_enabled(context->pass)) {
    return iree_ok_status();
  }
  loom_pass_report_detail_field_t fields[8];
  uint16_t field_count = 0;
  fields[field_count++] = loom_pass_report_detail_string_field(
      IREE_SV("outcome"), IREE_SV("reblocked"));
  fields[field_count++] = loom_pass_report_detail_string_field(
      IREE_SV("op"), loom_op_name(context->module, loop));
  fields[field_count++] =
      loom_pass_report_detail_uint64_field(IREE_SV("lanes"), plan->body.lanes);
  fields[field_count++] = loom_pass_report_detail_int64_field(
      IREE_SV("threads"), plan->dynamic_thread_count ? -1 : plan->thread_count);
  fields[field_count++] = loom_pass_report_detail_uint64_field(
      IREE_SV("loads"), plan->body.counts[LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD]);
  fields[field_count++] = loom_pass_report_detail_uint64_field(
      IREE_SV("computes"),
      plan->body.counts[LOOM_THREAD_LOOP_REBLOCK_BODY_COMPUTE]);
  fields[field_count++] = loom_pass_report_detail_uint64_field(
      IREE_SV("stores"),
      plan->body.counts[LOOM_THREAD_LOOP_REBLOCK_BODY_STORE]);
  fields[field_count++] = loom_pass_report_detail_uint64_field(
      IREE_SV("alignment_log2"), plan->body.alignment_log2);
  return loom_pass_report_append_detail(
      context->pass, IREE_SV("thread-loop-reblock"), fields, field_count);
}

static iree_status_t loom_thread_loop_reblock_rewrite(
    loom_thread_loop_reblock_context_t* context,
    const loom_thread_loop_reblock_plan_t* plan) {
  loom_module_t* module = context->module;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_op_t* loop = plan->loop;
  const loom_block_t* source_block = plan->body_block;
  const loom_value_id_t source_iv = loom_block_arg_id(source_block, 0);
  const loom_value_id_t lower = loom_scf_for_lower_bound(loop);
  const loom_value_id_t upper = loom_scf_for_upper_bound(loop);
  const loom_value_id_t step = loom_scf_for_step(loop);
  const loom_type_t index_type = loom_module_value_type(module, lower);
  const loom_location_id_t location = loop->location;
  const uint32_t lanes = plan->body.lanes;
  const loom_thread_loop_reblock_body_t* body = &plan->body;
  char suffix[24];

  loom_builder_set_before(builder, loop);
  loom_value_id_t lane_constants[LOOM_THREAD_LOOP_REBLOCK_MAX_LANES + 1];
  for (uint32_t lane = 1; lane <= lanes; ++lane) {
    IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_build_constant(
        context, (int64_t)lane, index_type, location, &lane_constants[lane]));
  }
  const loom_value_id_t one = lane_constants[1];
  const loom_value_id_t group = lane_constants[lanes];

  // Thread |start| owns the groups V*start + m*V*T.
  loom_op_t* new_lower_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_mul_build(builder, lower, group, location, &new_lower_op));
  loom_value_id_t new_step = LOOM_VALUE_ID_INVALID;
  if (plan->dynamic_thread_count) {
    loom_op_t* new_step_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_mul_build(builder, step, group, location, &new_step_op));
    new_step = loom_index_mul_result(new_step_op);
  } else {
    IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_build_constant(
        context, plan->thread_count * (int64_t)lanes, index_type, location,
        &new_step));
  }
  loom_op_t* new_loop = NULL;
  loom_value_id_t group_iv = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_build_loop(
      context, loom_index_mul_result(new_lower_op), upper, new_step, location,
      &new_loop, &group_iv));
  IREE_RETURN_IF_ERROR(loom_rewriter_try_set_derived_value_name(
      rewriter, source_iv, group_iv, IREE_SV("group")));

  loom_builder_ip_t loop_ip =
      loom_builder_enter_region(builder, new_loop, loom_scf_for_body(new_loop));
  // The group is complete when its last element is below %n. The unsigned
  // comparison keeps a wrapped sum incomplete instead of reading past %n.
  loom_op_t* group_end_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_add_build(
      builder, group_iv, group, index_type, location, &group_end_op));
  loom_op_t* complete_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cmp_build(
      builder, LOOM_INDEX_CMP_PREDICATE_ULE,
      loom_index_add_result(group_end_op), upper, location, &complete_op));
  loom_op_t* if_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
      loom_index_cmp_result(complete_op), /*result_types=*/NULL, 0,
      /*tied_results=*/NULL, 0, location, &if_op));

  // Complete group: the lanes of every load are adjacent so the view-access
  // coalescer merges them, and every store follows all loads.
  loom_builder_ip_t if_ip =
      loom_builder_enter_region(builder, if_op, loom_scf_if_then_region(if_op));
  loom_value_id_t lane_index[LOOM_THREAD_LOOP_REBLOCK_MAX_LANES];
  lane_index[0] = group_iv;
  for (uint32_t lane = 1; lane < lanes; ++lane) {
    loom_op_t* index_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_add_build(builder, group_iv,
                                              lane_constants[lane], index_type,
                                              location, &index_op));
    loom_value_id_t index = loom_index_add_result(index_op);
    // The complete-group guard bounds every lane below %n.
    const loom_predicate_t bounded = {
        .kind = LOOM_PREDICATE_LT,
        .arg_count = 2,
        .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE,
                     LOOM_PRED_ARG_NONE},
        .args = {(int64_t)index, (int64_t)upper, 0},
    };
    loom_op_t* assume_op = NULL;
    IREE_RETURN_IF_ERROR(loom_index_assume_build(
        builder, &index, 1, &bounded, 1, &index_type, 1, location, &assume_op));
    lane_index[lane] = loom_index_assume_results(assume_op).values[0];
    snprintf(suffix, sizeof(suffix), "lane%" PRIu32, lane);
    IREE_RETURN_IF_ERROR(loom_rewriter_try_set_derived_value_name(
        rewriter, source_iv, lane_index[lane], iree_make_cstring_view(suffix)));
  }
  loom_ir_remap_t lane_remap[LOOM_THREAD_LOOP_REBLOCK_MAX_LANES];
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_initialize_remap(
        context, source_iv, lane_index[lane], &lane_remap[lane]));
  }
  // Loads are cloned access-major so the lanes of one view stay adjacent
  // for the coalescer.
  for (uint32_t i = 0; i < body->counts[LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD];
       ++i) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const char* lane_suffix = NULL;
      if (lane != 0) {
        snprintf(suffix, sizeof(suffix), "lane%" PRIu32, lane);
        lane_suffix = suffix;
      }
      IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_clone_op(
          context, body->ops[LOOM_THREAD_LOOP_REBLOCK_BODY_LOAD][i],
          &lane_remap[lane], lane_suffix));
    }
  }
  for (uint32_t kind = LOOM_THREAD_LOOP_REBLOCK_BODY_COMPUTE;
       kind <= LOOM_THREAD_LOOP_REBLOCK_BODY_STORE; ++kind) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const char* lane_suffix = NULL;
      if (lane != 0) {
        snprintf(suffix, sizeof(suffix), "lane%" PRIu32, lane);
        lane_suffix = suffix;
      }
      for (uint32_t i = 0; i < body->counts[kind]; ++i) {
        IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_clone_op(
            context, body->ops[kind][i], &lane_remap[lane], lane_suffix));
      }
    }
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &yield_op));
  loom_builder_restore(builder, if_ip);

  // Partial group: at most lanes - 1 scalar iterations.
  loom_builder_ip_t else_ip =
      loom_builder_enter_region(builder, if_op, loom_scf_if_else_region(if_op));
  loom_op_t* tail_loop = NULL;
  loom_value_id_t tail_iv = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_build_loop(
      context, group_iv, upper, one, location, &tail_loop, &tail_iv));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_copy_value_name(rewriter, source_iv, tail_iv));
  loom_builder_ip_t tail_ip = loom_builder_enter_region(
      builder, tail_loop, loom_scf_for_body(tail_loop));
  loom_ir_remap_t tail_remap = {0};
  IREE_RETURN_IF_ERROR(loom_thread_loop_reblock_initialize_remap(
      context, source_iv, tail_iv, &tail_remap));
  for (const loom_op_t* op = source_block->first_op; op != plan->yield;
       op = op->next_op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_thread_loop_reblock_clone_op(context, op, &tail_remap, "tail"));
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &yield_op));
  loom_builder_restore(builder, tail_ip);
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &yield_op));
  loom_builder_restore(builder, else_ip);

  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &yield_op));
  loom_builder_restore(builder, loop_ip);

  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, loop));

  ++context->statistics->loops_reblocked;
  context->statistics->lanes_materialized += plan->body.lanes;
  return loom_thread_loop_reblock_append_report(context, plan, new_loop);
}

//===----------------------------------------------------------------------===//
// Pass entry point
//===----------------------------------------------------------------------===//

typedef struct loom_thread_loop_reblock_collector_t {
  // Resultless loops in source preorder.
  loom_op_t** loops;
  iree_host_size_t count;
  iree_host_size_t capacity;
  iree_arena_allocator_t* arena;
} loom_thread_loop_reblock_collector_t;

static iree_status_t loom_thread_loop_reblock_collect(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_scf_for_isa(op) || op->result_count != 0 ||
      iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
  loom_thread_loop_reblock_collector_t* collector = user_data;
  if (collector->count == collector->capacity) {
    IREE_RETURN_IF_ERROR(
        iree_arena_grow_array(collector->arena, collector->count,
                              collector->count + 1, sizeof(*collector->loops),
                              &collector->capacity, (void**)&collector->loops));
  }
  collector->loops[collector->count++] = op;
  return iree_ok_status();
}

iree_status_t loom_thread_loop_reblock_run(loom_pass_t* pass,
                                           loom_module_t* module,
                                           loom_func_like_t function) {
  if (!loom_func_like_body(function)) {
    return iree_ok_status();
  }
  // Plans are selected from the original function snapshot before any
  // rewrite. A candidate body contains no regions, so candidates never nest
  // and one rewrite cannot invalidate another candidate's plan.
  iree_arena_allocator_t plan_arena;
  iree_arena_initialize(pass->arena->block_pool, &plan_arena);
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(pass->arena->block_pool, &scratch_arena);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_thread_loop_reblock_context_t context = {
      .pass = pass,
      .statistics = loom_thread_loop_reblock_statistics(pass),
      .module = module,
      .rewriter = &rewriter,
      .function = function,
      .plan_arena = &plan_arena,
      .scratch_arena = &scratch_arena,
  };
  loom_thread_loop_reblock_collector_t collector = {.arena = &plan_arena};
  loom_thread_loop_reblock_plan_t* plans = NULL;
  iree_host_size_t plan_count = 0;
  bool changed = false;

  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  iree_status_t status = loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){.fn = loom_thread_loop_reblock_collect,
                             .user_data = &collector},
      &walk_result);
  if (iree_status_is_ok(status) && collector.count != 0) {
    status = loom_pass_value_facts_acquire(
        pass, module,
        loom_pass_value_fact_scope_conditioned_function_for_target(
            function,
            loom_target_function_version_target_facts(pass->function_version)),
        &context.fact_table);
  }
  if (iree_status_is_ok(status) && collector.count != 0) {
    status = iree_arena_allocate_array(&plan_arena, collector.count,
                                       sizeof(*plans), (void**)&plans);
  }
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < collector.count;
       ++i) {
    bool planned = false;
    if (iree_status_is_ok(status)) {
      status = loom_thread_loop_reblock_plan_loop(&context, collector.loops[i],
                                                  &plans[plan_count], &planned);
    }
    if (!planned) {
      continue;
    }
    // Remap storage is per rewrite; the plan arrays outlive it.
    iree_arena_reset(&scratch_arena);
    if (iree_status_is_ok(status)) {
      status = loom_thread_loop_reblock_rewrite(&context, &plans[plan_count]);
    }
    ++plan_count;
    changed = true;
  }

  loom_rewriter_deinitialize(&rewriter);
  iree_arena_deinitialize(&scratch_arena);
  iree_arena_deinitialize(&plan_arena);
  if (changed && iree_status_is_ok(status)) {
    if (pass->value_facts) {
      loom_pass_value_fact_owner_invalidate(pass->value_facts);
    }
    loom_pass_mark_changed(pass);
  }
  return status;
}
