// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scf/hoist_region_loads.h"

#include <string.h>

#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/walk.h"

// Wavefront hardware issues instructions in program order, so a load is not
// in flight until every earlier instruction of its block has issued. A load
// that follows a long dependent chain (a reduction, a nested loop) therefore
// pays its full memory latency after that chain even when its address is
// already known. Moving such a load to the earliest position after its
// operands' definitions overlaps the latency with the chain instead. Only
// the load moves, within its own block, and only across pure work that does
// not write memory, so the executed read set and every result are unchanged.

#define LOOM_HOIST_REGION_LOADS_STATISTICS(V, statistics_type)          \
  V(statistics_type, loads_hoisted, "loads-hoisted",                    \
    "Number of loads or load-only conditionals hoisted above pure work.")

LOOM_PASS_STATISTICS_DEFINE(loom_hoist_region_loads_statistics,
                            loom_hoist_region_loads_statistics_t,
                            LOOM_HOIST_REGION_LOADS_STATISTICS)

static const loom_pass_info_t loom_hoist_region_loads_pass_info_storage = {
    .name = IREE_SVL("hoist-region-loads"),
    .description = IREE_SVL(
        "Hoist address-known loads above independent pure work in their "
        "block."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_hoist_region_loads_statistics_layout,
};

const loom_pass_info_t* loom_hoist_region_loads_pass_info(void) {
  return &loom_hoist_region_loads_pass_info_storage;
}

static bool loom_hoist_region_loads_op_may_write(const loom_module_t* module,
                                                 const loom_op_t* op) {
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  return loom_traits_may_write(traits) ||
         iree_any_bit_set(traits, LOOM_TRAIT_UNKNOWN_EFFECTS |
                                      LOOM_TRAIT_NON_DETERMINISTIC |
                                      LOOM_TRAIT_OBSERVABLE_EFFECT);
}

static bool loom_hoist_region_loads_regions_have_write(
    const loom_module_t* op_module, const loom_op_t* op, int depth) {
  if (depth > 16) return true;
  for (uint8_t i = 0; i < op->region_count; ++i) {
    loom_region_t* region = loom_op_regions((loom_op_t*)op)[i];
    if (!region) continue;
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* child = NULL;
      loom_block_for_each_op(block, child) {
        if (loom_hoist_region_loads_op_may_write(op_module, child) ||
            loom_hoist_region_loads_regions_have_write(op_module, child,
                                                       depth + 1)) {
          return true;
        }
      }
    }
  }
  return false;
}

// Pure work whose nested regions do not write memory may be crossed.
static bool loom_hoist_region_loads_can_cross(const loom_module_t* module,
                                              const loom_op_t* op) {
  if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) return false;
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  if (!iree_any_bit_set(traits, LOOM_TRAIT_PURE) ||
      iree_any_bit_set(traits, LOOM_TRAIT_TERMINATOR | LOOM_TRAIT_HINT |
                                   LOOM_TRAIT_UNIQUE_IDENTITY)) {
    return false;
  }
  if (loom_hoist_region_loads_op_may_write(module, op)) return false;
  return !loom_hoist_region_loads_regions_have_write(module, op, 0);
}

static bool loom_hoist_region_loads_is_load(const loom_op_t* op) {
  return (loom_view_load_isa(op) || loom_vector_load_isa(op)) &&
      !iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD);
}

// A conditional whose arms are only pure leaf operations plus loads behaves
// like a load for scheduling purposes.
static bool loom_hoist_region_loads_is_load_conditional(
    const loom_module_t* module, const loom_op_t* op) {
  if (!loom_scf_if_isa(op) || !loom_scf_if_else_region(op) ||
      iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return false;
  }
  bool has_load = false;
  for (uint8_t i = 0; i < op->region_count; ++i) {
    loom_region_t* region = loom_op_regions((loom_op_t*)op)[i];
    if (!region || region->block_count != 1) return false;
    loom_op_t* child = NULL;
    loom_block_for_each_op(loom_region_entry_block(region), child) {
      if (loom_scf_yield_isa(child)) continue;
      if (child->region_count != 0) return false;
      if (loom_hoist_region_loads_is_load(child)) {
        has_load = true;
        continue;
      }
      if (!loom_hoist_region_loads_can_cross(module, child)) return false;
    }
  }
  return has_load;
}

typedef struct loom_hoist_region_loads_context_t {
  loom_module_t* module;
  loom_rewriter_t* rewriter;
  loom_rewriter_t rewriter_storage;
  loom_hoist_region_loads_statistics_t* statistics;
  bool changed;
} loom_hoist_region_loads_context_t;

static void loom_hoist_region_loads_collect_operands(
    const loom_op_t* op, loom_value_id_t* out, uint32_t capacity,
    uint32_t* inout_count) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count && *inout_count < capacity; ++i) {
    out[(*inout_count)++] = operands[i];
  }
  for (uint8_t r = 0; r < op->region_count; ++r) {
    loom_region_t* region = loom_op_regions((loom_op_t*)op)[r];
    if (!region) continue;
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* child = NULL;
      loom_block_for_each_op(block, child) {
        loom_hoist_region_loads_collect_operands(child, out, capacity,
                                                 inout_count);
      }
    }
  }
}

static int32_t loom_hoist_region_loads_position(const loom_op_t* const* ops,
                                                uint32_t count,
                                                const loom_op_t* op) {
  for (uint32_t i = 0; i < count; ++i) {
    if (ops[i] == op) return (int32_t)i;
  }
  return -1;
}

static void loom_hoist_region_loads_process_block(
    loom_hoist_region_loads_context_t* ctx, loom_block_t* block) {
  const uint32_t cap = 512;
  const loom_op_t** ops = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          ctx->rewriter->arena, cap, sizeof(*ops), (void**)&ops))) {
    return;
  }
  for (int round = 0; round < 64; ++round) {
    uint32_t count = 0;
    loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      if (loom_scf_yield_isa(op) || count == cap) break;
      ops[count++] = op;
    }
    bool moved = false;
    for (uint32_t i = 0; i < count && !moved; ++i) {
      loom_op_t* candidate = (loom_op_t*)ops[i];
      if (!loom_hoist_region_loads_is_load(candidate) &&
          !loom_hoist_region_loads_is_load_conditional(ctx->module, candidate)) {
        continue;
      }
      int32_t target = 0;
      // Every value the candidate's subtree reads, including region captures,
      // must already be defined at the destination.
      loom_value_id_t captured[256];
      uint32_t captured_count = 0;
      loom_hoist_region_loads_collect_operands(candidate, captured,
                                                IREE_ARRAYSIZE(captured),
                                                &captured_count);
      for (uint32_t k = 0; k < captured_count; ++k) {
        const loom_value_t* value = loom_module_value(ctx->module, captured[k]);
        if (loom_value_is_block_arg(value)) continue;
        const loom_op_t* def = loom_value_def_op(value);
        const int32_t at = loom_hoist_region_loads_position(ops, count, def);
        if (at >= 0 && at + 1 > target) target = at + 1;
      }
      int32_t j = (int32_t)i;
      while (j - 1 >= target &&
             loom_hoist_region_loads_can_cross(ctx->module, ops[j - 1])) {
        --j;
      }
      if (j == (int32_t)i) continue;
      if (!iree_status_is_ok(loom_rewriter_move_before(
              ctx->rewriter, candidate, (loom_op_t*)ops[j]))) {
        return;
      }
      ++ctx->statistics->loads_hoisted;
      ctx->changed = true;
      moved = true;
    }
    if (!moved) return;
  }
}

iree_status_t loom_hoist_region_loads_run(loom_pass_t* pass,
                                          loom_module_t* module,
                                          loom_func_like_t function) {
  loom_region_t* body = loom_func_like_body(function);
  if (!body) return iree_ok_status();
  loom_hoist_region_loads_context_t ctx = {
      .module = module,
      .statistics = loom_hoist_region_loads_statistics(pass),
  };
  loom_rewriter_initialize(&ctx.rewriter_storage, module, pass->arena);
  ctx.rewriter = &ctx.rewriter_storage;
  loom_region_t* regions[256];
  uint32_t region_count = 0;
  regions[region_count++] = body;
  while (region_count != 0) {
    loom_region_t* region = regions[--region_count];
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* op = NULL;
      loom_block_for_each_op(block, op) {
        for (uint8_t i = 0; i < op->region_count && region_count < 256; ++i) {
          loom_region_t* child = loom_op_regions(op)[i];
          if (child && child->block_count != 0) regions[region_count++] = child;
        }
      }
      loom_hoist_region_loads_process_block(&ctx, block);
    }
  }
  loom_rewriter_deinitialize(ctx.rewriter);
  if (ctx.changed) {
    if (pass->value_facts) loom_pass_value_fact_owner_invalidate(pass->value_facts);
    loom_pass_mark_changed(pass);
  }
  return iree_ok_status();
}
