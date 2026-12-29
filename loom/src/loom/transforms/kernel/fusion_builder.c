// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/kernel/fusion_builder.h"

#include <string.h>

#include "loom/analysis/kernel_fusion_policy.h"
#include "loom/ir/ir.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/mutation.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/canonicalize.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/cleanup/expression_scope.h"

static iree_status_t loom_kernel_fusion_build_index_constant(
    loom_builder_t* builder, int64_t value, loom_location_id_t location,
    loom_value_id_t* out_value) {
  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(value), loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      location, &constant_op));
  *out_value = loom_index_constant_result(constant_op);
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_build_static_config(
    loom_builder_t* builder, loom_op_t* kernel_op,
    const loom_target_workgroup_size_t* size, const uint32_t counts[3],
    loom_location_id_t location) {
  loom_builder_ip_t saved = loom_builder_enter_region(
      builder, kernel_op, loom_kernel_def_config(kernel_op));
  loom_value_id_t count_x = LOOM_VALUE_ID_INVALID;
  loom_value_id_t count_y = LOOM_VALUE_ID_INVALID;
  loom_value_id_t count_z = LOOM_VALUE_ID_INVALID;
  loom_value_id_t size_x = LOOM_VALUE_ID_INVALID;
  loom_value_id_t size_y = LOOM_VALUE_ID_INVALID;
  loom_value_id_t size_z = LOOM_VALUE_ID_INVALID;
  iree_status_t status = loom_kernel_fusion_build_index_constant(
      builder, (int64_t)counts[0], location, &count_x);
  if (iree_status_is_ok(status)) {
    status = loom_kernel_fusion_build_index_constant(
        builder, (int64_t)counts[1], location, &count_y);
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_fusion_build_index_constant(
        builder, (int64_t)counts[2], location, &count_z);
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_fusion_build_index_constant(builder, (int64_t)size->x,
                                                     location, &size_x);
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_fusion_build_index_constant(builder, (int64_t)size->y,
                                                     location, &size_y);
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_fusion_build_index_constant(builder, (int64_t)size->z,
                                                     location, &size_z);
  }
  if (iree_status_is_ok(status)) {
    loom_op_t* config_op = NULL;
    status = loom_kernel_launch_config_build(
        builder, /*build_flags=*/0, count_x, count_y, count_z, size_x, size_y,
        size_z, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
        LOOM_VALUE_ID_INVALID, location, &config_op);
  }
  loom_builder_restore(builder, saved);
  return status;
}

// The seam barrier kinds that precede a consumer body in a fused kernel. A
// kernel.barrier fences only its named memory space, so a global barrier
// cannot retire workgroup accesses and the reverse; each kind is tracked
// on its own.
typedef struct loom_kernel_fusion_seam_barriers_t {
  bool workgroup_acq_rel;
  bool global_acq_rel;
} loom_kernel_fusion_seam_barriers_t;

static bool loom_kernel_fusion_is_seam_barrier(
    const loom_op_t* op, loom_value_fact_memory_space_t memory_space) {
  return loom_kernel_barrier_isa(op) &&
         loom_kernel_barrier_memory_space(op) == memory_space &&
         loom_kernel_barrier_scope(op) == LOOM_ATOMIC_SCOPE_WORKGROUP &&
         loom_kernel_barrier_ordering(op) == LOOM_ATOMIC_ORDERING_ACQ_REL;
}

static void loom_kernel_fusion_record_seam_barrier(
    const loom_op_t* op, loom_kernel_fusion_seam_barriers_t* seam) {
  seam->workgroup_acq_rel |= loom_kernel_fusion_is_seam_barrier(
      op, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP);
  seam->global_acq_rel |= loom_kernel_fusion_is_seam_barrier(
      op, LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL);
}

// True when |op| neither reads nor writes memory nor fences it, so a barrier
// next to it still borders the accesses it orders.
static bool loom_kernel_fusion_op_is_pure(const loom_module_t* module,
                                          const loom_op_t* op) {
  const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  return !loom_traits_may_read(traits) && !loom_traits_may_write(traits) &&
         !iree_any_bit_set(traits, LOOM_TRAIT_MEMORY_FENCE);
}

// Returns the barrier that ends a producer body's memory activity, or NULL
// when the body's last effectful op is not a barrier. Only pure ops may
// follow it.
static const loom_op_t* loom_kernel_fusion_trailing_barrier(
    const loom_module_t* module, const loom_op_t* producer) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(producer));
  const loom_op_t* last_effectful = NULL;
  loom_op_t* op = NULL;
  loom_block_for_each_op(entry, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_kernel_return_isa(op) ||
        loom_kernel_fusion_op_is_pure(module, op)) {
      continue;
    }
    last_effectful = op;
  }
  return last_effectful != NULL && loom_kernel_barrier_isa(last_effectful)
             ? last_effectful
             : NULL;
}

// Returns the first barrier of a consumer body before any memory access, or
// NULL when an effectful op that is not a barrier comes first. Only pure ops
// may precede it.
static const loom_op_t* loom_kernel_fusion_leading_barrier(
    const loom_module_t* module, const loom_op_t* consumer) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(consumer));
  loom_op_t* op = NULL;
  loom_block_for_each_op(entry, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_kernel_return_isa(op) ||
        loom_kernel_fusion_op_is_pure(module, op)) {
      continue;
    }
    return loom_kernel_barrier_isa(op) ? op : NULL;
  }
  return NULL;
}

// State for omitting the consumer's leading barriers that the seam run
// already provides. The run covers the pure ops and barriers before the
// consumer's first memory access; pure ops are cloned, redundant barriers
// are not.
typedef struct loom_kernel_fusion_leading_skip_t {
  uint16_t remaining;
  bool in_run;
} loom_kernel_fusion_leading_skip_t;

// Returns true when |op| is a leading barrier to omit.
static bool loom_kernel_fusion_skip_leading_barrier(
    loom_kernel_fusion_leading_skip_t* skip, const loom_module_t* module,
    const loom_op_t* op) {
  if (!skip->in_run) {
    return false;
  }
  if (loom_kernel_fusion_op_is_pure(module, op)) {
    return false;
  }
  skip->in_run = false;
  if (!loom_kernel_barrier_isa(op) || skip->remaining == 0) {
    return false;
  }
  --skip->remaining;
  return true;
}

// Counts the leading barriers of |consumer| that the seam run |seam| already
// makes redundant: a barrier adds nothing when an equivalent one precedes it
// with only barriers and pure ops in between. A retained leading barrier
// joins the run for the barriers after it.
static uint16_t loom_kernel_fusion_redundant_leading_barriers(
    const loom_module_t* module, const loom_op_t* consumer,
    loom_kernel_fusion_seam_barriers_t seam) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(consumer));
  uint16_t skip = 0;
  bool in_run = true;
  loom_op_t* op = NULL;
  loom_block_for_each_op(entry, op) {
    if (!in_run) {
      break;
    }
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_kernel_return_isa(op) ||
        loom_kernel_fusion_op_is_pure(module, op)) {
      continue;
    }
    in_run = false;
    if (!loom_kernel_barrier_isa(op)) {
      break;
    }
    in_run = true;
    const bool redundant =
        (seam.workgroup_acq_rel &&
         loom_kernel_fusion_is_seam_barrier(
             op, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP)) ||
        (seam.global_acq_rel &&
         loom_kernel_fusion_is_seam_barrier(
             op, LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL));
    if (redundant) {
      ++skip;
      continue;
    }
    loom_kernel_fusion_record_seam_barrier(op, &seam);
  }
  return skip;
}

// True when the memory access at |ordinal| of a body reaches a kernel
// parameter. Only such accesses are recorded as endpoints; accesses to
// kernel-private staging never are.
static bool loom_kernel_fusion_endpoint_is_parameter(
    const loom_kernel_body_summary_t* body, uint16_t ordinal) {
  if (body == NULL || ordinal == UINT16_MAX) {
    return false;
  }
  for (uint16_t i = 0; i < body->memory_endpoint_count; ++i) {
    if (body->memory_endpoints[i].ordinal == ordinal) {
      return true;
    }
  }
  return false;
}

// Clones a kernel body, omitting the |skip_leading| leading barriers that
// the caller has proven redundant at a fusion seam.
static iree_status_t loom_kernel_fusion_clone_body(
    loom_module_t* source_module, const loom_op_t* source_kernel_op,
    loom_module_t* target_module, loom_builder_t* builder,
    const loom_value_id_t* target_arguments, uint16_t target_argument_offset,
    uint16_t skip_leading, iree_arena_allocator_t* arena) {
  const loom_region_t* source_body = loom_kernel_def_body(source_kernel_op);
  const loom_block_t* source_entry = loom_region_const_entry_block(source_body);
  if (!source_entry ||
      (source_entry->arg_count != 0 && target_arguments == NULL)) {
    return iree_ok_status();
  }
  loom_ir_remap_t remap = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(source_module, target_module,
                                                arena, NULL, &remap));
  if (source_entry->arg_count != 0) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
        &remap, source_entry->arg_ids,
        target_arguments + target_argument_offset, source_entry->arg_count));
  }
  if (skip_leading == 0) {
    const loom_ir_clone_block_options_t clone_options = {
        .omit_terminators = true,
    };
    return loom_ir_clone_block_ops(builder, source_entry, &remap,
                                   &clone_options);
  }
  loom_kernel_fusion_leading_skip_t skip = {
      .remaining = skip_leading, .in_run = skip_leading != 0};
  loom_op_t* op = NULL;
  loom_block_for_each_op(source_entry, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    if (loom_kernel_return_isa(op)) {
      break;
    }
    if (loom_kernel_fusion_skip_leading_barrier(&skip, source_module, op)) {
      continue;
    }
    loom_op_t* clone = NULL;
    IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, &remap, &clone));
  }
  return iree_ok_status();
}


typedef struct loom_kernel_fusion_coord_map_t {
  // Linear workgroup index value in the fused 1D grid.
  loom_value_id_t linear_wg;
  // Original workgroup grid dimensions in x, y, z order.
  uint32_t wg_dims[3];
  // Original workgroup size dimensions in x, y, z order.
  uint32_t orig_sizes[3];
  // True when workitem ids/sizes must be decoded from |linear_thread|.
  bool remap_workitem;
  // Linear workitem index in the fused workgroup when remapping.
  loom_value_id_t linear_thread;
} loom_kernel_fusion_coord_map_t;

static iree_status_t loom_kernel_fusion_emit_index_mul_constant(
    loom_builder_t* builder, loom_value_id_t value, uint64_t factor,
    loom_location_id_t location, loom_value_id_t* out_value) {
  *out_value = value;
  if (factor == 1) {
    return iree_ok_status();
  }
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
      builder, (int64_t)factor, location, &constant));
  loom_op_t* mul_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_mul_build(builder, value, constant, location, &mul_op));
  *out_value = loom_index_mul_result(mul_op);
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_emit_coordinate_from_linear(
    loom_builder_t* builder, loom_value_id_t linear, const uint32_t dims[3],
    uint8_t dimension, loom_location_id_t location,
    loom_value_id_t* out_value) {
  const uint64_t dim = dims[dimension];
  if (dim <= 1) {
    return loom_kernel_fusion_build_index_constant(builder, 0, location,
                                                   out_value);
  }
  uint64_t lower = 1;
  for (uint8_t d = 0; d < dimension; ++d) {
    lower *= dims[d];
  }
  loom_value_id_t quotient = linear;
  if (lower != 1) {
    loom_value_id_t lower_value = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
        builder, (int64_t)lower, location, &lower_value));
    loom_op_t* div_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_div_build(builder, linear, lower_value, location, &div_op));
    quotient = loom_index_div_result(div_op);
  }
  // The clamped linear index is already in [0, extent), so the outermost
  // non-unit dimension needs no remainder. Avoiding it preserves range facts
  // that target lowering uses to prove original workgroup-index bounds.
  const bool has_higher_dimensions =
      (dimension == 0 && (dims[1] > 1 || dims[2] > 1)) ||
      (dimension == 1 && dims[2] > 1);
  if (!has_higher_dimensions) {
    *out_value = quotient;
    return iree_ok_status();
  }
  loom_value_id_t dim_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
      builder, (int64_t)dim, location, &dim_value));
  loom_op_t* rem_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_rem_build(builder, quotient, dim_value, location, &rem_op));
  *out_value = loom_index_rem_result(rem_op);
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_assume_linear_range(
    loom_builder_t* builder, loom_value_id_t linear, uint64_t extent,
    loom_location_id_t location, loom_value_id_t* out_value) {
  *out_value = linear;
  if (extent == 0) {
    return iree_ok_status();
  }
  const loom_predicate_t predicate = {
      .kind = LOOM_PREDICATE_RANGE,
      .arg_count = 3,
      .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                   LOOM_PRED_ARG_CONST},
      .args = {(int64_t)linear, 0, (int64_t)(extent - 1)},
  };
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* assume_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_assume_build(builder, &linear, 1, &predicate,
                                               1, &index_type, 1, location,
                                               &assume_op));
  *out_value = loom_index_assume_results(assume_op).values[0];
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_collect_dispatch_intrinsics(
    loom_region_t* region, iree_arena_allocator_t* arena,
    loom_op_t*** inout_ops, iree_host_size_t* inout_count,
    iree_host_size_t* inout_capacity) {
  loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      if (op->kind == LOOM_OP_KERNEL_WORKGROUP_ID ||
          op->kind == LOOM_OP_KERNEL_WORKGROUP_COUNT ||
          op->kind == LOOM_OP_KERNEL_WORKITEM_ID ||
          op->kind == LOOM_OP_KERNEL_WORKGROUP_SIZE ||
          op->kind == LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID) {
        if (*inout_count >= *inout_capacity) {
          const iree_host_size_t new_capacity =
              *inout_capacity == 0 ? 16 : *inout_capacity * 2;
          loom_op_t** grown = NULL;
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              arena, new_capacity, sizeof(*grown), (void**)&grown));
          if (*inout_count != 0) {
            memcpy(grown, *inout_ops, *inout_count * sizeof(*grown));
          }
          *inout_ops = grown;
          *inout_capacity = new_capacity;
        }
        (*inout_ops)[(*inout_count)++] = op;
      }
      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t i = 0; i < op->region_count; ++i) {
        if (regions[i] && regions[i]->block_count != 0) {
          IREE_RETURN_IF_ERROR(loom_kernel_fusion_collect_dispatch_intrinsics(
              regions[i], arena, inout_ops, inout_count, inout_capacity));
        }
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_rewrite_branch_intrinsics(
    loom_module_t* module, loom_region_t* region,
    const loom_kernel_fusion_coord_map_t* map, iree_arena_allocator_t* arena) {
  loom_op_t** ops = NULL;
  iree_host_size_t op_count = 0;
  iree_host_size_t op_capacity = 0;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_collect_dispatch_intrinsics(
      region, arena, &ops, &op_count, &op_capacity));
  if (op_count == 0) {
    return iree_ok_status();
  }
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, arena);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < op_count && iree_status_is_ok(status); ++i) {
    loom_op_t* op = ops[i];
    const loom_location_id_t location = op->location;
    loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
    bool replace = true;
    if (op->kind == LOOM_OP_KERNEL_WORKGROUP_ID) {
      loom_builder_set_before(&builder, op);
      const loom_kernel_dimension_t dimension =
          loom_kernel_workgroup_id_dimension(op);
      status = loom_kernel_fusion_emit_coordinate_from_linear(
          &builder, map->linear_wg, map->wg_dims, (uint8_t)dimension, location,
          &replacement);
    } else if (op->kind == LOOM_OP_KERNEL_WORKGROUP_COUNT) {
      loom_builder_set_before(&builder, op);
      const loom_kernel_dimension_t dimension =
          loom_kernel_workgroup_count_dimension(op);
      status = loom_kernel_fusion_build_index_constant(
          &builder, (int64_t)map->wg_dims[dimension], location, &replacement);
    } else if (op->kind == LOOM_OP_KERNEL_WORKITEM_ID) {
      if (!map->remap_workitem) {
        replace = false;
      } else {
        loom_builder_set_before(&builder, op);
        const loom_kernel_dimension_t dimension =
            loom_kernel_workitem_id_dimension(op);
        status = loom_kernel_fusion_emit_coordinate_from_linear(
            &builder, map->linear_thread, map->orig_sizes, (uint8_t)dimension,
            location, &replacement);
      }
    } else if (op->kind == LOOM_OP_KERNEL_WORKGROUP_SIZE) {
      if (!map->remap_workitem) {
        replace = false;
      } else {
        loom_builder_set_before(&builder, op);
        const loom_kernel_dimension_t dimension =
            loom_kernel_workgroup_size_dimension(op);
        status = loom_kernel_fusion_build_index_constant(
            &builder, (int64_t)map->orig_sizes[dimension], location,
            &replacement);
      }
    } else {
      loom_builder_set_before(&builder, op);
      const loom_kernel_dimension_t dimension =
          loom_kernel_workitem_dispatch_id_dimension(op);
      loom_value_id_t wg_coordinate = LOOM_VALUE_ID_INVALID;
      status = loom_kernel_fusion_emit_coordinate_from_linear(
          &builder, map->linear_wg, map->wg_dims, (uint8_t)dimension, location,
          &wg_coordinate);
      loom_value_id_t wi_coordinate = LOOM_VALUE_ID_INVALID;
      if (iree_status_is_ok(status)) {
        if (map->remap_workitem) {
          status = loom_kernel_fusion_emit_coordinate_from_linear(
              &builder, map->linear_thread, map->orig_sizes, (uint8_t)dimension,
              location, &wi_coordinate);
        } else {
          loom_op_t* workitem_op = NULL;
          status = loom_kernel_workitem_id_build(
              &builder, dimension, index_type, location, &workitem_op);
          if (iree_status_is_ok(status)) {
            wi_coordinate = loom_kernel_workitem_id_result(workitem_op);
          }
        }
      }
      loom_value_id_t base = LOOM_VALUE_ID_INVALID;
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_emit_index_mul_constant(
            &builder, wg_coordinate, map->orig_sizes[dimension], location,
            &base);
      }
      if (iree_status_is_ok(status)) {
        loom_op_t* add_op = NULL;
        status = loom_index_add_build(&builder, base, wi_coordinate, index_type,
                                      location, &add_op);
        if (iree_status_is_ok(status)) {
          replacement = loom_index_add_result(add_op);
        }
      }
    }
    if (iree_status_is_ok(status) && replace) {
      status = loom_rewriter_replace_all_uses_and_erase(&rewriter, op,
                                                        &replacement, 1);
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

static iree_status_t loom_kernel_fusion_clone_branch(
    loom_module_t* source_module, loom_op_t* source_kernel_op,
    loom_module_t* target_module, loom_builder_t* builder,
    const loom_block_t* fused_entry, uint16_t target_argument_offset,
    bool guard, loom_value_id_t guard_value, loom_value_id_t guard_limit,
    loom_location_id_t location, iree_arena_allocator_t* arena) {
  iree_status_t status = iree_ok_status();
  if (guard) {
    loom_op_t* limit = NULL;
    status = loom_index_cmp_build(builder, LOOM_INDEX_CMP_PREDICATE_ULT,
                                  guard_value, guard_limit, location, &limit);
    loom_op_t* guard_if = NULL;
    if (iree_status_is_ok(status)) {
      status = loom_scf_if_build(builder, /*build_flags=*/0,
                                 loom_index_cmp_result(limit), NULL, 0, NULL, 0,
                                 location, &guard_if);
    }
    if (iree_status_is_ok(status)) {
      loom_builder_ip_t guard_saved = loom_builder_enter_region(
          builder, guard_if, loom_scf_if_then_region(guard_if));
      status = loom_kernel_fusion_clone_body(
          source_module, source_kernel_op, target_module, builder,
          fused_entry->arg_ids, target_argument_offset, /*skip_leading=*/0,
          arena);
      if (iree_status_is_ok(status)) {
        loom_op_t* guard_yield = NULL;
        status = loom_scf_yield_build(builder, NULL, 0, location, &guard_yield);
      }
      loom_builder_restore(builder, guard_saved);
    }
  } else {
    status = loom_kernel_fusion_clone_body(
        source_module, source_kernel_op, target_module, builder,
        fused_entry->arg_ids, target_argument_offset, /*skip_leading=*/0,
        arena);
  }
  return status;
}

// Broadcast the value produced by work-item zero. The original store is
// observable and retained. Only the dependent reload is replaced.
// Publishes |input| to the whole workgroup through workgroup storage, or to
// the subgroup through a broadcast. Every lane stages its value at its lane
// behind a barrier; the read takes element zero, or with |source_index|, of
// the index type and already computed before the load, the element that lane
// names: a permutation through storage.
static iree_status_t loom_kernel_fusion_broadcast(
    loom_module_t* module, loom_builder_t* builder,
    loom_kernel_exchange_t exchange, uint32_t width,
    loom_location_id_t location, loom_value_id_t input,
    loom_value_id_t source_index, loom_value_id_t* result) {
  const loom_type_t type = loom_module_value_type(module, input);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  if (exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST) {
    loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_kernel_fusion_build_index_constant(builder, 0, location, &zero));
    loom_op_t* lane = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cast_build(
        builder, zero, index_type, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
        location, &lane));
    loom_op_t* broadcast = NULL;
    IREE_RETURN_IF_ERROR(loom_kernel_subgroup_broadcast_build(
        builder, input, loom_index_cast_result(lane), type, location,
        &broadcast));
    *result = loom_kernel_subgroup_broadcast_result(broadcast);
    return iree_ok_status();
  }
  const bool vector = loom_type_is_vector(type);
  uint64_t lane_element_count = 1;
  if (vector) {
    if (!loom_type_static_element_count(type, &lane_element_count) ||
        lane_element_count == 0 || lane_element_count > UINT32_MAX ||
        loom_type_rank(type) != 1) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "vector broadcast requires a rank-1 static "
                              "vector value");
    }
  }
  const uint32_t element_bytes =
      loom_scalar_type_bitwidth(loom_type_element_type(type)) / 8;
  if (!element_bytes || width == 0 ||
      lane_element_count > UINT64_MAX / width ||
      width * lane_element_count > (uint64_t)INT64_MAX / element_bytes) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "broadcast storage size overflow");
  }
  const uint64_t total_element_count = width * lane_element_count;
  const uint64_t total_bytes = total_element_count * element_bytes;
  const loom_type_t view = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, loom_type_element_type(type),
      loom_dim_pack_static((int64_t)total_element_count), 0);
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t *bytes = NULL, *offset = NULL, *buffer = NULL, *storage = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64((int64_t)total_bytes), offset_type, location,
      &bytes));
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(0), offset_type, location, &offset));
  IREE_RETURN_IF_ERROR(loom_buffer_alloca_build(
      builder, 0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_VALUE_ID_INVALID,
      element_bytes, loom_index_constant_result(bytes), loom_type_buffer(),
      location, &buffer));
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(
      builder, loom_buffer_alloca_result(buffer),
      loom_index_constant_result(offset), view, location, &storage));
  loom_op_t* lane = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_workitem_id_build(
      builder, LOOM_KERNEL_DIMENSION_X, index_type, location, &lane));
  const loom_value_id_t x = loom_kernel_workitem_id_result(lane);
  const loom_value_id_t shared = loom_buffer_view_result(storage);
  const int64_t dynamic = INT64_MIN, zero = 0;
  loom_op_t* store = NULL;
  loom_value_id_t store_origin = x;
  if (vector && lane_element_count != 1) {
    loom_value_id_t lane_count = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
        builder, (int64_t)lane_element_count, location, &lane_count));
    loom_op_t* origin = NULL;
    IREE_RETURN_IF_ERROR(loom_index_mul_build(builder, x, lane_count,
                                              location, &origin));
    store_origin = loom_index_mul_result(origin);
  }
  if (vector) {
    IREE_RETURN_IF_ERROR(loom_vector_store_build(
        builder, 0, 0, input, shared, &store_origin, 1, &dynamic, 1, 0, 0,
        location, &store));
  } else {
    IREE_RETURN_IF_ERROR(loom_view_store_build(
        builder, 0, 0, input, shared, &store_origin, 1, &dynamic, 1, 0, 0,
        location, &store));
  }
  loom_op_t* barrier = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_barrier_build(
      builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL, location,
      &barrier));
  // The read: element zero, or the permuted lane's element, which for a
  // vector payload lies at that lane's origin in the flat staging. The
  // staging has one axis, and a dynamic read marks it in the static list.
  if (source_index != LOOM_VALUE_ID_INVALID && vector &&
      lane_element_count != 1) {
    loom_value_id_t lane_count = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
        builder, (int64_t)lane_element_count, location, &lane_count));
    loom_op_t* origin = NULL;
    IREE_RETURN_IF_ERROR(loom_index_mul_build(builder, source_index,
                                              lane_count, location, &origin));
    source_index = loom_index_mul_result(origin);
  }
  const bool permuted = source_index != LOOM_VALUE_ID_INVALID;
  const loom_value_id_t* read_dynamic = permuted ? &source_index : NULL;
  const int64_t* read_static = permuted ? &dynamic : &zero;
  loom_op_t* load = NULL;
  if (vector) {
    IREE_RETURN_IF_ERROR(loom_vector_load_build(
        builder, 0, 0, shared, read_dynamic, permuted ? 1 : 0, read_static, 1,
        0, 0, type, location, &load));
    *result = loom_vector_load_result(load);
  } else {
    IREE_RETURN_IF_ERROR(loom_view_load_build(
        builder, 0, 0, shared, read_dynamic, permuted ? 1 : 0, read_static, 1,
        0, 0, type, location, &load));
    *result = loom_view_load_result(load);
  }
  return iree_ok_status();
}

// One scalar or vector memory operation participating in forwarding.
// Moves a value between the lanes of one subgroup: the consumer reads the
// element of a permuted lane, which a subgroup shuffle realizes in registers
// without storage or a barrier. A reversal names the source lane directly;
// an xor uses the xor addressing mode with the constant itself.
// Moves |input| from the source lane to each consuming lane. A reversal and
// an xor compute their source lane from the lane id; a lane-pure index
// supplies its own, |source_index| of the index type, which the consumer's
// body already computed before its load.
static iree_status_t loom_kernel_fusion_shuffle(
    loom_module_t* module, loom_builder_t* builder,
    const loom_kernel_lane_access_t* access, uint32_t width,
    loom_location_id_t location, loom_value_id_t input,
    loom_value_id_t source_index, loom_value_id_t* result) {
  const loom_type_t type = loom_module_value_type(module, input);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* lane = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_workitem_id_build(
      builder, LOOM_KERNEL_DIMENSION_X, index_type, location, &lane));
  loom_op_t* lane_i32 = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      builder, loom_kernel_workitem_id_result(lane), index_type, i32_type,
      location, &lane_i32));
  loom_value_id_t source = LOOM_VALUE_ID_INVALID;
  if (access->permute == LOOM_KERNEL_LANE_PERMUTE_INDEX) {
    if (source_index == LOOM_VALUE_ID_INVALID) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "lane-pure exchange without its index");
    }
    loom_op_t* cast = NULL;
    IREE_RETURN_IF_ERROR(loom_index_cast_build(builder, source_index,
                                               index_type, i32_type, location,
                                               &cast));
    source = loom_index_cast_result(cast);
  } else if (access->permute == LOOM_KERNEL_LANE_PERMUTE_REVERSE) {
    loom_op_t* last = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_i64((int64_t)width - 1), i32_type, location, &last));
    loom_op_t* reversed = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_subi_build(
        builder, /*instance_flags=*/0, loom_scalar_constant_result(last),
        loom_index_cast_result(lane_i32), i32_type, location, &reversed));
    source = loom_scalar_subi_result(reversed);
  } else {
    loom_op_t* mask = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_i64(access->permute_offset), i32_type, location,
        &mask));
    loom_op_t* xored = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_xori_build(
        builder, loom_index_cast_result(lane_i32),
        loom_scalar_constant_result(mask), i32_type, location, &xored));
    source = loom_scalar_xori_result(xored);
  }
  loom_op_t* lanes = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(width), i32_type, location, &lanes));
  loom_op_t* shuffle = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_shuffle_build(
      builder,
      access->permute == LOOM_KERNEL_LANE_PERMUTE_XOR
          ? LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_XOR
          : LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_INDEX,
      input, source, loom_scalar_constant_result(lanes), type, location,
      &shuffle));
  *result = loom_kernel_subgroup_shuffle_result(shuffle);
  return iree_ok_status();
}

static bool loom_kernel_fusion_access(const loom_op_t* op, bool* out_store,
                                      bool* out_vector, bool* out_masked,
                                      loom_value_id_t* out_value) {
  *out_store = false;
  *out_vector = false;
  *out_masked = false;
  *out_value = LOOM_VALUE_ID_INVALID;
  switch (op->kind) {
    case LOOM_OP_VIEW_LOAD:
      *out_value = loom_view_load_result(op);
      return true;
    case LOOM_OP_VIEW_STORE:
      *out_store = true;
      *out_value = loom_view_store_value(op);
      return true;
    case LOOM_OP_VECTOR_LOAD:
      *out_vector = true;
      *out_value = loom_vector_load_result(op);
      return true;
    case LOOM_OP_VECTOR_STORE:
      *out_store = true;
      *out_vector = true;
      *out_value = loom_vector_store_value(op);
      return true;
    case LOOM_OP_VECTOR_LOAD_MASK:
      *out_vector = true;
      *out_masked = true;
      *out_value = loom_vector_load_mask_result(op);
      return true;
    case LOOM_OP_VECTOR_STORE_MASK:
      *out_store = true;
      *out_vector = true;
      *out_masked = true;
      *out_value = loom_vector_store_mask_value(op);
      return true;
    default:
      return false;
  }
}

// One conversion pair that forwarding would create across the kernel
// boundary: the producer converts right before its store and the consumer
// converts the loaded value straight back. When the consumer conversion
// exactly inverts the producer conversion, the fused body uses the producer's
// original operand and keeps neither conversion.
typedef struct loom_kernel_fusion_conversion_fold_t {
  // Producer conversion in the source body, or NULL when nothing folds.
  const loom_op_t* producer_conversion;
  // The exact widening the producer conversion undoes, when the stored value
  // is a narrowing that provably loses nothing; NULL for an inverted pair.
  const loom_op_t* wide_conversion;
  // Consumer load result in the source body that carries the stored value.
  loom_value_id_t consumer_load_result;
  // The producer conversion loses its last use once its store is elided, so
  // the fused body does not clone it.
  bool skip_producer_conversion;
  // Producer conversion operand in the fused body, resolved at the store.
  loom_value_id_t source;
} loom_kernel_fusion_conversion_fold_t;

static bool loom_kernel_fusion_conversion_isa(const loom_op_t* op) {
  return loom_scalar_bitcast_isa(op) || loom_scalar_fptrunc_isa(op) ||
         loom_scalar_extf_isa(op) || loom_scalar_trunci_isa(op) ||
         loom_scalar_extsi_isa(op) || loom_scalar_extui_isa(op) ||
         loom_vector_bitcast_isa(op) || loom_vector_fptrunc_isa(op) ||
         loom_vector_extf_isa(op) || loom_vector_trunci_isa(op) ||
         loom_vector_extsi_isa(op) || loom_vector_extui_isa(op);
}

// Returns the operand that |consumer| recovers by exactly inverting
// |producer|, or LOOM_VALUE_ID_INVALID when the pair must be retained.
// Scalar pairs follow the scalar canonicalizer's rule; vector pairs mirror it
// lane for lane, with the same requirement that only an exact widening lets a
// narrowing recover its operand.
static loom_value_id_t loom_kernel_fusion_inverse_source(
    const loom_op_t* consumer, const loom_op_t* producer,
    const loom_module_t* module) {
  const bool vector = loom_vector_bitcast_isa(consumer) ||
                      loom_vector_fptrunc_isa(consumer) ||
                      loom_vector_trunci_isa(consumer);
  if (!vector) {
    return loom_scalar_conversion_inverse_source(consumer, producer, module);
  }
  const loom_value_id_t input = loom_op_const_operands(consumer)[0];
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_const_results(consumer)[0]);
  if (loom_vector_bitcast_isa(consumer) &&
      loom_type_equal(loom_module_value_type(module, input), result_type)) {
    return input;
  }
  if (producer == NULL) {
    return LOOM_VALUE_ID_INVALID;
  }
  const bool inverse =
      (loom_vector_bitcast_isa(consumer) &&
       loom_vector_bitcast_isa(producer)) ||
      (loom_vector_fptrunc_isa(consumer) && loom_vector_extf_isa(producer) &&
       !producer->instance_flags) ||
      (loom_vector_trunci_isa(consumer) &&
       (loom_vector_extsi_isa(producer) || loom_vector_extui_isa(producer)));
  if (!inverse) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_value_id_t source = loom_op_const_operands(producer)[0];
  return loom_type_equal(loom_module_value_type(module, source), result_type)
             ? source
             : LOOM_VALUE_ID_INVALID;
}

// Returns the memory access at |ordinal|, counted exactly as the forwarding
// walk counts it, or NULL when the body has fewer accesses.
static const loom_op_t* loom_kernel_fusion_access_by_ordinal(
    const loom_op_t* kernel, uint16_t ordinal) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(kernel));
  uint16_t memory_ordinal = 0;
  loom_op_t* op = NULL;
  loom_block_for_each_op(entry, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_kernel_return_isa(op)) {
      continue;
    }
    bool store = false, vector = false, masked = false;
    loom_value_id_t access_value = LOOM_VALUE_ID_INVALID;
    if (!loom_kernel_fusion_access(op, &store, &vector, &masked,
                                   &access_value)) {
      continue;
    }
    if (memory_ordinal == ordinal) {
      return op;
    }
    ++memory_ordinal;
  }
  return NULL;
}

// True when |value| has exactly one use and |user| is that use.
static bool loom_kernel_fusion_single_use(const loom_module_t* module,
                                          loom_value_id_t value,
                                          const loom_op_t* user) {
  const loom_value_t* definition = loom_module_value(module, value);
  if (definition == NULL || definition->use_count != 1) {
    return false;
  }
  return loom_use_user_op(loom_value_uses(definition)[0]) == user;
}

// Returns the conversion in |consumer| that exactly inverts |producer| and
// consumes |load_result|, or NULL when the pair must be retained.
// Returns the exact widening that |narrowing| undoes, or NULL when the
// narrowing may lose information: it carries subnormal flags, its operand is
// not defined by a flag-free conversion, or the pair is not an exact inverse.
static const loom_op_t* loom_kernel_fusion_undone_widening(
    const loom_op_t* narrowing, const loom_module_t* module) {
  if (narrowing->instance_flags != 0) {
    return NULL;
  }
  const loom_value_t* wide_value =
      loom_module_value(module, loom_op_const_operands(narrowing)[0]);
  const loom_op_t* wide =
      wide_value != NULL && !loom_value_is_block_arg(wide_value)
          ? loom_value_def_op(wide_value)
          : NULL;
  if (wide == NULL || iree_any_bit_set(wide->flags, LOOM_OP_FLAG_DEAD) ||
      wide->instance_flags != 0 || !loom_kernel_fusion_conversion_isa(wide)) {
    return NULL;
  }
  return loom_kernel_fusion_inverse_source(narrowing, wide, module) !=
                 LOOM_VALUE_ID_INVALID
             ? wide
             : NULL;
}

// Returns the source value that |consumer|'s conversion recovers from the
// stored value. |producer| converts right before the store. With |wide|, the
// stored narrowing exactly undid that widening, so the consumer's same
// widening recovers the widening's result; without it, the consumer must
// invert |producer| itself.
static loom_value_id_t loom_kernel_fusion_recovered_value(
    const loom_op_t* consumer, const loom_op_t* producer, const loom_op_t* wide,
    const loom_module_t* module) {
  if (wide == NULL) {
    return loom_kernel_fusion_inverse_source(consumer, producer, module);
  }
  if (consumer->kind != wide->kind || consumer->instance_flags != 0) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_value_id_t wide_result = loom_op_const_results(wide)[0];
  return loom_type_equal(
             loom_module_value_type(module, loom_op_const_results(consumer)[0]),
             loom_module_value_type(module, wide_result))
             ? wide_result
             : LOOM_VALUE_ID_INVALID;
}

// Returns the conversion in |consumer| that recovers the stored value of
// |fold| from |load_result|, or NULL when the pair must be retained.
static const loom_op_t* loom_kernel_fusion_inverse_consumer(
    const loom_module_t* module, const loom_op_t* consumer,
    loom_value_id_t load_result,
    const loom_kernel_fusion_conversion_fold_t* fold) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(consumer));
  loom_op_t* op = NULL;
  loom_block_for_each_op(entry, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
        loom_kernel_return_isa(op) ||
        !loom_kernel_fusion_conversion_isa(op) ||
        loom_op_const_operands(op)[0] != load_result) {
      continue;
    }
    if (loom_kernel_fusion_recovered_value(op, fold->producer_conversion,
                                           fold->wide_conversion, module) !=
        LOOM_VALUE_ID_INVALID) {
      return op;
    }
  }
  return NULL;
}

// Decides for every binding whether its stored value crosses the boundary
// through an exactly inverted conversion pair.
static void loom_kernel_fusion_plan_conversion_folds(
    const loom_module_t* module, const loom_op_t* producer,
    const loom_op_t* consumer, const loom_kernel_forward_binding_t* bindings,
    uint16_t binding_count, bool elide_stores,
    loom_kernel_fusion_conversion_fold_t* folds) {
  memset(folds, 0, binding_count * sizeof(*folds));
  for (uint16_t b = 0; b < binding_count; ++b) {
    folds[b].consumer_load_result = LOOM_VALUE_ID_INVALID;
    folds[b].source = LOOM_VALUE_ID_INVALID;
    const loom_op_t* store = loom_kernel_fusion_access_by_ordinal(
        producer, bindings[b].producer_ordinal);
    const loom_op_t* load = loom_kernel_fusion_access_by_ordinal(
        consumer, bindings[b].consumer_ordinal);
    if (store == NULL || load == NULL) {
      continue;
    }
    bool is_store = false, vector = false, masked = false;
    loom_value_id_t stored = LOOM_VALUE_ID_INVALID;
    loom_value_id_t loaded = LOOM_VALUE_ID_INVALID;
    loom_kernel_fusion_access(store, &is_store, &vector, &masked, &stored);
    if (!is_store) {
      continue;
    }
    loom_kernel_fusion_access(load, &is_store, &vector, &masked, &loaded);
    if (is_store) {
      continue;
    }
    const loom_value_t* definition = loom_module_value(module, stored);
    const loom_op_t* conversion =
        definition != NULL && !loom_value_is_block_arg(definition)
            ? loom_value_def_op(definition)
            : NULL;
    if (conversion == NULL ||
        iree_any_bit_set(conversion->flags, LOOM_OP_FLAG_DEAD) ||
        !loom_kernel_fusion_conversion_isa(conversion)) {
      continue;
    }
    folds[b].producer_conversion = conversion;
    folds[b].wide_conversion =
        loom_kernel_fusion_undone_widening(conversion, module);
    const loom_op_t* inverse = loom_kernel_fusion_inverse_consumer(
        module, consumer, loaded, &folds[b]);
    if (inverse == NULL) {
      folds[b].producer_conversion = NULL;
      folds[b].wide_conversion = NULL;
      continue;
    }
    folds[b].consumer_load_result = loaded;
    // Dropping the producer conversion needs its store gone and nothing
    // else using either the converted value or the loaded one.
    folds[b].skip_producer_conversion =
        elide_stores &&
        loom_kernel_fusion_single_use(module, stored, store) &&
        loom_kernel_fusion_single_use(module, loaded, inverse);
  }
}

// Cross-body reuse of pure ops in a fused kernel. While the first body is
// cloned, every op the cleanup CSE pass would reuse whose operands all map
// to tracked values is remembered under a key over its kind, attributes,
// result types and operands as the fused body holds them. Tracked values
// are the results of remembered ops and the values the consumer receives in
// place of its own load. While the second body is cloned, an op with the
// same key reuses the earlier clone's results instead of recomputing them,
// so a decode chain rooted at a shared load is computed once. Duplicates
// inside one body are left alone, and an op reading a block argument is
// never keyed, so views of one buffer stay distinct.
//
// Both bodies and the fused kernel share one module, as the remap requires,
// so attributes and result types compare as authored. An attribute or type
// that embeds an SSA id matches only the same id, which in one module is the
// same value.
#define LOOM_KERNEL_FUSION_REUSE_CAPACITY 128
// Entries stop one slot below the capacity so probing always meets an empty
// slot; what no longer fits is simply not reused.
#define LOOM_KERNEL_FUSION_REUSE_LIMIT (LOOM_KERNEL_FUSION_REUSE_CAPACITY - 1)

typedef struct loom_kernel_fusion_reuse_t {
  // Source ops by slot; an empty slot holds NULL. The slot is the key hash
  // modulo the capacity with linear probing.
  const loom_op_t* sources[LOOM_KERNEL_FUSION_REUSE_CAPACITY];
  // Their clones in the fused body.
  const loom_op_t* clones[LOOM_KERNEL_FUSION_REUSE_CAPACITY];
  // Tracked result values by the same probing scheme; INVALID when empty.
  loom_value_id_t tracked[LOOM_KERNEL_FUSION_REUSE_CAPACITY];
  uint32_t source_count;
  uint32_t tracked_count;
  // Fused operand ids of the op being keyed or matched.
  loom_value_id_t operands[64];
} loom_kernel_fusion_reuse_t;

static uint64_t loom_kernel_fusion_reuse_mix(uint64_t seed, uint64_t value) {
  return (seed ^ value) * UINT64_C(1099511628211);
}

static bool loom_kernel_fusion_reuse_tracked(
    const loom_kernel_fusion_reuse_t* reuse, loom_value_id_t value) {
  for (uint32_t slot = value % LOOM_KERNEL_FUSION_REUSE_CAPACITY;;
       slot = (slot + 1) % LOOM_KERNEL_FUSION_REUSE_CAPACITY) {
    if (reuse->tracked[slot] == LOOM_VALUE_ID_INVALID) {
      return false;
    }
    if (reuse->tracked[slot] == value) {
      return true;
    }
  }
}

static void loom_kernel_fusion_reuse_track(
    loom_kernel_fusion_reuse_t* reuse, loom_value_id_t value) {
  if (reuse->tracked_count >= LOOM_KERNEL_FUSION_REUSE_LIMIT) {
    return;
  }
  for (uint32_t slot = value % LOOM_KERNEL_FUSION_REUSE_CAPACITY;;
       slot = (slot + 1) % LOOM_KERNEL_FUSION_REUSE_CAPACITY) {
    if (reuse->tracked[slot] == value) {
      return;
    }
    if (reuse->tracked[slot] == LOOM_VALUE_ID_INVALID) {
      reuse->tracked[slot] = value;
      ++reuse->tracked_count;
      return;
    }
  }
}

// True when recomputing |op| could be observed to differ from reusing an
// earlier result. This is the cleanup CSE pass's eligibility, so the two
// agree on what may be shared: collectives converge, loads read memory and
// contextual ops depend on their position, and none of them qualify.
static bool loom_kernel_fusion_reuse_op_is_eligible(const loom_module_t* module,
                                                    const loom_op_t* op) {
  return loom_expression_op_is_reusable(
             module, op, loom_op_effective_traits(module, op)) &&
         !loom_op_requires_source_context(module, op);
}

// Keys |op| through |remap|: every operand must map explicitly to a tracked
// value, or be absent as in a constant-like op. Returns false when an
// operand is untracked, in which case the op is cloned rather than reused.
static bool loom_kernel_fusion_reuse_key(
    loom_kernel_fusion_reuse_t* reuse, const loom_op_t* op,
    const loom_ir_remap_t* remap, uint64_t* out_hash) {
  if (op->operand_count > IREE_ARRAYSIZE(reuse->operands)) {
    return false;
  }
  uint64_t hash = loom_kernel_fusion_reuse_mix(UINT64_C(1469598103934665603),
                                               (uint64_t)op->kind);
  hash = loom_kernel_fusion_reuse_mix(hash, op->attribute_count);
  for (uint16_t i = 0; i < op->attribute_count; ++i) {
    hash = loom_kernel_fusion_reuse_mix(
        hash, loom_attribute_hash(&loom_op_const_attrs(op)[i]));
  }
  for (uint16_t i = 0; i < op->result_count; ++i) {
    hash = loom_kernel_fusion_reuse_mix(
        hash, loom_type_hash(loom_module_value_type(
                  remap->source_module, loom_op_const_results(op)[i])));
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    loom_value_id_t mapped = LOOM_VALUE_ID_INVALID;
    if (operands[i] != LOOM_VALUE_ID_INVALID &&
        !loom_ir_remap_try_lookup_value(remap, operands[i], &mapped)) {
      return false;
    }
    if (mapped != LOOM_VALUE_ID_INVALID &&
        !loom_kernel_fusion_reuse_tracked(reuse, mapped)) {
      return false;
    }
    reuse->operands[i] = mapped;
    hash = loom_kernel_fusion_reuse_mix(hash, mapped);
  }
  *out_hash = hash;
  return true;
}

// On a match, sets |*out_clone| to the earlier clone whose results stand in
// for |op|'s and returns true.
static bool loom_kernel_fusion_reuse_match(
    loom_kernel_fusion_reuse_t* reuse, const loom_op_t* op,
    const loom_ir_remap_t* remap, const loom_op_t** out_clone) {
  *out_clone = NULL;
  uint64_t hash = 0;
  if (!loom_kernel_fusion_reuse_op_is_eligible(remap->source_module, op) ||
      !loom_kernel_fusion_reuse_key(reuse, op, remap, &hash)) {
    return false;
  }
  for (uint32_t slot = hash % LOOM_KERNEL_FUSION_REUSE_CAPACITY;;
       slot = (slot + 1) % LOOM_KERNEL_FUSION_REUSE_CAPACITY) {
    const loom_op_t* source = reuse->sources[slot];
    if (source == NULL) {
      return false;
    }
    if (source->kind != op->kind ||
        source->attribute_count != op->attribute_count ||
        source->operand_count != op->operand_count ||
        source->result_count != op->result_count) {
      continue;
    }
    bool equal = true;
    for (uint16_t i = 0; equal && i < op->attribute_count; ++i) {
      equal = loom_attribute_equal(&loom_op_const_attrs(source)[i],
                                   &loom_op_const_attrs(op)[i]);
    }
    // Operands compare in the fused body, where both remaps have spoken.
    const loom_op_t* clone = reuse->clones[slot];
    const loom_value_id_t* operands = loom_op_const_operands(clone);
    for (uint16_t i = 0; equal && i < op->operand_count; ++i) {
      equal = operands[i] == reuse->operands[i];
    }
    for (uint16_t i = 0; equal && i < op->result_count; ++i) {
      equal = loom_type_equal(
          loom_module_value_type(remap->source_module,
                                 loom_op_const_results(source)[i]),
          loom_module_value_type(remap->source_module,
                                 loom_op_const_results(op)[i]));
    }
    if (equal) {
      *out_clone = clone;
      return true;
    }
  }
}

// Remembers |clone| of a first-body op whose operands all map to tracked
// values, so that the second body can reuse its results.
static void loom_kernel_fusion_reuse_record(
    loom_kernel_fusion_reuse_t* reuse, const loom_op_t* source,
    const loom_op_t* clone, const loom_ir_remap_t* remap) {
  uint64_t hash = 0;
  if (reuse->source_count >= LOOM_KERNEL_FUSION_REUSE_LIMIT ||
      !loom_kernel_fusion_reuse_op_is_eligible(remap->source_module, source) ||
      !loom_kernel_fusion_reuse_key(reuse, source, remap, &hash)) {
    return;
  }
  for (uint32_t slot = hash % LOOM_KERNEL_FUSION_REUSE_CAPACITY;;
       slot = (slot + 1) % LOOM_KERNEL_FUSION_REUSE_CAPACITY) {
    if (reuse->sources[slot] == NULL) {
      reuse->sources[slot] = source;
      reuse->clones[slot] = clone;
      ++reuse->source_count;
      break;
    }
  }
  for (uint16_t i = 0; i < clone->result_count; ++i) {
    loom_kernel_fusion_reuse_track(reuse, loom_op_const_results(clone)[i]);
  }
}

// Clone in program order. Keep the observable store but bind the consumer
// load result to the stored SSA value. Proofs apply to this exact class pair.
static iree_status_t loom_kernel_fusion_forward(
    loom_module_t* module, loom_builder_t* builder, const loom_op_t* producer,
    const loom_op_t* consumer, const loom_value_id_t* arguments,
    loom_kernel_exchange_t exchange, uint32_t width,
    const loom_kernel_forward_binding_t* bindings, uint16_t binding_count,
    const loom_kernel_forward_binding_t* shared_loads,
    uint16_t shared_load_count, bool elide_stores,
    bool separate_workgroup_storage, uint16_t skip_leading_consumer,
    const loom_kernel_body_summary_t* bodies, iree_arena_allocator_t* arena) {
  loom_kernel_fusion_leading_skip_t leading_skip = {
      .remaining = skip_leading_consumer, .in_run = skip_leading_consumer != 0};
  loom_kernel_fusion_reuse_t reuse = {0};
  for (uint32_t slot = 0; slot < LOOM_KERNEL_FUSION_REUSE_CAPACITY; ++slot) {
    reuse.tracked[slot] = LOOM_VALUE_ID_INVALID;
  }
  const loom_op_t* kernels[] = {producer, consumer};
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  // Source result of the load the simple forward replaced, for conversion
  // folding in the consumer body.
  loom_value_id_t simple_load_result = LOOM_VALUE_ID_INVALID;
  loom_value_id_t forwarded_values[LOOM_KERNEL_FUSION_MAX_FORWARDS] = {0};
  bool forwarded_valid[LOOM_KERNEL_FUSION_MAX_FORWARDS] = {false};
  bool forwarded = false;
  const bool general = bindings != NULL && binding_count != 0;
  loom_kernel_fusion_conversion_fold_t
      folds[LOOM_KERNEL_FUSION_MAX_FORWARDS] = {{0}};
  if (general) {
    loom_kernel_fusion_plan_conversion_folds(module, producer, consumer,
                                             bindings, binding_count,
                                             elide_stores, folds);
  }
  for (unsigned i = 0; i < 2; ++i) {
    if (i == 1 && separate_workgroup_storage) {
      // The producer's workgroup storage retires here and the consumer's
      // begins. A workgroup acquire-release barrier separates the two
      // lifetimes, so lowering can pack both bodies' ranges into one.
      loom_op_t* barrier = NULL;
      IREE_RETURN_IF_ERROR(loom_kernel_barrier_build(
          builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
          LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL,
          consumer->location, &barrier));
    }
    const loom_block_t* entry =
        loom_region_const_entry_block(loom_kernel_def_body(kernels[i]));
    loom_ir_remap_t remap = {0};
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_initialize(module, module, arena, NULL, &remap));
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(&remap, entry->arg_ids,
                                                  arguments, entry->arg_count));
    arguments += entry->arg_count;
    uint16_t memory_ordinal = 0;
    loom_op_t* op = NULL;
    loom_block_for_each_op(entry, op) {
      if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD) ||
          loom_kernel_return_isa(op)) {
        continue;
      }
      if (i == 1 && loom_kernel_fusion_skip_leading_barrier(
                       &leading_skip, module, op)) {
        // A leading barrier the seam already provides.
        continue;
      }
      bool store = false, vector = false, masked = false;
      loom_value_id_t access_value = LOOM_VALUE_ID_INVALID;
      const bool access = loom_kernel_fusion_access(op, &store, &vector,
                                                    &masked, &access_value);
      const uint16_t ordinal = access ? memory_ordinal++ : UINT16_MAX;
      if (general) {
        if (i == 0 && access && store) {
          bool bound = false;
          for (uint16_t b = 0; b < binding_count; ++b) {
            if (bindings[b].producer_ordinal == ordinal) {
              bound = true;
              break;
            }
          }
          if (bound) {
            if (elide_stores) {
              for (uint16_t b = 0; b < binding_count; ++b) {
                if (bindings[b].producer_ordinal != ordinal) {
                  continue;
                }
                if (folds[b].producer_conversion != NULL) {
                  IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
                      &remap,
                      loom_op_const_operands(folds[b].producer_conversion)[0],
                      &folds[b].source));
                }
                // A folded pair with no other use never materializes the
                // stored value in the fused body.
                if (!folds[b].skip_producer_conversion) {
                  IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
                      &remap, access_value, &forwarded_values[b]));
                  loom_kernel_fusion_reuse_track(&reuse, forwarded_values[b]);
                }
                forwarded_valid[b] = true;
              }
              continue;
            }
            loom_op_t* clone = NULL;
            IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, &remap, &clone));
            bool clone_store = false, clone_vector = false,
                 clone_masked = false;
            loom_value_id_t clone_value = LOOM_VALUE_ID_INVALID;
            loom_kernel_fusion_access(clone, &clone_store, &clone_vector,
                                      &clone_masked, &clone_value);
            for (uint16_t b = 0; b < binding_count; ++b) {
              if (bindings[b].producer_ordinal != ordinal) {
                continue;
              }
              forwarded_values[b] = clone_value;
              loom_kernel_fusion_reuse_track(&reuse, clone_value);
              forwarded_valid[b] = true;
              if (folds[b].producer_conversion != NULL) {
                // The observable store keeps the converted value; the
                // consumer's inverse conversion still recovers this operand.
                IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
                    &remap,
                    loom_op_const_operands(folds[b].producer_conversion)[0],
                    &folds[b].source));
              }
            }
            continue;
          }
        }
        if (i == 1 && access && !store) {
          bool bound = false;
          for (uint16_t b = 0; b < binding_count; ++b) {
            if (bindings[b].consumer_ordinal == ordinal) {
              if (!forwarded_valid[b]) {
                return iree_make_status(IREE_STATUS_INTERNAL,
                                        "invalid forwarding endpoint");
              }
              if (forwarded_values[b] != LOOM_VALUE_ID_INVALID) {
                IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
                    &remap, access_value, forwarded_values[b]));
              }
              forwarded = true;
              bound = true;
              break;
            }
          }
          if (bound) {
            continue;
          }
        }
      } else if (i == 1 &&
                 exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD && access &&
                 !store) {
        // The producer already performed this load from the same footprint;
        // its result stands in for the consumer's.
        uint16_t binding = shared_load_count;
        for (uint16_t b = 0; b < shared_load_count; ++b) {
          if (shared_loads[b].consumer_ordinal == ordinal) {
            binding = b;
            break;
          }
        }
        if (binding == shared_load_count || !forwarded_valid[binding]) {
          return iree_make_status(IREE_STATUS_INTERNAL,
                                  "shared load without its producer load");
        }
        const loom_value_id_t load_result =
            loom_vector_load_isa(op) ? loom_vector_load_result(op)
                                     : loom_view_load_result(op);
        IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
            &remap, load_result, forwarded_values[binding]));
        forwarded = true;
        continue;
      } else if (i == 1 &&
                 (loom_view_load_isa(op) || loom_vector_load_isa(op)) &&
                 loom_kernel_fusion_endpoint_is_parameter(&bodies[1],
                                                         ordinal)) {
        // The simple forward binds the one load that reaches a kernel
        // parameter. A load from kernel-private staging is cloned as is.
        if (forwarded || value == LOOM_VALUE_ID_INVALID) {
          return iree_make_status(IREE_STATUS_INTERNAL,
                                  "invalid forwarding endpoints");
        }
        if (exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_SHUFFLE) {
          // The consumer's index was computed before its load, so the fused
          // body already holds it.
          loom_value_id_t source_index = LOOM_VALUE_ID_INVALID;
          if (bodies[1].input.permute == LOOM_KERNEL_LANE_PERMUTE_INDEX) {
            const loom_value_slice_t indices =
                loom_vector_load_isa(op) ? loom_vector_load_indices(op)
                                         : loom_view_load_indices(op);
            IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
                &remap, indices.values[0], &source_index));
          }
          IREE_RETURN_IF_ERROR(loom_kernel_fusion_shuffle(
              module, builder, &bodies[1].input, width, op->location, value,
              source_index, &value));
        } else if (exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST ||
                   exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST) {
          IREE_RETURN_IF_ERROR(loom_kernel_fusion_broadcast(
              module, builder, exchange, width, op->location, value,
              LOOM_VALUE_ID_INVALID, &value));
        } else if (exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_PERMUTE) {
          const loom_value_slice_t indices = loom_vector_load_isa(op)
                                                 ? loom_vector_load_indices(op)
                                                 : loom_view_load_indices(op);
          loom_value_id_t source_index = LOOM_VALUE_ID_INVALID;
          IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
              &remap, indices.values[0], &source_index));
          IREE_RETURN_IF_ERROR(loom_kernel_fusion_broadcast(
              module, builder, exchange, width, op->location, value,
              source_index, &value));
        }
        const loom_value_id_t load_result =
            loom_vector_load_isa(op) ? loom_vector_load_result(op)
                                     : loom_view_load_result(op);
        IREE_RETURN_IF_ERROR(
            loom_ir_remap_map_value(&remap, load_result, value));
        simple_load_result = load_result;
        forwarded = true;
        continue;
      }
      if (general) {
        // A folded pair crosses the boundary as the producer's original
        // operand: the producer conversion is never cloned when nothing else
        // uses it, and the consumer's inverse conversion is not cloned.
        bool folded = false;
        if (i == 0) {
          for (uint16_t b = 0; b < binding_count; ++b) {
            if (folds[b].skip_producer_conversion &&
                folds[b].producer_conversion == op) {
              folded = true;
              break;
            }
          }
        } else if (loom_kernel_fusion_conversion_isa(op)) {
          for (uint16_t b = 0; b < binding_count; ++b) {
            if (folds[b].producer_conversion == NULL ||
                folds[b].source == LOOM_VALUE_ID_INVALID ||
                loom_op_const_operands(op)[0] !=
                    folds[b].consumer_load_result ||
                loom_kernel_fusion_recovered_value(
                    op, folds[b].producer_conversion,
                    folds[b].wide_conversion, module) ==
                    LOOM_VALUE_ID_INVALID) {
              continue;
            }
            IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
                &remap, loom_op_const_results(op)[0], folds[b].source));
            folded = true;
            break;
          }
        }
        if (folded) {
          continue;
        }
      } else if (i == 1 && simple_load_result != LOOM_VALUE_ID_INVALID &&
                 loom_kernel_fusion_conversion_isa(op) &&
                 loom_op_const_operands(op)[0] == simple_load_result) {
        // The simple forward binds the stored value directly, so the
        // producer conversion is already cloned: its operand is the value
        // the consumer's inverse conversion recovers.
        const loom_value_t* definition = loom_module_value(module, value);
        const loom_op_t* producer_conversion =
            definition != NULL && !loom_value_is_block_arg(definition)
                ? loom_value_def_op(definition)
                : NULL;
        if (producer_conversion != NULL &&
            !iree_any_bit_set(producer_conversion->flags, LOOM_OP_FLAG_DEAD) &&
            loom_kernel_fusion_conversion_isa(producer_conversion)) {
          const loom_value_id_t source = loom_kernel_fusion_recovered_value(
              op, producer_conversion,
              loom_kernel_fusion_undone_widening(producer_conversion, module),
              module);
          if (source != LOOM_VALUE_ID_INVALID) {
            IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
                &remap, loom_op_const_results(op)[0], source));
            continue;
          }
        }
      }
      const loom_op_t* earlier = NULL;
      if (i == 1 &&
          loom_kernel_fusion_reuse_match(&reuse, op, &remap, &earlier)) {
        // Computed already by the producer's body from the same inputs.
        for (uint16_t r = 0; r < op->result_count; ++r) {
          IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
              &remap, loom_op_const_results(op)[r],
              loom_op_const_results(earlier)[r]));
        }
        continue;
      }
      loom_op_t* clone = NULL;
      IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, &remap, &clone));
      if (i == 0) {
        loom_kernel_fusion_reuse_record(&reuse, op, clone, &remap);
      }
      if (!general && i == 0 &&
          exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD) {
        // Each bound load supplies the consumer's load of the same footprint,
        // so pure ops the producer computes from it are reused there.
        for (uint16_t b = 0; b < shared_load_count; ++b) {
          if (shared_loads[b].producer_ordinal != ordinal) {
            continue;
          }
          if (!access || store) {
            return iree_make_status(IREE_STATUS_INTERNAL,
                                    "shared load bound to a producer store");
          }
          forwarded_values[b] = loom_vector_load_isa(clone)
                                    ? loom_vector_load_result(clone)
                                    : loom_view_load_result(clone);
          forwarded_valid[b] = true;
          loom_kernel_fusion_reuse_track(&reuse, forwarded_values[b]);
          forwarded = true;
        }
      } else if (!general && i == 0 &&
                 loom_kernel_fusion_endpoint_is_parameter(&bodies[0],
                                                         ordinal)) {
        // The stored value comes from the one store that reaches a kernel
        // parameter; a store into kernel-private staging is not it.
        if (loom_view_store_isa(op)) {
          value = loom_view_store_value(clone);
        } else if (loom_vector_store_isa(op)) {
          value = loom_vector_store_value(clone);
        }
        if (value != LOOM_VALUE_ID_INVALID) {
          // The consumer receives this value in place of its own load, so
          // pure ops the producer computes from it can be reused there.
          loom_kernel_fusion_reuse_track(&reuse, value);
        }
      }
    }
  }
  if (!forwarded) {
    return iree_make_status(IREE_STATUS_INTERNAL, "missing forwarded load");
  }
  return iree_ok_status();
}

// Clones |op| through |remap|. With |reuse|, an op that an earlier body
// already computed from the same tracked values takes the earlier results
// instead, and each clone is remembered for the bodies that follow.
static iree_status_t loom_kernel_fusion_clone_or_reuse(
    loom_module_t* module, loom_builder_t* builder, const loom_op_t* op,
    loom_ir_remap_t* remap, loom_kernel_fusion_reuse_t* reuse) {
  const loom_op_t* earlier = NULL;
  if (reuse != NULL &&
      loom_kernel_fusion_reuse_match(reuse, op, remap, &earlier)) {
    for (uint16_t r = 0; r < op->result_count; ++r) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
          remap, loom_op_const_results(op)[r],
          loom_op_const_results(earlier)[r]));
    }
    return iree_ok_status();
  }
  loom_op_t* clone = NULL;
  IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, remap, &clone));
  if (reuse != NULL) {
    loom_kernel_fusion_reuse_record(reuse, op, clone, remap);
  }
  return iree_ok_status();
}

// Locates each body's contraction loop and its block, checking that it still
// has the shape the summary recorded.
static iree_status_t loom_kernel_fusion_find_contraction_loops(
    const loom_op_t* const* kernels, const loom_kernel_body_summary_t* bodies,
    const loom_block_t** entries, const loom_op_t** loops) {
  for (int i = 0; i < 2; ++i) {
    entries[i] = NULL;
    loops[i] = NULL;
  }
  for (int i = 0; i < 2; ++i) {
    entries[i] =
        loom_region_const_entry_block(loom_kernel_def_body(kernels[i]));
    if (entries[i] == NULL) {
      break;
    }
    uint32_t ordinal = 0;
    loom_op_t* op = NULL;
    loom_block_for_each_op((loom_block_t*)entries[i], op) {
      if (ordinal == bodies[i].contraction_loop_ordinal) {
        loops[i] = op;
        break;
      }
      ++ordinal;
    }
  }
  for (int i = 0; i < 2; ++i) {
    if (loops[i] == NULL || !loom_scf_for_isa(loops[i])) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "contraction loop not found in body %d", i);
    }
  }
  return iree_ok_status();
}

// Emits the two contractions as one loop at the builder's insertion point,
// through remaps that already map each body's arguments. The loop takes the
// first body's bounds and both bodies' carried values; its block holds the
// first body's loop body, then the second's with the activation load
// replaced by the first body's, and it yields both accumulators. Each
// accumulator sees its operations in their original order, so the results
// are those of the separate loops.
static iree_status_t loom_kernel_fusion_emit_fused_loops(
    loom_module_t* module, loom_builder_t* builder,
    const loom_block_t* const* entries, const loom_op_t* const* loops,
    const loom_kernel_body_summary_t* bodies, loom_ir_remap_t* remap,
    iree_arena_allocator_t* arena) {
  const loom_block_t* loop_entries[2];
  loom_value_slice_t iter[2], yields[2];
  uint16_t carries[2];
  for (int i = 0; i < 2; ++i) {
    loop_entries[i] =
        loom_region_const_entry_block(loom_scf_for_body(loops[i]));
    iter[i] = loom_scf_for_iter_args(loops[i]);
    yields[i] = loom_scf_yield_values(
        loom_block_const_last_op(loop_entries[i]));
    carries[i] = (uint16_t)iter[i].count;
    if (loop_entries[i] == NULL ||
        loom_scf_for_body(loops[i])->block_count != 1 ||
        carries[i] != bodies[i].contraction_carries ||
        yields[i].count != carries[i]) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "contraction loop changed shape in body %d", i);
    }
  }
  loom_kernel_fusion_reuse_t outer = {0}, inner = {0};
  for (uint32_t slot = 0; slot < LOOM_KERNEL_FUSION_REUSE_CAPACITY; ++slot) {
    outer.tracked[slot] = LOOM_VALUE_ID_INVALID;
    inner.tracked[slot] = LOOM_VALUE_ID_INVALID;
  }
  // Before the loop: both bodies' preparations. A pure op the first body
  // already computed, such as the lane's row offset, is reused.
  for (int i = 0; i < 2; ++i) {
    loom_op_t* op = NULL;
    loom_block_for_each_op((loom_block_t*)entries[i], op) {
      if (op == (loom_op_t*)loops[i] || loom_kernel_return_isa(op)) {
        break;
      }
      IREE_RETURN_IF_ERROR(
          loom_kernel_fusion_clone_or_reuse(module, builder, op, &remap[i],
                                             &outer));
    }
  }
  // The loop takes the first body's bounds and every carried value's
  // initial operand from its own body.
  loom_value_id_t bounds[3] = {LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
                               LOOM_VALUE_ID_INVALID};
  const loom_value_id_t source_bounds[3] = {
      loom_scf_for_lower_bound(loops[0]), loom_scf_for_upper_bound(loops[0]),
      loom_scf_for_step(loops[0])};
  for (int b = 0; b < 3; ++b) {
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_resolve_value(&remap[0], source_bounds[b], &bounds[b]));
  }
  loom_value_id_t inits[2 * LOOM_KERNEL_FUSION_MAX_FORWARDS];
  if ((uint32_t)carries[0] + carries[1] > IREE_ARRAYSIZE(inits)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many carried values to fuse");
  }
  for (int i = 0; i < 2; ++i) {
    for (uint16_t j = 0; j < carries[i]; ++j) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
          &remap[i], iter[i].values[j],
          &inits[i == 0 ? j : (uint16_t)(carries[0] + j)]));
    }
  }
  loom_op_t* fused_loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      builder, /*build_flags=*/0, bounds[0], bounds[1], bounds[2], inits,
      (iree_host_size_t)carries[0] + carries[1], /*result_types=*/NULL, NULL,
      0, /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, loops[0]->location,
      &fused_loop));
  loom_region_t* fused_region = loom_op_regions(fused_loop)[0];
  loom_builder_ip_t saved =
      loom_builder_enter_region(builder, fused_loop, fused_region);
  // Each body's induction variable and carried values are the fused loop's.
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
      &remap[0], loop_entries[0]->arg_ids[0],
      loom_region_entry_arg_id(fused_region, 0)));
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
      &remap[1], loop_entries[1]->arg_ids[0],
      loom_region_entry_arg_id(fused_region, 0)));
  for (uint16_t j = 0; j < carries[0]; ++j) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &remap[0], loop_entries[0]->arg_ids[1 + j],
        loom_region_entry_arg_id(fused_region, 1 + j)));
  }
  for (uint16_t j = 0; j < carries[1]; ++j) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &remap[1], loop_entries[1]->arg_ids[1 + j],
        loom_region_entry_arg_id(fused_region, 1 + carries[0] + j)));
  }
  // The loop's own arguments and every value computed before it are known
  // inside it too, so the second body's index arithmetic, which reads the
  // row offset computed before the loop, matches the first body's.
  for (uint16_t j = 0; j < 1 + carries[0] + carries[1]; ++j) {
    loom_kernel_fusion_reuse_track(&inner,
                                   loom_region_entry_arg_id(fused_region, j));
  }
  for (uint32_t slot = 0; slot < LOOM_KERNEL_FUSION_REUSE_CAPACITY; ++slot) {
    if (outer.tracked[slot] != LOOM_VALUE_ID_INVALID) {
      loom_kernel_fusion_reuse_track(&inner, outer.tracked[slot]);
    }
  }
  // The first body's loop body, computed as it was.
  loom_value_id_t activation = LOOM_VALUE_ID_INVALID;
  uint32_t ordinal = 0;
  loom_op_t* op = NULL;
  loom_block_for_each_op((loom_block_t*)loop_entries[0], op) {
    if (loom_scf_yield_isa(op)) {
      break;
    }
    loom_op_t* clone = NULL;
    IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, &remap[0], &clone));
    loom_kernel_fusion_reuse_record(&inner, op, clone, &remap[0]);
    if (ordinal == bodies[0].contraction_load_ordinal) {
      activation = loom_op_const_results(clone)[0];
    }
    ++ordinal;
  }
  if (activation == LOOM_VALUE_ID_INVALID) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "activation load not found in the first loop");
  }
  // Pure ops of the two bodies are reused inside the loop only, since a
  // value defined in the loop does not reach the code after it.
  loom_kernel_fusion_reuse_track(&inner, activation);
  ordinal = 0;
  loom_block_for_each_op((loom_block_t*)loop_entries[1], op) {
    if (loom_scf_yield_isa(op)) {
      break;
    }
    if (ordinal == bodies[1].contraction_load_ordinal) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
          &remap[1], loom_op_const_results(op)[0], activation));
    } else {
      IREE_RETURN_IF_ERROR(loom_kernel_fusion_clone_or_reuse(
          module, builder, op, &remap[1], &inner));
    }
    ++ordinal;
  }
  loom_value_id_t fused_yields[2 * LOOM_KERNEL_FUSION_MAX_FORWARDS];
  for (int i = 0; i < 2; ++i) {
    for (uint16_t j = 0; j < carries[i]; ++j) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
          &remap[i], yields[i].values[j],
          &fused_yields[i == 0 ? j : (uint16_t)(carries[0] + j)]));
    }
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_yield_build(
      builder, fused_yields, (iree_host_size_t)carries[0] + carries[1],
      loops[0]->location, &yield_op));
  loom_builder_restore(builder, saved);
  const loom_value_slice_t fused_results = loom_scf_for_results(fused_loop);
  for (int i = 0; i < 2; ++i) {
    const loom_value_slice_t results = loom_scf_for_results(loops[i]);
    for (uint16_t j = 0; j < carries[i]; ++j) {
      IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
          &remap[i], results.values[j],
          fused_results.values[i == 0 ? j : (uint16_t)(carries[0] + j)]));
    }
  }
  // After the loop: both bodies' stores and epilogues.
  for (int i = 0; i < 2; ++i) {
    bool after = false;
    loom_op_t* cursor = NULL;
    loom_block_for_each_op((loom_block_t*)entries[i], cursor) {
      if (!after) {
        after = cursor == (loom_op_t*)loops[i];
        continue;
      }
      if (loom_kernel_return_isa(cursor)) {
        break;
      }
      IREE_RETURN_IF_ERROR(loom_kernel_fusion_clone_or_reuse(
          module, builder, cursor, &remap[i], &outer));
    }
  }
  return iree_ok_status();
}

// Clones one body's preparation, its contraction loop as it was, and its
// stores and epilogue, through a remap that maps its arguments.
static iree_status_t loom_kernel_fusion_clone_whole_body(
    loom_module_t* module, loom_builder_t* builder, const loom_block_t* entry,
    const loom_op_t* loop, loom_ir_remap_t* remap) {
  loom_op_t* op = NULL;
  loom_block_for_each_op((loom_block_t*)entry, op) {
    if (loom_kernel_return_isa(op)) {
      break;
    }
    loom_op_t* clone = NULL;
    IREE_RETURN_IF_ERROR(loom_ir_clone_op(builder, op, remap, &clone));
    (void)loop;
  }
  return iree_ok_status();
}

// Runs the two contractions of a shared projection as one loop in every
// workgroup the two launches share. With one-dimensional grids of different
// sizes the first workgroups compute a row of both and run the fused loop,
// and the workgroups beyond the smaller grid compute the larger
// projection's rows alone, in a branch that runs its own loop as it was.
// The fused kernel's grid is the larger one.
static iree_status_t loom_kernel_fusion_fuse_loops(
    loom_module_t* module, loom_builder_t* builder, const loom_op_t* producer,
    const loom_op_t* consumer, const loom_value_id_t* arguments,
    const loom_kernel_body_summary_t* bodies, const uint32_t first_counts[3],
    const uint32_t second_counts[3], iree_arena_allocator_t* arena) {
  const loom_op_t* kernels[2] = {producer, consumer};
  const loom_block_t* entries[2];
  const loom_op_t* loops[2];
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_find_contraction_loops(
      kernels, bodies, entries, loops));
  const uint16_t offset_b = entries[0]->arg_count;
  loom_ir_remap_t remap[2];
  for (int i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_initialize(module, module, arena, NULL, &remap[i]));
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
        &remap[i], entries[i]->arg_ids, arguments + (i == 0 ? 0 : offset_b),
        entries[i]->arg_count));
  }
  const bool one_dimensional = first_counts[1] == 1 && first_counts[2] == 1 &&
                               second_counts[1] == 1 && second_counts[2] == 1;
  if (!one_dimensional || first_counts[0] == second_counts[0]) {
    return loom_kernel_fusion_emit_fused_loops(module, builder, entries,
                                               loops, bodies, remap, arena);
  }
  const int alone = first_counts[0] < second_counts[0] ? 1 : 0;
  const uint32_t overlap =
      first_counts[0] < second_counts[0] ? first_counts[0] : second_counts[0];
  const loom_location_id_t location = loops[0]->location;
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* group_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_workgroup_id_build(
      builder, LOOM_KERNEL_DIMENSION_X, index_type, location, &group_op));
  loom_value_id_t overlap_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_index_constant(
      builder, (int64_t)overlap, location, &overlap_value));
  loom_op_t* condition_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cmp_build(
      builder, LOOM_INDEX_CMP_PREDICATE_ULT,
      loom_kernel_workgroup_id_result(group_op), overlap_value, location,
      &condition_op));
  loom_op_t* branch_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(
      builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
      loom_index_cmp_result(condition_op), NULL, 0, NULL, 0, location,
      &branch_op));
  loom_builder_ip_t then_saved = loom_builder_enter_region(
      builder, branch_op, loom_scf_if_then_region(branch_op));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_emit_fused_loops(
      module, builder, entries, loops, bodies, remap, arena));
  loom_op_t* then_yield = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &then_yield));
  loom_builder_restore(builder, then_saved);
  loom_builder_ip_t else_saved = loom_builder_enter_region(
      builder, branch_op, loom_scf_if_else_region(branch_op));
  loom_ir_remap_t alone_remap;
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_initialize(module, module, arena, NULL, &alone_remap));
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
      &alone_remap, entries[alone]->arg_ids,
      arguments + (alone == 0 ? 0 : offset_b), entries[alone]->arg_count));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_clone_whole_body(
      module, builder, entries[alone], loops[alone], &alone_remap));
  loom_op_t* else_yield = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &else_yield));
  loom_builder_restore(builder, else_saved);
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_build_fused_kernel_body(
    loom_module_t* source_module_a, loom_op_t* kernel_op_a,
    loom_module_t* source_module_b, loom_op_t* kernel_op_b,
    loom_op_t* fused_kernel_op, const loom_block_t* fused_entry,
    const loom_kernel_fusion_options_t* options,
    bool share_workgroup_storage, const loom_kernel_body_summary_t* bodies,
    const uint32_t first_counts[3], const uint32_t second_counts[3],
    const loom_target_workgroup_size_t* first_size,
    const loom_target_workgroup_size_t* second_size,
    const loom_target_workgroup_size_t* host_size, loom_module_t* target_module,
    loom_builder_t* builder, iree_arena_allocator_t* arena) {
  const loom_kernel_launch_fusion_kind_t kind = options->kind;
  const loom_kernel_exchange_t exchange = options->exchange;
  const loom_kernel_forward_binding_t* bindings = options->bindings;
  const uint16_t binding_count = options->binding_count;
  const loom_kernel_fusion_local_intermediate_t* local_intermediate =
      options->local_intermediate;
  const loom_block_t* entry_a =
      loom_region_const_entry_block(loom_kernel_def_body(kernel_op_a));
  const uint16_t offset_b = entry_a ? entry_a->arg_count : (uint16_t)0;
  const loom_block_t* entry_b =
      loom_region_const_entry_block(loom_kernel_def_body(kernel_op_b));
  const uint16_t entry_b_count = entry_b ? entry_b->arg_count : (uint16_t)0;
  const loom_location_id_t location = fused_kernel_op->location;
  loom_builder_ip_t saved = loom_builder_enter_region(
      builder, fused_kernel_op, loom_kernel_def_body(fused_kernel_op));
  // Barriers at the seam separate the producer's body from the consumer's.
  // A seam barrier is redundant when the producer already ends or the
  // consumer begins with an equivalent one, and the consumer's leading
  // barriers are redundant when the seam run already provides them.
  loom_kernel_fusion_seam_barriers_t seam = {0};
  const loom_op_t* producer_barrier =
      loom_kernel_fusion_trailing_barrier(source_module_a, kernel_op_a);
  if (producer_barrier != NULL) {
    loom_kernel_fusion_record_seam_barrier(producer_barrier, &seam);
  }
  const loom_op_t* consumer_barrier =
      loom_kernel_fusion_leading_barrier(source_module_b, kernel_op_b);
  const bool memory_exchange = exchange == LOOM_KERNEL_EXCHANGE_MEMORY;
  const bool insert_global =
      memory_exchange && kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL &&
      !seam.global_acq_rel &&
      !(consumer_barrier != NULL && loom_kernel_fusion_is_seam_barrier(
                                        consumer_barrier,
                                        LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL));
  // The local intermediate lives in workgroup storage across the seam, so
  // it needs the separating barrier as much as the bodies' own storage does.
  const bool insert_workgroup =
      (share_workgroup_storage || local_intermediate != NULL) &&
      !seam.workgroup_acq_rel &&
      !(consumer_barrier != NULL &&
        loom_kernel_fusion_is_seam_barrier(
            consumer_barrier, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP));
  seam.global_acq_rel |= insert_global;
  seam.workgroup_acq_rel |= insert_workgroup;
  const uint16_t skip_leading_consumer =
      loom_kernel_fusion_redundant_leading_barriers(source_module_b,
                                                    kernel_op_b, seam);
  iree_status_t status = iree_ok_status();
  if (exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS) {
    status = loom_kernel_fusion_fuse_loops(
        target_module, builder, kernel_op_a, kernel_op_b, fused_entry->arg_ids,
        bodies, first_counts, second_counts, arena);
  } else if (!memory_exchange) {
    status = loom_kernel_fusion_forward(
        target_module, builder, kernel_op_a, kernel_op_b, fused_entry->arg_ids,
        exchange, host_size->x, bindings, binding_count,
        options->shared_loads, options->shared_load_count,
        options->elide_stores, insert_workgroup, skip_leading_consumer, bodies,
        arena);
  } else if (kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL) {
    // A local intermediate is allocated in workgroup storage at the start of
    // the fused body, and both bodies reach it through their intermediate
    // arguments in place of the entry arguments. The entry arguments then
    // fall away as unused.
    const loom_value_id_t* first_arguments = fused_entry->arg_ids;
    const loom_value_id_t* second_arguments = fused_entry->arg_ids;
    if (local_intermediate != NULL) {
      loom_value_id_t byte_count = LOOM_VALUE_ID_INVALID;
      loom_op_t* byte_count_op = NULL;
      status = loom_index_constant_build(
          builder, loom_attr_i64((int64_t)local_intermediate->bytes),
          loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location, &byte_count_op);
      if (iree_status_is_ok(status)) {
        byte_count = loom_index_constant_result(byte_count_op);
      }
      loom_op_t* alloca_op = NULL;
      if (iree_status_is_ok(status)) {
        status = loom_buffer_alloca_build(
            builder, /*build_flags=*/0,
            LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_VALUE_ID_INVALID,
            (int64_t)local_intermediate->alignment, byte_count,
            loom_type_buffer(), location, &alloca_op);
      }
      if (iree_status_is_ok(status)) {
        const loom_value_id_t local_value =
            loom_buffer_alloca_result(alloca_op);
        loom_value_id_t* first_copy = NULL;
        loom_value_id_t* second_copy = NULL;
        status = iree_arena_allocate_array(
            arena, entry_a->arg_count + entry_b_count, sizeof(*first_copy),
            (void**)&first_copy);
        if (iree_status_is_ok(status)) {
          memcpy(first_copy, fused_entry->arg_ids,
                 entry_a->arg_count * sizeof(*first_copy));
          first_copy[local_intermediate->producer_argument] = local_value;
          second_copy = first_copy + entry_a->arg_count;
          memcpy(second_copy, fused_entry->arg_ids + entry_a->arg_count,
                 entry_b_count * sizeof(*second_copy));
          second_copy[local_intermediate->consumer_argument] = local_value;
          first_arguments = first_copy;
          second_arguments = second_copy;
        }
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_kernel_fusion_clone_body(
          source_module_a, kernel_op_a, target_module, builder, first_arguments,
          0, /*skip_leading=*/0, arena);
    }
    loom_op_t* barrier_op = NULL;
    if (iree_status_is_ok(status) && insert_global) {
      status = loom_kernel_barrier_build(
          builder, LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
          LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL, location,
          &barrier_op);
    }
    if (iree_status_is_ok(status) && insert_workgroup) {
      // The global barrier orders the intermediate; a workgroup barrier
      // additionally separates the two bodies' storage lifetimes.
      loom_op_t* storage_barrier_op = NULL;
      status = loom_kernel_barrier_build(
          builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
          LOOM_ATOMIC_SCOPE_WORKGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL, location,
          &storage_barrier_op);
    }
    if (iree_status_is_ok(status)) {
      status = loom_kernel_fusion_clone_body(
          source_module_b, kernel_op_b, target_module, builder,
          second_arguments, local_intermediate != NULL ? 0 : offset_b,
          skip_leading_consumer, arena);
    }
  } else {
    const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
    const uint64_t total_a =
        (uint64_t)first_counts[0] * first_counts[1] * first_counts[2];
    const uint64_t host_threads =
        (uint64_t)host_size->x * host_size->y * host_size->z;
    const uint64_t first_threads =
        (uint64_t)first_size->x * first_size->y * first_size->z;
    const uint64_t second_threads =
        (uint64_t)second_size->x * second_size->y * second_size->z;
    const bool remap_a =
        first_threads != host_threads || first_size->x != host_size->x ||
        first_size->y != host_size->y || first_size->z != host_size->z;
    const bool remap_b =
        second_threads != host_threads || second_size->x != host_size->x ||
        second_size->y != host_size->y || second_size->z != host_size->z;
    const bool guard_a = first_threads < host_threads;
    const bool guard_b = second_threads < host_threads;

    loom_op_t* linear_x_op = NULL;
    status = loom_kernel_workgroup_id_build(builder, LOOM_KERNEL_DIMENSION_X,
                                            index_type, location, &linear_x_op);
    const loom_value_id_t linear_x =
        iree_status_is_ok(status) ? loom_kernel_workgroup_id_result(linear_x_op)
                                  : LOOM_VALUE_ID_INVALID;
    loom_value_id_t total_a_value = LOOM_VALUE_ID_INVALID;
    if (iree_status_is_ok(status)) {
      status = loom_kernel_fusion_build_index_constant(
          builder, (int64_t)total_a, location, &total_a_value);
    }
    loom_op_t* select_a_op = NULL;
    if (iree_status_is_ok(status)) {
      status =
          loom_index_cmp_build(builder, LOOM_INDEX_CMP_PREDICATE_ULT, linear_x,
                               total_a_value, location, &select_a_op);
    }
    loom_value_id_t linear_b = LOOM_VALUE_ID_INVALID;

    // Linear workitem index in the host workgroup when either branch needs a
    // different workitem geometry or is guarded by its original thread count.
    const bool need_thread_linear = remap_a || remap_b || guard_a || guard_b;
    loom_value_id_t linear_thread = LOOM_VALUE_ID_INVALID;
    if (iree_status_is_ok(status) && need_thread_linear) {
      loom_op_t* wi_x_op = NULL;
      loom_op_t* wi_y_op = NULL;
      loom_op_t* wi_z_op = NULL;
      status = loom_kernel_workitem_id_build(builder, LOOM_KERNEL_DIMENSION_X,
                                             index_type, location, &wi_x_op);
      if (iree_status_is_ok(status)) {
        status = loom_kernel_workitem_id_build(builder, LOOM_KERNEL_DIMENSION_Y,
                                               index_type, location, &wi_y_op);
      }
      if (iree_status_is_ok(status)) {
        status = loom_kernel_workitem_id_build(builder, LOOM_KERNEL_DIMENSION_Z,
                                               index_type, location, &wi_z_op);
      }
      loom_value_id_t z_scaled = LOOM_VALUE_ID_INVALID;
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_emit_index_mul_constant(
            builder, loom_kernel_workitem_id_result(wi_z_op), host_size->y,
            location, &z_scaled);
      }
      loom_op_t* yz_op = NULL;
      if (iree_status_is_ok(status)) {
        status = loom_index_add_build(builder, z_scaled,
                                      loom_kernel_workitem_id_result(wi_y_op),
                                      index_type, location, &yz_op);
      }
      loom_value_id_t yz_scaled = LOOM_VALUE_ID_INVALID;
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_emit_index_mul_constant(
            builder, loom_index_add_result(yz_op), host_size->x, location,
            &yz_scaled);
      }
      loom_op_t* linear_thread_op = NULL;
      if (iree_status_is_ok(status)) {
        status = loom_index_add_build(builder, yz_scaled,
                                      loom_kernel_workitem_id_result(wi_x_op),
                                      index_type, location, &linear_thread_op);
      }
      if (iree_status_is_ok(status)) {
        linear_thread = loom_index_add_result(linear_thread_op);
      }
    }

    loom_value_id_t guard_a_const = LOOM_VALUE_ID_INVALID;
    loom_value_id_t guard_b_const = LOOM_VALUE_ID_INVALID;
    if (iree_status_is_ok(status) && guard_a) {
      status = loom_kernel_fusion_build_index_constant(
          builder, (int64_t)first_threads, location, &guard_a_const);
    }
    if (iree_status_is_ok(status) && guard_b) {
      status = loom_kernel_fusion_build_index_constant(
          builder, (int64_t)second_threads, location, &guard_b_const);
    }
    loom_op_t* branch_op = NULL;
    if (iree_status_is_ok(status)) {
      status =
          loom_scf_if_build(builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION,
                            loom_index_cmp_result(select_a_op), NULL, 0, NULL,
                            0, location, &branch_op);
    }
    loom_value_id_t linear_a = linear_x;
    if (iree_status_is_ok(status)) {
      loom_builder_ip_t then_saved = loom_builder_enter_region(
          builder, branch_op, loom_scf_if_then_region(branch_op));
      status = loom_kernel_fusion_assume_linear_range(
          builder, linear_x, total_a, location, &linear_a);
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_clone_branch(
            source_module_a, kernel_op_a, target_module, builder, fused_entry,
            0, guard_a, linear_thread, guard_a_const, location, arena);
      }
      if (iree_status_is_ok(status)) {
        loom_op_t* yield_op = NULL;
        status = loom_scf_yield_build(builder, NULL, 0, location, &yield_op);
      }
      loom_builder_restore(builder, then_saved);
    }
    const uint64_t total_b =
        (uint64_t)second_counts[0] * second_counts[1] * second_counts[2];
    if (iree_status_is_ok(status)) {
      loom_builder_ip_t else_saved = loom_builder_enter_region(
          builder, branch_op, loom_scf_if_else_region(branch_op));
      loom_op_t* linear_b_op = NULL;
      status = loom_index_sub_build(builder, linear_x, total_a_value,
                                    index_type, location, &linear_b_op);
      if (iree_status_is_ok(status)) {
        linear_b = loom_index_sub_result(linear_b_op);
      }
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_assume_linear_range(
            builder, linear_b, total_b, location, &linear_b);
      }
      if (iree_status_is_ok(status)) {
        status = loom_kernel_fusion_clone_branch(
            source_module_b, kernel_op_b, target_module, builder, fused_entry,
            offset_b, guard_b, linear_thread, guard_b_const, location, arena);
      }
      if (iree_status_is_ok(status)) {
        loom_op_t* yield_op = NULL;
        status = loom_scf_yield_build(builder, NULL, 0, location, &yield_op);
      }
      loom_builder_restore(builder, else_saved);
    }
    if (iree_status_is_ok(status)) {
      const loom_kernel_fusion_coord_map_t map_a_coords = {
          .linear_wg = linear_a,
          .wg_dims = {first_counts[0], first_counts[1], first_counts[2]},
          .orig_sizes = {first_size->x, first_size->y, first_size->z},
          .remap_workitem = remap_a,
          .linear_thread = linear_thread,
      };
      status = loom_kernel_fusion_rewrite_branch_intrinsics(
          target_module, loom_scf_if_then_region(branch_op), &map_a_coords,
          arena);
    }
    if (iree_status_is_ok(status)) {
      const loom_kernel_fusion_coord_map_t map_b_coords = {
          .linear_wg = linear_b,
          .wg_dims = {second_counts[0], second_counts[1], second_counts[2]},
          .orig_sizes = {second_size->x, second_size->y, second_size->z},
          .remap_workitem = remap_b,
          .linear_thread = linear_thread,
      };
      status = loom_kernel_fusion_rewrite_branch_intrinsics(
          target_module, loom_scf_if_else_region(branch_op), &map_b_coords,
          arena);
    }
  }
  if (iree_status_is_ok(status)) {
    loom_op_t* return_op = NULL;
    status = loom_kernel_return_build(builder, location, &return_op);
  }
  loom_builder_restore(builder, saved);
  return status;
}

static iree_status_t loom_kernel_fusion_remap_kernel_predicates(
    loom_module_t* target_module, const loom_module_t* source_module,
    const loom_op_t* source_kernel_op, const loom_block_t* source_entry,
    const loom_value_id_t* target_arguments, uint16_t target_offset,
    iree_arena_allocator_t* arena, loom_predicate_t** out_predicates,
    iree_host_size_t* out_count) {
  *out_predicates = NULL;
  *out_count = 0;
  const loom_func_like_t source_kernel =
      loom_func_like_const_cast(source_module, source_kernel_op);
  uint16_t predicate_count = 0;
  const loom_predicate_t* predicates =
      loom_func_like_predicates(source_kernel, &predicate_count);
  if (predicate_count == 0) {
    return iree_ok_status();
  }
  loom_ir_remap_t remap = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(source_module, target_module,
                                                arena, NULL, &remap));
  if (source_entry != NULL && source_entry->arg_count != 0) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
        &remap, source_entry->arg_ids, target_arguments + target_offset,
        source_entry->arg_count));
  }
  loom_predicate_t* remapped = NULL;
  IREE_RETURN_IF_ERROR(loom_ir_remap_predicate_list(
      &remap, predicates, predicate_count, &remapped));
  *out_predicates = remapped;
  *out_count = predicate_count;
  return iree_ok_status();
}

static iree_status_t loom_kernel_fusion_set_kernel_predicates(
    loom_module_t* module, loom_op_t* kernel_op, const loom_predicate_t* first,
    iree_host_size_t first_count, const loom_predicate_t* second,
    iree_host_size_t second_count, iree_arena_allocator_t* arena) {
  const iree_host_size_t total = first_count + second_count;
  if (total == 0) {
    return iree_ok_status();
  }
  loom_predicate_t* merged = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, total, sizeof(*merged),
                                                 (void**)&merged));
  if (first_count != 0) {
    memcpy(merged, first, first_count * sizeof(*merged));
  }
  if (second_count != 0) {
    memcpy(merged + first_count, second, second_count * sizeof(*merged));
  }
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, arena);
  const loom_func_like_t kernel = loom_func_like_cast(module, kernel_op);
  const uint8_t predicates_attr_index = kernel.vtable->predicates_attr_index;
  IREE_ASSERT_NE(predicates_attr_index, LOOM_ATTR_INDEX_NONE);
  iree_status_t status =
      loom_rewriter_set_attr(&rewriter, kernel_op, predicates_attr_index,
                             loom_attr_predicate_list(merged, (uint16_t)total));
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

// True for an assumption op whose results pair one to one with its operands.
static bool loom_kernel_fusion_assumption_is_paired(const loom_op_t* op) {
  if (op->region_count != 0 || op->operand_count != op->result_count) {
    return false;
  }
  switch (op->kind) {
    case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
    case LOOM_OP_BUFFER_ASSUME_NOALIAS:
    case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
    case LOOM_OP_VIEW_DUPLICATE:
      return true;
    default:
      return false;
  }
}

// An assumption that pairs its operands with its results keeps only the pairs
// whose results are still used. A fused body would otherwise carry an
// argument that only fed a store or load the forwarding removed, because the
// assumption still names it beside a buffer the body does use.
static iree_status_t loom_kernel_fusion_prune_assumption(
    loom_module_t* module, loom_op_t* op, loom_block_t* entry,
    iree_arena_allocator_t* arena, bool* out_pruned) {
  *out_pruned = false;
  if (!loom_kernel_fusion_assumption_is_paired(op) || op->result_count < 2) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t* results = loom_op_const_results(op);
  uint16_t live = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    live += loom_module_value_has_uses(module, results[i]);
  }
  // Nothing to drop, or nothing left: the trivially dead pass erases the op.
  if (live == 0 || live == op->result_count) {
    return iree_ok_status();
  }
  loom_value_id_t* live_operands = NULL;
  loom_type_t* live_types = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, live, sizeof(*live_operands), (void**)&live_operands));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, live, sizeof(*live_types), (void**)&live_types));
  uint16_t kept = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (!loom_module_value_has_uses(module, results[i])) {
      continue;
    }
    live_operands[kept] = operands[i];
    live_types[kept] = loom_module_value_type(module, results[i]);
    ++kept;
  }
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, entry, &builder);
  loom_builder_set_before(&builder, op);
  loom_op_t* replacement = NULL;
  switch (op->kind) {
    case LOOM_OP_BUFFER_ASSUME_ALIGNMENT:
      IREE_RETURN_IF_ERROR(loom_buffer_assume_alignment_build(
          &builder, live_operands, live,
          loom_buffer_assume_alignment_minimum_alignment(op), live_types,
          live, op->location, &replacement));
      break;
    case LOOM_OP_BUFFER_ASSUME_NOALIAS:
      IREE_RETURN_IF_ERROR(loom_buffer_assume_noalias_build(
          &builder, live_operands, live, live_types, live, op->location,
          &replacement));
      break;
    case LOOM_OP_VIEW_ASSUME_ALIGNMENT:
      IREE_RETURN_IF_ERROR(loom_view_assume_alignment_build(
          &builder, live_operands, live,
          loom_view_assume_alignment_minimum_alignment(op), live_types,
          live, op->location, &replacement));
      break;
    default:
      IREE_RETURN_IF_ERROR(loom_view_duplicate_build(
          &builder, live_operands, live, live_types, live, op->location,
          &replacement));
      break;
  }
  const loom_value_id_t* replacement_results =
      loom_op_const_results(replacement);
  for (uint16_t i = 0, k = 0; i < op->result_count; ++i) {
    if (!loom_module_value_has_uses(module, results[i])) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_value_replace_all_uses_with(module, results[i],
                                         replacement_results[k++]));
  }
  IREE_RETURN_IF_ERROR(loom_op_erase(module, op));
  *out_pruned = true;
  return iree_ok_status();
}

iree_status_t loom_kernel_fusion_prune_unused_arguments(
    loom_module_t* module, loom_op_t* kernel_op, iree_arena_allocator_t* arena,
    const uint16_t** out_used_argument_indices,
    uint16_t* out_used_argument_count) {
  *out_used_argument_indices = NULL;
  *out_used_argument_count = 0;
  const loom_func_like_t function = loom_func_like_cast(module, kernel_op);
  loom_block_t* entry = loom_region_entry_block(loom_func_like_body(function));
  if (entry == NULL || entry->arg_count == 0) {
    return iree_ok_status();
  }
  // Forwarding can leave pure view/assume chains that only fed the removed
  // store/load. Erase those dead ops before deciding which entry arguments are
  // still used. A dead chain comes apart one op at a time, from its last use
  // backwards, and each op that falls away may leave a paired assumption
  // with a result nobody uses.
  bool changed = true;
  while (changed) {
    changed = false;
    loom_op_t* dead = NULL;
    loom_op_t* op = NULL;
    loom_block_for_each_op(entry, op) {
      if (loom_op_is_trivially_dead(module, op)) {
        dead = op;
        break;
      }
    }
    if (dead != NULL) {
      IREE_RETURN_IF_ERROR(loom_op_erase(module, dead));
      changed = true;
      continue;
    }
    for (loom_op_t* assumption = entry->first_op; assumption != NULL;) {
      loom_op_t* next = assumption->next_op;
      bool pruned = false;
      IREE_RETURN_IF_ERROR(loom_kernel_fusion_prune_assumption(
          module, assumption, entry, arena, &pruned));
      changed |= pruned;
      assumption = next;
    }
  }
  const uint16_t arg_count = entry->arg_count;
  bool* remove = NULL;
  uint16_t* indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, arg_count, sizeof(*remove), (void**)&remove));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, arg_count, sizeof(*indices), (void**)&indices));
  uint16_t kept = 0;
  for (uint16_t i = 0; i < arg_count; ++i) {
    const loom_value_id_t value = entry->arg_ids[i];
    const bool used = loom_module_value_has_uses(module, value);
    remove[i] = !used;
    if (used) {
      indices[kept++] = i;
    }
  }
  (void)loom_block_remove_args(module, entry, remove, arg_count);
  *out_used_argument_indices = indices;
  *out_used_argument_count = kept;
  return iree_ok_status();
}

iree_status_t loom_kernel_fusion_erase_dead_intermediates(
    loom_rewriter_t* rewriter, const loom_value_id_t* values, uint16_t count) {
  for (uint16_t i = 0; i < count; ++i) {
    loom_op_t* def = loom_rewriter_value_defining_op(rewriter, values[i]);
    if (def == NULL) {
      continue;
    }
    if (loom_buffer_view_isa(def) &&
        loom_rewriter_is_trivially_dead(rewriter, def)) {
      const loom_value_id_t root = loom_buffer_view_buffer(def);
      loom_op_t* root_def = loom_rewriter_value_defining_op(rewriter, root);
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, def));
      if (root_def != NULL && loom_buffer_alloca_isa(root_def) &&
          !loom_module_value_has_uses(rewriter->module, root)) {
        IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, root_def));
      }
      continue;
    }
    if (loom_buffer_alloca_isa(def) &&
        !loom_module_value_has_uses(rewriter->module, values[i])) {
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, def));
      continue;
    }
    // The intermediate reached the launches through an assumption that
    // names other buffers beside it. Drop its pair, then the allocation
    // that only fed it.
    if (loom_kernel_fusion_assumption_is_paired(def) &&
        !loom_module_value_has_uses(rewriter->module, values[i])) {
      const loom_value_id_t* operands = loom_op_const_operands(def);
      const loom_value_id_t* results = loom_op_const_results(def);
      loom_value_id_t source = LOOM_VALUE_ID_INVALID;
      for (uint16_t r = 0; r < def->result_count; ++r) {
        if (results[r] == values[i]) {
          source = operands[r];
        }
      }
      bool pruned = false;
      IREE_RETURN_IF_ERROR(loom_kernel_fusion_prune_assumption(
          rewriter->module, def, def->parent_block, rewriter->arena,
          &pruned));
      (void)pruned;
      loom_op_t* source_def =
          loom_rewriter_value_defining_op(rewriter, source);
      if (source_def != NULL && loom_buffer_alloca_isa(source_def) &&
          !loom_module_value_has_uses(rewriter->module, source)) {
        IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, source_def));
      }
    }
  }
  return iree_ok_status();
}

iree_status_t loom_kernel_fusion_build(
    loom_module_t* module, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_fusion_options_t* options, loom_symbol_ref_t fused_ref,
    bool prune_unused_arguments, const uint16_t** out_used_argument_indices,
    uint16_t* out_used_argument_count, iree_arena_allocator_t* arena) {
  if (out_used_argument_indices) {
    *out_used_argument_indices = NULL;
  }
  if (out_used_argument_count) {
    *out_used_argument_count = 0;
  }
  loom_op_t* a = first->kernel_def_op;
  loom_op_t* b = second->kernel_def_op;
  const loom_block_t* entry_a =
      loom_region_const_entry_block(loom_kernel_def_body(a));
  const loom_block_t* entry_b =
      loom_region_const_entry_block(loom_kernel_def_body(b));
  const iree_host_size_t count =
      (iree_host_size_t)entry_a->arg_count + entry_b->arg_count;
  loom_type_t* types = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, count, sizeof(*types), (void**)&types));
  for (uint16_t i = 0; i < entry_a->arg_count; ++i) {
    types[i] = loom_module_value_type(module, entry_a->arg_ids[i]);
  }
  for (uint16_t i = 0; i < entry_b->arg_count; ++i) {
    types[entry_a->arg_count + i] =
        loom_module_value_type(module, entry_b->arg_ids[i]);
  }

  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  const loom_func_like_t function = loom_func_like_cast(module, a);
  const loom_symbol_ref_t target = loom_kernel_def_target(a);
  loom_kernel_def_build_flags_t flags = 0;
  if (loom_symbol_ref_is_valid(target)) {
    flags |= LOOM_KERNEL_DEF_BUILD_FLAG_HAS_TARGET;
  }
  if (loom_func_like_has_requires(function)) {
    flags |= LOOM_KERNEL_DEF_BUILD_FLAG_HAS_REQUIRES;
  }
  loom_op_t* kernel = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_def_build(
      &builder, flags, /*linkage=*/0, /*retain=*/0, target,
      LOOM_STRING_ID_INVALID, /*export_linkage=*/0, fused_ref, NULL, 0,
      loom_func_like_requires(function), types, count, NULL, 0, a->location,
      &kernel));

  const loom_target_dispatch_workgroup_count_t ga = first->workgroup_count;
  const loom_target_dispatch_workgroup_count_t gb = second->workgroup_count;
  const uint32_t grid_a[3] = {ga.x, ga.y, ga.z};
  const uint32_t grid_b[3] = {gb.x, gb.y, gb.z};
  const loom_target_workgroup_size_t sa = first->workgroup_size;
  const loom_target_workgroup_size_t sb = second->workgroup_size;
  const uint32_t size_a[3] = {sa.x, sa.y, sa.z};
  const uint32_t size_b[3] = {sb.x, sb.y, sb.z};
  uint32_t size[3];
  const bool selected =
      loom_kernel_fusion_select_host_size(size_a, size_b, size);
  IREE_ASSERT(selected);
  (void)selected;
  const loom_target_workgroup_size_t host = {size[0], size[1], size[2]};
  uint32_t grid[3] = {ga.x, ga.y, ga.z};
  if (options->kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL &&
      options->exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS) {
    // Every workgroup of both launches: the shared ones run the fused loop.
    grid[0] = iree_max(ga.x, gb.x);
    grid[1] = iree_max(ga.y, gb.y);
    grid[2] = iree_max(ga.z, gb.z);
  } else if (options->kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL &&
             options->exchange != LOOM_KERNEL_EXCHANGE_SHARED_LOAD) {
    // A combined grid runs each body in its own workgroups.
    grid[0] = ga.x * ga.y * ga.z + gb.x * gb.y * gb.z;
    grid[1] = grid[2] = 1;
  }
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_static_config(
      &builder, kernel, &host, grid, a->location));

  const loom_block_t* entry =
      loom_region_const_entry_block(loom_kernel_def_body(kernel));
  loom_predicate_t *pa = NULL, *pb = NULL;
  iree_host_size_t na = 0, nb = 0;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_remap_kernel_predicates(
      module, module, a, entry_a, entry->arg_ids, 0, arena, &pa, &na));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_remap_kernel_predicates(
      module, module, b, entry_b, entry->arg_ids, entry_a->arg_count, arena,
      &pb, &nb));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_set_kernel_predicates(
      module, kernel, pa, na, pb, nb, arena));
  // A producer-then-consumer fusion runs every use of the first body's
  // workgroup storage before the second body allocates its own. Separating
  // the two lifetimes with a barrier lets lowering share their ranges, so
  // the fused product needs the larger body's storage rather than the sum.
  // A horizontal fusion runs both bodies at once and keeps the sum.
  const loom_kernel_body_summary_t bodies[2] = {first->body, second->body};
  const bool share_workgroup_storage =
      options->kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL &&
      (first->body.workgroup_storage_bytes != 0 ||
       first->body.has_dynamic_workgroup_storage) &&
      (second->body.workgroup_storage_bytes != 0 ||
       second->body.has_dynamic_workgroup_storage);
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build_fused_kernel_body(
      module, a, module, b, kernel, entry, options,
      share_workgroup_storage, bodies, grid_a, grid_b, &sa, &sb, &host, module,
      &builder, arena));
  if (!prune_unused_arguments || out_used_argument_indices == NULL ||
      out_used_argument_count == NULL) {
    return iree_ok_status();
  }
  return loom_kernel_fusion_prune_unused_arguments(
      module, kernel, arena, out_used_argument_indices,
      out_used_argument_count);
}
