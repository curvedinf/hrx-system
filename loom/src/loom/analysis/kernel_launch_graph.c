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
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/util/reference_facts.h"

#define LOOM_KERNEL_LAUNCH_GRAPH_MAX_VIEW_DEPTH 12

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
    case LOOM_OP_VIEW_DUPLICATE: {
      const loom_value_id_t* operands = loom_op_const_operands(defining_op);
      const loom_value_id_t* results = loom_op_const_results(defining_op);
      bool found = false;
      if (defining_op->result_count == defining_op->operand_count) {
        for (uint16_t i = 0; i < defining_op->result_count; ++i) {
          if (results[i] == value_id) {
            source = operands[i];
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
    case LOOM_OP_BUFFER_ALLOCA:
    case LOOM_OP_VIEW_ALLOCA:
      if (out_internal) {
        *out_internal = true;
      }
      if (out_argument_index) {
        *out_argument_index = UINT16_MAX;
      }
      return true;
    default:
      return false;
  }
  if (source == LOOM_VALUE_ID_INVALID) {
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
    if (depth &&
        (loom_scalar_addf_isa(def) || loom_vector_addf_isa(def) ||
         loom_scalar_mulf_isa(def) || loom_vector_mulf_isa(def) ||
         loom_scalar_divf_isa(def) || loom_vector_divf_isa(def)) &&
        loom_launch_has_input(module, def, reduction, depth - 1)) {
      return true;
    }
  }
  return false;
}

static void loom_launch_record_structure(const loom_module_t* module,
                                         const loom_op_t* op,
                                         loom_kernel_body_summary_t* summary) {
  if (loom_launch_is_reduction(op)) {
    ++summary->reductions;
    summary->exp_feeds_reduction |= loom_launch_has_input(module, op, false, 2);
  } else if (loom_scalar_rsqrtf_isa(op) || loom_vector_rsqrtf_isa(op)) {
    summary->reduction_feeds_rsqrt |=
        loom_launch_has_input(module, op, true, 2);
  } else if (loom_kernel_subgroup_scan_isa(op) ||
             loom_kernel_workgroup_scan_isa(op)) {
    ++summary->scans;
  } else if (loom_vector_dot4i_isa(op) || loom_vector_dot8i4_isa(op) ||
             loom_vector_dot4f8_isa(op)) {
    ++summary->packed_dots;
  } else if (loom_vector_dotf_isa(op) || loom_vector_dot2f_isa(op)) {
    ++summary->dots;
  } else if (op->kind == LOOM_OP_VECTOR_GATHER ||
             op->kind == LOOM_OP_VECTOR_GATHER_MASK) {
    ++summary->gathers;
  }
}

// Require the formal itself, or a dense zero-offset projection of the
// formal buffer. Root equality alone cannot prove element correspondence.
loom_kernel_lane_access_t loom_kernel_launch_lane_access(
    const loom_module_t* module, const loom_block_t* entry, const loom_op_t* op,
    bool store) {
  loom_kernel_lane_access_t access = {0};
  const loom_value_id_t view =
      store ? loom_view_store_view(op) : loom_view_load_view(op);
  const loom_type_t type = loom_module_value_type(module, view);
  if (!loom_type_is_view(type) || loom_type_rank(type) != 1 ||
      loom_type_has_encoding(type) || loom_type_has_reference_element(type) ||
      loom_scalar_type_bitwidth(loom_type_element_type(type)) < 8 ||
      (store ? loom_view_store_memory_flags(op)
             : loom_view_load_memory_flags(op))) {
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
  if (!loom_kernel_launch_graph_value_in_block(entry, argument,
                                               &access.parameter)) {
    return access;
  }
  access.element = loom_type_element_type(type);
  const loom_value_slice_t indices =
      store ? loom_view_store_indices(op) : loom_view_load_indices(op);
  const loom_attribute_t literals = store ? loom_view_store_static_indices(op)
                                          : loom_view_load_static_indices(op);
  if (indices.count == 0 && literals.i64_array && literals.i64_array[0] == 0) {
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
    }
  }
  return access;
}

static iree_status_t loom_kernel_launch_graph_summarize_region(
    const loom_module_t* module, const loom_block_t* body_block,
    const loom_region_t* region, loom_kernel_body_summary_t* summary) {
  loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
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
        ++summary->scalar_store_count;
        if (block == body_block) {
          summary->output =
              loom_kernel_launch_lane_access(module, body_block, op, true);
        }
      } else if (loom_view_load_isa(op)) {
        ++summary->scalar_load_count;
        if (block == body_block && !summary->stores) {
          summary->input =
              loom_kernel_launch_lane_access(module, body_block, op, false);
        }
      }
      loom_launch_record_structure(module, op, summary);
      ++summary->operation_count;
      uint64_t hash = summary->structural_hash;
      hash ^= (uint64_t)op->kind;
      hash *= UINT64_C(1099511628211);

      loom_value_id_t view_value = LOOM_VALUE_ID_INVALID;
      loom_view_access_flags_t access_flags = 0;
      if (loom_kernel_launch_graph_memory_view_operand(op, &view_value,
                                                       &access_flags)) {
        uint16_t argument_index = UINT16_MAX;
        bool internal = false;
        if (!loom_kernel_launch_graph_trace_view_root(
                module, body_block, view_value, &argument_index, &internal,
                0) ||
            (!internal && argument_index >= summary->parameter_count)) {
          summary->has_opaque_memory = true;
        } else if (internal) {
          // Kernel-private allocation: no caller-visible parameter effect.
        } else {
          summary->loads +=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ);
          summary->stores +=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE);
          summary->write_parameters[argument_index] |=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_WRITE);
          summary->read_parameters[argument_index] |=
              iree_any_bit_set(access_flags, LOOM_VIEW_ACCESS_READ);
        }
        uint64_t access =
            (uint64_t)access_flags | ((uint64_t)argument_index << 8);
        hash ^= access;
        hash *= UINT64_C(1099511628211);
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

      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t r = 0; r < op->region_count; ++r) {
        if (regions[r] && regions[r]->block_count != 0) {
          IREE_RETURN_IF_ERROR(loom_kernel_launch_graph_summarize_region(
              module, body_block, regions[r], summary));
        }
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_kernel_launch_graph_summarize_kernel_body(
    const loom_module_t* module, const loom_op_t* kernel_op,
    iree_arena_allocator_t* arena, loom_kernel_body_summary_t* out_summary) {
  *out_summary = (loom_kernel_body_summary_t){
      .structural_hash = UINT64_C(1469598103934665603),
  };
  if (!kernel_op || !loom_kernel_def_isa(kernel_op)) {
    return iree_ok_status();
  }
  const loom_func_like_t kernel = loom_func_like_const_cast(module, kernel_op);
  if (!loom_func_like_isa(kernel)) {
    return iree_ok_status();
  }
  const loom_region_t* body = loom_kernel_def_body(kernel_op);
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
    memset(out_summary->read_parameters, 0, entry->arg_count);
    memset(out_summary->write_parameters, 0, entry->arg_count);
  }
  out_summary->single_block = body->block_count == 1 && terminator &&
                              loom_kernel_return_isa(terminator);
  out_summary->valid = true;
  IREE_RETURN_IF_ERROR(loom_kernel_launch_graph_summarize_region(
      module, entry, body, out_summary));
  if (out_summary->has_matrix_operations) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_TILED_MATRIX;
  } else if (out_summary->packed_dots) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_PACKED_DOT;
  } else if (out_summary->dots) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_DOT;
  } else if (out_summary->reduction_feeds_rsqrt) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_REDUCTION_RSQRT;
  } else if (out_summary->exp_feeds_reduction) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_EXP_REDUCTION;
  } else if (out_summary->scans) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_SCAN;
  } else if (out_summary->reductions) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION;
  } else if (out_summary->gathers) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_GATHER;
  } else if (!out_summary->has_opaque_memory &&
             (out_summary->stores || out_summary->has_vector_memory ||
              out_summary->workgroup_id_axes_mask != 0 ||
              out_summary->workitem_id_axes_mask != 0) &&
             !out_summary->has_atomic && !out_summary->has_async) {
    out_summary->idiom = LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE;
  }
  return iree_ok_status();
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

void loom_kernel_launch_classify_pair(
    const loom_value_fact_table_t* facts,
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
      ++conflicts;
      if (write_a && second->body.read_parameters[j] && !write_b &&
          lhs.root_value_id == rhs.root_value_id) {
        out->producer_write_argument = i;
        out->consumer_read_argument = j;
        out->intermediate_value = a;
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
    // still requires the original synchronization boundary.
    if (producer.index != LOOM_KERNEL_LANE_INDEX_UNKNOWN &&
        producer.index == consumer.index &&
        producer.element == consumer.element &&
        producer.parameter == out->producer_write_argument &&
        consumer.parameter == out->consumer_read_argument &&
        first->arguments.values[producer.parameter] ==
            second->arguments.values[consumer.parameter] &&
        first->body.scalar_store_count == 1 && first->body.stores == 1 &&
        second->body.scalar_load_count == 1 && second->body.loads == 1 &&
        (single || (conflicts == 1 &&
                    !first->body.read_parameters[producer.parameter])) &&
        a.x == b.x && a.y == 1 && b.y == 1 && a.z == 1 && b.z == 1 &&
        first->workgroup_count.x == grids[0] &&
        second->workgroup_count.x == grids[1] && grids[0] == grids[1] &&
        (single || producer.index == LOOM_KERNEL_LANE_INDEX_GLOBAL_X ||
         (grids[0] == 1 && producer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X))) {
      out->kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL;
      out->scope = LOOM_KERNEL_DEPENDENCY_WORKITEM;
      out->exchange = LOOM_KERNEL_EXCHANGE_REGISTER;
      out->legal = true;
      return;
    }
    if (grids[0] != 1 || grids[1] != 1 || a.x != b.x || a.y != b.y ||
        a.z != b.z) {
      out->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT;
      out->scope = LOOM_KERNEL_DEPENDENCY_GRID;
      return;
    }
    out->broadcasts_first =
        conflicts == 1 && threads[0] > 1 && a.y == 1 && a.z == 1 &&
        (producer.index == LOOM_KERNEL_LANE_INDEX_LOCAL_X ||
         producer.index == LOOM_KERNEL_LANE_INDEX_GLOBAL_X) &&
        consumer.index == LOOM_KERNEL_LANE_INDEX_ZERO &&
        producer.element == consumer.element &&
        (producer.element == LOOM_SCALAR_TYPE_I32 ||
         producer.element == LOOM_SCALAR_TYPE_F32) &&
        producer.parameter == out->producer_write_argument &&
        consumer.parameter == out->consumer_read_argument &&
        first->arguments.values[producer.parameter] ==
            second->arguments.values[consumer.parameter] &&
        !first->body.read_parameters[producer.parameter] &&
        first->body.scalar_store_count == 1 && first->body.stores == 1 &&
        second->body.scalar_load_count == 1 && second->body.loads == 1;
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
    // Two independent maps may share a load only when the actual handle
    // and every coordinate agree. A shared allocation alone is insufficient.
    const loom_kernel_lane_access_t x = first->body.input,
                                    y = second->body.input;
    const loom_target_workgroup_size_t a = first->workgroup_size,
                                       b = second->workgroup_size;
    const loom_target_dispatch_workgroup_count_t ga = first->workgroup_count,
                                                 gb = second->workgroup_count;
    if (x.index != LOOM_KERNEL_LANE_INDEX_UNKNOWN && x.index == y.index &&
        x.element == y.element && first->body.loads == 1 &&
        second->body.loads == 1 && first->body.scalar_load_count == 1 &&
        second->body.scalar_load_count == 1 &&
        !first->body.write_parameters[x.parameter] &&
        !second->body.write_parameters[y.parameter] &&
        first->arguments.values[x.parameter] ==
            second->arguments.values[y.parameter] &&
        a.x == b.x && a.y == b.y && a.z == b.z && ga.x == gb.x &&
        ga.y == gb.y && ga.z == gb.z && !first->body.has_collective &&
        !second->body.has_collective && !first->body.has_barrier &&
        !second->body.has_barrier) {
      out->exchange = LOOM_KERNEL_EXCHANGE_SHARED_LOAD;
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
      loom_kernel_launch_classify_pair(facts, a, b, candidate);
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
