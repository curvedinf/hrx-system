// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/kernel_fusion_policy.h"

#include <string.h>

// Checked-in deterministic provider registry. Providers are declarative
// capability descriptors; shared compiler code performs all matching and
// legality evaluation.
static const loom_kernel_fusion_provider_t kFusionProviders[] = {
    {
        .name = IREE_SVL("portable-linear-horizontal"),
        .target_family = IREE_SVL(""),
        .target_identity = IREE_SVL(""),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .priority = 10,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("portable-single-workgroup-vertical"),
        .target_family = IREE_SVL(""),
        .target_identity = IREE_SVL(""),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .priority = 10,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = false,
        .allows_guard_inactive_threads = false,
    },
    {
        .name = IREE_SVL("gfx908-wave64-dot-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-packed-dot-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-scan-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_SCAN_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-gather-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_GATHER_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-gemm-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_GEMM_CHAIN,
        .priority = 150,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-gemv-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_GEMV_CHAIN,
        .priority = 150,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-activation-residual-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_ACTIVATION_RESIDUAL_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-normalization-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_NORMALIZATION_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-quantized-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_QUANTIZED_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-shared-projection-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_SHARED_PROJECTION_CHAIN,
        .priority = 145,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-scatter-routing-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_SCATTER_ROUTING_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-recurrent-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_RECURRENT_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-collective-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_COLLECTIVE_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-row-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-row-reduction-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE,
        .priority = 140,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-mixed-row-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_MIXED_ROW_CHAIN,
        .priority = 130,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-tiled-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN,
        .priority = 120,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = true,
        .allows_guard_inactive_threads = true,
    },
    {
        .name = IREE_SVL("gfx908-wave64-vertical"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .priority = 120,
        .allows_workgroup_collectives = true,
        .allows_barriers = true,
        .allows_atomics = false,
        .allows_workgroup_size_remap = false,
        .allows_guard_inactive_threads = false,
    },
};

// Deterministic shape-class tuning table. More specific rows win; absence
// means the default allow policy subject to target resource limits.
static const loom_kernel_fusion_tuning_row_t kFusionTuningRows[] = {
    {
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_TILED,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 512,
        .max_flat_grid_workgroups = 0,
    },
    {
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
        // Large imbalanced row branches interleave very different workgroup
        // populations and regress throughput on gfx908 in measured probes.
        .min_imbalance_grid_workgroups = 512,
        .max_grid_imbalance_ratio = 2,
    },
    {
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
    },
    {
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
    },
    {
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
    },
    {
        .target_family = IREE_SVL("*"),
        .target_identity = IREE_SVL("*"),
        .kind = LOOM_KERNEL_LAUNCH_FUSION_NONE,
        .shape_class = LOOM_KERNEL_FUSION_SHAPE_UNKNOWN,
        .match = LOOM_KERNEL_FUSION_MATCH_UNKNOWN,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
    },
};

static iree_string_view_t loom_kernel_fusion_target_family(
    const loom_target_facts_t* target_facts) {
  return target_facts != NULL && target_facts->fact_type != NULL
             ? target_facts->fact_type->name
             : iree_string_view_empty();
}

static iree_string_view_t loom_kernel_fusion_target_identity(
    const loom_target_facts_t* target_facts) {
  return target_facts != NULL ? loom_target_facts_identity_name(target_facts)
                              : iree_string_view_empty();
}

static bool loom_kernel_fusion_exact_or_wildcard(iree_string_view_t selector,
                                                 iree_string_view_t value) {
  if (iree_string_view_is_empty(selector) ||
      iree_string_view_equal(selector, IREE_SV("*"))) {
    return true;
  }
  return iree_string_view_equal(selector, value);
}

uint64_t loom_kernel_fusion_pair_structural_hash(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind) {
  uint64_t hash = UINT64_C(1469598103934665603);
  const uint64_t inputs[] = {
      first ? first->structural_hash : 0,
      second ? second->structural_hash : 0,
      (uint64_t)kind,
      first ? (uint64_t)first->idiom : 0,
      second ? (uint64_t)second->idiom : 0,
      first ? (uint64_t)first->parameter_count : 0,
      second ? (uint64_t)second->parameter_count : 0,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(inputs); ++i) {
    hash ^= inputs[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

loom_kernel_fusion_match_t loom_kernel_fusion_match_bodies(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind) {
  (void)kind;
  if (first == NULL || second == NULL) {
    return LOOM_KERNEL_FUSION_MATCH_UNKNOWN;
  }
  const bool first_collective =
      first->has_collective || first->collective_ops != 0 ||
      first->idiom == LOOM_KERNEL_BODY_IDIOM_COLLECTIVE;
  const bool second_collective =
      second->has_collective || second->collective_ops != 0 ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_COLLECTIVE;
  if (first_collective && second_collective) {
    return LOOM_KERNEL_FUSION_MATCH_COLLECTIVE_CHAIN;
  }
  const bool first_contraction = first->has_matrix_operations ||
                                 first->dots != 0 || first->packed_dots != 0;
  const bool second_contraction = second->has_matrix_operations ||
                                  second->dots != 0 || second->packed_dots != 0;
  if ((first->quantization_ops != 0 || first->dequantization_ops != 0 ||
       second->quantization_ops != 0 || second->dequantization_ops != 0) &&
      (first_contraction || second_contraction)) {
    return LOOM_KERNEL_FUSION_MATCH_QUANTIZED_CHAIN;
  }
  if (first->scatters != 0 || second->scatters != 0 ||
      first->idiom == LOOM_KERNEL_BODY_IDIOM_SCATTER ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_SCATTER) {
    return LOOM_KERNEL_FUSION_MATCH_SCATTER_ROUTING_CHAIN;
  }
  if (first->has_recurrent_update || second->has_recurrent_update ||
      first->idiom == LOOM_KERNEL_BODY_IDIOM_RECURRENT ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_RECURRENT) {
    return LOOM_KERNEL_FUSION_MATCH_RECURRENT_CHAIN;
  }
  if (first->has_matrix_operations && second->has_matrix_operations) {
    return LOOM_KERNEL_FUSION_MATCH_GEMM_CHAIN;
  }
  if (first->has_matrix_operations || second->has_matrix_operations) {
    return LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN;
  }
  const bool first_dot = first->dots != 0 || first->packed_dots != 0;
  const bool second_dot = second->dots != 0 || second->packed_dots != 0;
  if (first_dot && second_dot) {
    return LOOM_KERNEL_FUSION_MATCH_GEMV_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_PACKED_DOT ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_PACKED_DOT ||
      first->packed_dots != 0 || second->packed_dots != 0) {
    return LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_DOT ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_DOT || first->dots != 0 ||
      second->dots != 0) {
    return LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_SCAN ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_SCAN) {
    return LOOM_KERNEL_FUSION_MATCH_SCAN_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_GATHER ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_GATHER) {
    return LOOM_KERNEL_FUSION_MATCH_GATHER_CHAIN;
  }
  const bool first_reduction =
      first->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION ||
      first->reductions != 0;
  const bool second_reduction =
      second->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION ||
      second->reductions != 0;
  const bool first_row =
      first->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE || first_reduction;
  const bool second_row =
      second->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE ||
      second_reduction;
  if ((first->normalizations != 0 || first->reduction_feeds_rsqrt) &&
      (second->normalizations != 0 || second->reduction_feeds_rsqrt) &&
      first_row && second_row) {
    return LOOM_KERNEL_FUSION_MATCH_NORMALIZATION_CHAIN;
  }
  if (first_reduction || second_reduction) {
    if (first_row && second_row) {
      return LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE;
    }
  }
  if ((first->activations != 0 || first->residual_adds != 0 ||
       first->idiom == LOOM_KERNEL_BODY_IDIOM_ACTIVATION) &&
      (second->activations != 0 || second->residual_adds != 0 ||
       second->idiom == LOOM_KERNEL_BODY_IDIOM_ACTIVATION || first_row ||
       second_row)) {
    return LOOM_KERNEL_FUSION_MATCH_ACTIVATION_RESIDUAL_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE &&
      second->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE) {
    return LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN;
  }
  if (first_row || second_row) {
    return LOOM_KERNEL_FUSION_MATCH_MIXED_ROW_CHAIN;
  }
  return LOOM_KERNEL_FUSION_MATCH_UNKNOWN;
}

const loom_kernel_fusion_provider_t* loom_kernel_fusion_select_provider(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_fusion_match_t match) {
  const iree_string_view_t target_family =
      loom_kernel_fusion_target_family(target_facts);
  const iree_string_view_t target_identity =
      loom_kernel_fusion_target_identity(target_facts);
  const loom_kernel_fusion_provider_t* best = NULL;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kFusionProviders); ++i) {
    const loom_kernel_fusion_provider_t* provider = &kFusionProviders[i];
    if (provider->kind != kind) {
      continue;
    }
    if (provider->match != LOOM_KERNEL_FUSION_MATCH_UNKNOWN &&
        provider->match != match) {
      continue;
    }
    if (!loom_kernel_fusion_exact_or_wildcard(provider->target_family,
                                              target_family) ||
        !loom_kernel_fusion_exact_or_wildcard(provider->target_identity,
                                              target_identity)) {
      continue;
    }
    const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
    if (provider->subgroup_size && bundle && bundle->snapshot &&
        bundle->snapshot->subgroup_size &&
        provider->subgroup_size != bundle->snapshot->subgroup_size) {
      continue;
    }
    if (best == NULL || provider->priority > best->priority) {
      best = provider;
    }
  }
  return best;
}

const loom_kernel_fusion_tuning_row_t* loom_kernel_fusion_find_tuning(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind,
    loom_kernel_fusion_shape_class_t shape_class,
    loom_kernel_fusion_match_t match) {
  const iree_string_view_t target_family =
      loom_kernel_fusion_target_family(target_facts);
  const iree_string_view_t target_identity =
      loom_kernel_fusion_target_identity(target_facts);
  const loom_kernel_fusion_tuning_row_t* best = NULL;
  uint32_t best_specificity = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kFusionTuningRows); ++i) {
    const loom_kernel_fusion_tuning_row_t* row = &kFusionTuningRows[i];
    if (!loom_kernel_fusion_exact_or_wildcard(row->target_family,
                                              target_family) ||
        !loom_kernel_fusion_exact_or_wildcard(row->target_identity,
                                              target_identity)) {
      continue;
    }
    if (row->kind != LOOM_KERNEL_LAUNCH_FUSION_NONE && row->kind != kind) {
      continue;
    }
    if (row->shape_class != LOOM_KERNEL_FUSION_SHAPE_UNKNOWN &&
        row->shape_class != shape_class) {
      continue;
    }
    if (row->match != LOOM_KERNEL_FUSION_MATCH_UNKNOWN && row->match != match) {
      continue;
    }
    uint32_t specificity = 0;
    if (!iree_string_view_is_empty(row->target_family) &&
        !iree_string_view_equal(row->target_family, IREE_SV("*"))) {
      specificity += 1;
    }
    if (!iree_string_view_is_empty(row->target_identity) &&
        !iree_string_view_equal(row->target_identity, IREE_SV("*"))) {
      specificity += 2;
    }
    if (row->kind != LOOM_KERNEL_LAUNCH_FUSION_NONE) {
      specificity += 4;
    }
    if (row->shape_class != LOOM_KERNEL_FUSION_SHAPE_UNKNOWN) {
      specificity += 8;
    }
    if (row->match != LOOM_KERNEL_FUSION_MATCH_UNKNOWN) {
      specificity += 16;
    }
    if (best == NULL || specificity > best_specificity) {
      best = row;
      best_specificity = specificity;
    }
  }
  return best;
}

static uint64_t loom_kernel_fusion_grid_workgroups(const uint32_t grid[3]) {
  return (uint64_t)grid[0] * grid[1] * grid[2];
}

static uint64_t loom_kernel_fusion_size_threads(const uint32_t size[3]) {
  return (uint64_t)size[0] * size[1] * size[2];
}

bool loom_kernel_fusion_select_host_size(const uint32_t first[3],
                                         const uint32_t second[3],
                                         uint32_t out_host[3]) {
  const uint64_t first_threads = loom_kernel_fusion_size_threads(first);
  const uint64_t second_threads = loom_kernel_fusion_size_threads(second);
  if (first_threads == second_threads) {
    memcpy(out_host, first, 3 * sizeof(*out_host));
    return true;
  }
  if (first[0] >= second[0] && first[1] >= second[1] && first[2] >= second[2]) {
    memcpy(out_host, first, 3 * sizeof(*out_host));
    return true;
  }
  if (second[0] >= first[0] && second[1] >= first[1] && second[2] >= first[2]) {
    memcpy(out_host, second, 3 * sizeof(*out_host));
    return true;
  }
  return false;
}

uint64_t loom_kernel_fusion_plan_pairs(loom_kernel_fusion_edge_t* edges,
                                       iree_host_size_t count) {
  // Bit d records a consumed endpoint d launches before the current site.
  // Once an endpoint leaves the window, no later edge can refer to it.
  // Crossing and nested edges are safe: ordering by second site can only
  // reverse a first endpoint with launches it was proven to commute with.
  // Bias reachable savings by one to distinguish the empty plan from an
  // unreachable mask. Site and cost fields are both at most 32 bits.
  enum { kStates = LOOM_KERNEL_FUSION_PLAN_STATES };
  static_assert(kStates <= 128, "predecessor and selection must fit in a byte");
  uint64_t scores[kStates] = {1};
  uint32_t previous_site = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_kernel_fusion_edge_t* edge = &edges[i];
    const uint32_t distance = edge->second_site - edge->first_site;
    IREE_ASSERT_LT(edge->first_site, edge->second_site);
    IREE_ASSERT_LE(distance, LOOM_KERNEL_LAUNCH_MAX_DISTANCE);
    IREE_ASSERT_LE(previous_site, edge->second_site);
    const uint32_t shift = iree_min(edge->second_site - previous_site,
                                    LOOM_KERNEL_LAUNCH_MAX_DISTANCE + 1);
    previous_site = edge->second_site;
    const uint32_t endpoints = 1u | (1u << distance);
    uint64_t next[kStates] = {0};
    for (uint32_t mask = 0; mask < kStates; ++mask) {
      if (!scores[mask]) {
        continue;
      }
      const uint32_t kept = (mask << shift) & (kStates - 1);
      // Keep the earlier alternative on equal gain, including when a
      // competing edge ends at the same site.
      if (scores[mask] >= next[kept]) {
        next[kept] = scores[mask];
        edge->predecessor[kept] = (uint8_t)(mask << 1);
      }
      if (!edge->expected_savings_ns || (kept & endpoints)) {
        continue;
      }
      const uint32_t taken = kept | endpoints;
      const uint64_t gain = scores[mask] + edge->expected_savings_ns;
      if (gain > next[taken]) {
        next[taken] = gain;
        edge->predecessor[taken] = (uint8_t)((mask << 1) | 1);
      }
    }
    memcpy(scores, next, sizeof(scores));
  }
  uint32_t best = 0;
  for (uint32_t mask = 1; mask < kStates; ++mask) {
    if (scores[mask] > scores[best]) {
      best = mask;
    }
  }
  const uint64_t savings = scores[best] - 1;
  for (iree_host_size_t i = count; i > 0; --i) {
    loom_kernel_fusion_edge_t* edge = &edges[i - 1];
    const uint8_t path = edge->predecessor[best];
    edge->selected = (path & 1) != 0;
    best = path >> 1;
  }
  return savings;
}

static uint16_t loom_kernel_fusion_estimated_register_pressure(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second) {
  const uint64_t operations =
      (uint64_t)first->operation_count + second->operation_count;
  const uint64_t weighted =
      operations + (uint64_t)(first->activations + second->activations) * 4u +
      (uint64_t)(first->packed_dots + second->packed_dots) * 8u +
      (uint64_t)(first->has_matrix_operations + second->has_matrix_operations) *
          16u +
      (uint64_t)(first->has_vector_memory || second->has_vector_memory) * 8u;
  return (uint16_t)iree_min(255u, weighted);
}

static uint8_t loom_kernel_fusion_occupancy_tier(uint64_t threads,
                                                 uint64_t storage_bytes,
                                                 uint64_t capacity) {
  uint8_t tier = threads > 256 ? 1u : 0u;
  if (capacity != 0 && storage_bytes != 0) {
    if (storage_bytes > capacity / 2) {
      tier = (uint8_t)iree_max(tier, 2u);
    } else if (storage_bytes > capacity / 4) {
      tier = (uint8_t)iree_max(tier, 1u);
    }
  }
  return tier;
}

static uint64_t loom_kernel_fusion_endpoint_bytes(
    const loom_kernel_body_summary_t* summary, bool store) {
  uint64_t bytes = 0;
  for (uint16_t i = 0; i < summary->memory_endpoint_count; ++i) {
    if (summary->memory_endpoints[i].store == store) {
      const uint64_t value = summary->memory_endpoints[i].byte_count;
      if (bytes <= UINT64_MAX - value) {
        bytes += value;
      }
    }
  }
  return bytes;
}

static void loom_kernel_fusion_build_cost(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_exchange_t exchange,
    const uint32_t first_grid[3], const uint32_t second_grid[3],
    const uint32_t host_size[3], const loom_target_snapshot_t* snapshot,
    int64_t calibrated_gain, loom_kernel_fusion_cost_breakdown_t* out_cost) {
  const int64_t launch = 1200;
  const uint64_t first_workgroups =
      loom_kernel_fusion_grid_workgroups(first_grid);
  const uint64_t second_workgroups =
      loom_kernel_fusion_grid_workgroups(second_grid);
  const uint64_t larger = iree_max(first_workgroups, second_workgroups);
  const uint64_t smaller = iree_min(first_workgroups, second_workgroups);
  const uint64_t host_threads =
      (uint64_t)host_size[0] * host_size[1] * host_size[2];
  const uint64_t instruction_work =
      (uint64_t)first->operation_count + second->operation_count +
      (uint64_t)(first->activations + second->activations) * 2u +
      (uint64_t)(first->packed_dots + second->packed_dots) * 4u +
      (uint64_t)(first->has_matrix_operations + second->has_matrix_operations) *
          16u;
  const uint16_t register_pressure =
      loom_kernel_fusion_estimated_register_pressure(first, second);
  const uint64_t capacity =
      snapshot ? snapshot->max_workgroup_storage_bytes : 0;
  const uint64_t storage =
      first->workgroup_storage_bytes + second->workgroup_storage_bytes;
  const uint8_t tier_before = loom_kernel_fusion_occupancy_tier(
      (uint64_t)host_size[0] * host_size[1] * host_size[2],
      iree_max(first->workgroup_storage_bytes, second->workgroup_storage_bytes),
      capacity);
  const uint8_t tier_after =
      loom_kernel_fusion_occupancy_tier(host_threads, storage, capacity);
  uint64_t saved_bytes = 0;
  if (exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD) {
    saved_bytes = iree_min(loom_kernel_fusion_endpoint_bytes(first, false),
                           loom_kernel_fusion_endpoint_bytes(second, false));
  } else if (exchange == LOOM_KERNEL_EXCHANGE_REGISTER ||
             exchange == LOOM_KERNEL_EXCHANGE_VECTOR_REGISTER) {
    saved_bytes = iree_min(loom_kernel_fusion_endpoint_bytes(first, true),
                           loom_kernel_fusion_endpoint_bytes(second, false));
  } else if (exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST ||
             exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST) {
    saved_bytes = loom_kernel_fusion_endpoint_bytes(first, true);
  }
  int64_t synchronization = 0;
  if (first->has_barrier) {
    synchronization -= 250;
  }
  if (second->has_barrier) {
    synchronization -= 250;
  }
  if (first->has_collective) {
    synchronization -= 120;
  }
  if (second->has_collective) {
    synchronization -= 120;
  }
  switch (exchange) {
    case LOOM_KERNEL_EXCHANGE_MEMORY:
      if (kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL) {
        synchronization -= 300;
      }
      break;
    case LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST:
      synchronization -= 80;
      break;
    case LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST:
      synchronization -= 220;
      break;
    default:
      break;
  }
  int64_t imbalance = 0;
  if (kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL && larger != smaller &&
      larger + smaller != 0) {
    imbalance =
        -((int64_t)(larger - smaller) * 100) / (int64_t)(larger + smaller);
  }
  out_cost->launch_overhead_saved_ns = launch;
  out_cost->instruction_delta_ns = -((int64_t)instruction_work / 8);
  out_cost->register_pressure_penalty_ns = -((int64_t)register_pressure / 32);
  out_cost->occupancy_penalty_ns = (int64_t)(tier_before - tier_after) * 250;
  out_cost->memory_delta_ns = (int64_t)(saved_bytes / 16);
  // A proven specialized exchange removes an address computation and a
  // dependent memory operation even when the transferred payload is small.
  // Price that fixed saving explicitly so the planner prefers it over an
  // otherwise equal plain-memory horizontal pair.
  if (exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD) {
    out_cost->memory_delta_ns += 500;
  } else if (exchange == LOOM_KERNEL_EXCHANGE_REGISTER ||
             exchange == LOOM_KERNEL_EXCHANGE_VECTOR_REGISTER) {
    out_cost->memory_delta_ns += 700;
  } else if (exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST) {
    out_cost->memory_delta_ns += 250;
  } else if (exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST) {
    out_cost->memory_delta_ns += 150;
  }
  out_cost->synchronization_penalty_ns = synchronization;
  out_cost->imbalance_penalty_ns = imbalance;
  out_cost->calibration_adjustment_ns = calibrated_gain - launch;
  out_cost->estimated_register_pressure = register_pressure;
  out_cost->occupancy_tier_before = tier_before;
  out_cost->occupancy_tier_after = tier_after;
  out_cost->total_ns =
      out_cost->launch_overhead_saved_ns + out_cost->instruction_delta_ns +
      out_cost->register_pressure_penalty_ns + out_cost->occupancy_penalty_ns +
      out_cost->memory_delta_ns + out_cost->synchronization_penalty_ns +
      out_cost->imbalance_penalty_ns + out_cost->calibration_adjustment_ns;
}

iree_status_t loom_kernel_fusion_policy_decide_with_exchange(
    const loom_target_facts_t* target_facts,
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind, const uint32_t first_grid[3],
    const uint32_t second_grid[3], const uint32_t first_size[3],
    const uint32_t second_size[3], loom_kernel_fusion_shape_class_t shape_class,
    bool has_guard, bool guard_has_sync, loom_kernel_exchange_t exchange,
    loom_kernel_fusion_decision_t* out_decision) {
  IREE_ASSERT_ARGUMENT(first);
  IREE_ASSERT_ARGUMENT(second);
  IREE_ASSERT_ARGUMENT(first_grid);
  IREE_ASSERT_ARGUMENT(second_grid);
  IREE_ASSERT_ARGUMENT(first_size);
  IREE_ASSERT_ARGUMENT(second_size);
  IREE_ASSERT_ARGUMENT(out_decision);
  *out_decision = (loom_kernel_fusion_decision_t){
      .allowed = false,
      .reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE,
      .match = loom_kernel_fusion_match_bodies(first, second, kind),
      .structural_hash =
          loom_kernel_fusion_pair_structural_hash(first, second, kind),
      .shape_class = shape_class,
      .launches_saved = 0,
  };

  const loom_kernel_fusion_provider_t* provider =
      loom_kernel_fusion_select_provider(target_facts, kind,
                                         out_decision->match);
  if (provider == NULL) {
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_PROVIDER;
    return iree_ok_status();
  }
  out_decision->provider = provider;

  if ((first->has_collective || second->has_collective) &&
      !provider->allows_workgroup_collectives) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH;
    return iree_ok_status();
  }
  if ((first->has_atomic || second->has_atomic) && !provider->allows_atomics) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH;
    return iree_ok_status();
  }
  if ((first->has_barrier || second->has_barrier) &&
      !provider->allows_barriers) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT;
    return iree_ok_status();
  }
  const bool size_remap = first_size[0] != second_size[0] ||
                          first_size[1] != second_size[1] ||
                          first_size[2] != second_size[2];
  if (size_remap && !provider->allows_workgroup_size_remap) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH;
    return iree_ok_status();
  }
  if (has_guard &&
      (!provider->allows_guard_inactive_threads || guard_has_sync)) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT;
    return iree_ok_status();
  }

  uint32_t host_size[3] = {1, 1, 1};
  if (!loom_kernel_fusion_select_host_size(first_size, second_size,
                                           host_size)) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH;
    return iree_ok_status();
  }
  const uint64_t host_threads =
      (uint64_t)host_size[0] * host_size[1] * host_size[2];

  const loom_kernel_fusion_tuning_row_t* tuning =
      loom_kernel_fusion_find_tuning(target_facts, kind, shape_class,
                                     out_decision->match);
  if (tuning != NULL && !tuning->allow) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
    return iree_ok_status();
  }
  if (provider->max_flat_workgroup_size != 0 &&
      host_threads > provider->max_flat_workgroup_size) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
    return iree_ok_status();
  }
  if (tuning != NULL && tuning->max_flat_workgroup_size != 0 &&
      host_threads > tuning->max_flat_workgroup_size) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
    return iree_ok_status();
  }

  const uint64_t first_workgroups =
      loom_kernel_fusion_grid_workgroups(first_grid);
  const uint64_t second_workgroups =
      loom_kernel_fusion_grid_workgroups(second_grid);
  const uint64_t fused_grid_x = kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL
                                    ? first_workgroups + second_workgroups
                                    : first_grid[0];
  if (provider->max_flat_grid_workgroups != 0 &&
      first_workgroups + second_workgroups >
          provider->max_flat_grid_workgroups) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
    return iree_ok_status();
  }
  if (tuning != NULL && tuning->max_flat_grid_workgroups != 0 &&
      first_workgroups + second_workgroups > tuning->max_flat_grid_workgroups) {
    out_decision->provider = NULL;
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
    return iree_ok_status();
  }
  if (kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL && tuning != NULL &&
      tuning->max_grid_imbalance_ratio != 0 &&
      first_workgroups + second_workgroups >=
          tuning->min_imbalance_grid_workgroups) {
    const uint64_t smaller = first_workgroups < second_workgroups
                                 ? first_workgroups
                                 : second_workgroups;
    const uint64_t larger = first_workgroups < second_workgroups
                                ? second_workgroups
                                : first_workgroups;
    if (smaller != 0 &&
        larger > smaller * (uint64_t)tuning->max_grid_imbalance_ratio) {
      out_decision->provider = NULL;
      out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
      return iree_ok_status();
    }
  }

  const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
  const loom_target_snapshot_t* snapshot =
      bundle != NULL ? bundle->snapshot : NULL;
  if (snapshot != NULL) {
    const loom_target_workgroup_size_t max_size = snapshot->max_workgroup_size;
    const uint32_t limit_x = max_size.x != 0 ? (uint32_t)max_size.x : 0;
    const uint32_t limit_y = max_size.y != 0 ? (uint32_t)max_size.y : 0;
    const uint32_t limit_z = max_size.z != 0 ? (uint32_t)max_size.z : 0;
    if ((limit_x != 0 && host_size[0] > limit_x) ||
        (limit_y != 0 && host_size[1] > limit_y) ||
        (limit_z != 0 && host_size[2] > limit_z) ||
        (snapshot->max_flat_workgroup_size != 0 &&
         host_threads > snapshot->max_flat_workgroup_size)) {
      out_decision->provider = NULL;
      out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
      return iree_ok_status();
    }
    const loom_target_workgroup_count_limit_t max_count =
        snapshot->max_workgroup_count;
    if ((max_count.x != 0 && fused_grid_x > max_count.x) ||
        (max_count.y != 0 &&
         (kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL ? 1u : first_grid[1]) >
             max_count.y) ||
        (max_count.z != 0 &&
         (kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL ? 1u : first_grid[2]) >
             max_count.z)) {
      out_decision->provider = NULL;
      out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
      return iree_ok_status();
    }
    if (first->has_dynamic_workgroup_storage ||
        second->has_dynamic_workgroup_storage ||
        first->workgroup_storage_bytes >
            UINT64_MAX - second->workgroup_storage_bytes) {
      out_decision->provider = NULL;
      out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
      return iree_ok_status();
    }
    const uint64_t storage_bytes =
        first->workgroup_storage_bytes + second->workgroup_storage_bytes;
    // Compare the LDS-limited resident workgroups before and after
    // fusion. Gate a transition to a single resident workgroup even if
    // both allocations fit the target's absolute capacity.
    const uint64_t capacity = snapshot->max_workgroup_storage_bytes;
    const uint64_t larger = iree_max(first->workgroup_storage_bytes,
                                     second->workgroup_storage_bytes);
    if (capacity && (storage_bytes > capacity ||
                     (provider->subgroup_size && larger <= capacity / 2 &&
                      storage_bytes > capacity / 2))) {
      out_decision->provider = NULL;
      out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF;
      return iree_ok_status();
    }
  }

  // The unfused schedule has zero incremental cost. These are estimates,
  // never legality proofs. The gfx908 bands use per-occurrence deltas from
  // 132 matched decode rank-steps (tools/mi100/dispatch_delta.py). Round
  // down toward zero and retain the baseline for multi-wave barrier losses.
  int64_t gain = 1000;
  if (provider->subgroup_size == 64) {
    if (kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL) {
      gain = host_threads <= 64 ? 900 : -1100;
    } else if (host_threads == 256 &&
               (out_decision->match ==
                    LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE ||
                out_decision->match ==
                    LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN ||
                out_decision->match == LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN)) {
      const uint64_t groups = first_workgroups + second_workgroups;
      gain = groups <= 32     ? 7400
             : groups <= 160  ? 5600
             : groups >= 1024 ? 100
                              : 1000;
      // At saturation, asymmetric reduction branches can cost more than
      // the launch they replace. The 3:2 and 2:1 grids lost time over 104
      // gfx908 rank submissions, including a competing 3:2 edge that only
      // becomes profitable to the planner after excluding the 2:1 pairs.
      // A 2:1 split at 288 groups still benefited. Compare against half
      // the smaller grid, rounded up, without multiplying either count.
      const uint64_t larger = iree_max(first_workgroups, second_workgroups);
      const uint64_t smaller = iree_min(first_workgroups, second_workgroups);
      if (groups >= 1024 && larger - smaller >= smaller - smaller / 2) {
        gain = 0;
      }
    }
  }
  // Portable priors for coordinate remapping and inactive work-items.
  if (size_remap) {
    gain -= 150;
  }
  if (has_guard) {
    gain -= 100;
  }
  if (out_decision->match == LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN) {
    gain -= 50;
  }
  const loom_target_bundle_t* cost_bundle =
      loom_target_facts_bundle(target_facts);
  loom_kernel_fusion_build_cost(
      first, second, kind, exchange, first_grid, second_grid, host_size,
      cost_bundle ? cost_bundle->snapshot : NULL, gain, &out_decision->cost);
  const int64_t total = out_decision->cost.total_ns;
  if (total <= 0) {
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE;
    out_decision->cost.total_ns = total;
    return iree_ok_status();
  }
  out_decision->allowed = true;
  out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE;
  out_decision->launches_saved = 1;
  out_decision->expected_savings_ns =
      total > UINT32_MAX ? UINT32_MAX : (uint32_t)total;
  out_decision->cost.total_ns = total;
  return iree_ok_status();
}

iree_status_t loom_kernel_fusion_policy_decide(
    const loom_target_facts_t* target_facts,
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind, const uint32_t first_grid[3],
    const uint32_t second_grid[3], const uint32_t first_size[3],
    const uint32_t second_size[3], loom_kernel_fusion_shape_class_t shape_class,
    bool has_guard, bool guard_has_sync,
    loom_kernel_fusion_decision_t* out_decision) {
  return loom_kernel_fusion_policy_decide_with_exchange(
      target_facts, first, second, kind, first_grid, second_grid, first_size,
      second_size, shape_class, has_guard, guard_has_sync,
      LOOM_KERNEL_EXCHANGE_MEMORY, out_decision);
}

void loom_kernel_fusion_policy_refine_exchange(
    loom_kernel_fusion_decision_t* decision,
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    const loom_target_facts_t* target_facts, loom_kernel_exchange_t exchange,
    const uint32_t first_grid[3], const uint32_t second_grid[3],
    const uint32_t host_size[3]) {
  if (decision == NULL || exchange == LOOM_KERNEL_EXCHANGE_MEMORY) {
    return;
  }
  const int64_t calibrated_gain = decision->cost.launch_overhead_saved_ns +
                                  decision->cost.calibration_adjustment_ns;
  const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
  loom_kernel_fusion_build_cost(
      first, second, LOOM_KERNEL_LAUNCH_FUSION_VERTICAL, exchange, first_grid,
      second_grid, host_size, bundle ? bundle->snapshot : NULL,
      calibrated_gain, &decision->cost);
  decision->expected_savings_ns =
      decision->cost.total_ns <= 0 ? 0
                                   : (decision->cost.total_ns > UINT32_MAX
                                          ? UINT32_MAX
                                          : (uint32_t)decision->cost.total_ns);
}

iree_string_view_t loom_kernel_fusion_kind_name(
    loom_kernel_launch_fusion_kind_t kind) {
  switch (kind) {
    case LOOM_KERNEL_LAUNCH_FUSION_VERTICAL:
      return IREE_SV("vertical");
    case LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL:
      return IREE_SV("horizontal");
    default:
      return IREE_SV("none");
  }
}

iree_string_view_t loom_kernel_fusion_reason_name(
    loom_kernel_launch_fusion_reason_t reason) {
  switch (reason) {
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_UNAVAILABLE:
      return IREE_SV("body-unavailable");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_NOT_SINGLE_BLOCK:
      return IREE_SV("body-not-single-block");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH:
      return IREE_SV("geometry-mismatch");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_OPAQUE_MEMORY:
      return IREE_SV("opaque-memory");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_UNSUPPORTED_EFFECT:
      return IREE_SV("unsupported-effect");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_DEPENDENCY:
      return IREE_SV("no-dependency");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_ALIAS_CONFLICT:
      return IREE_SV("alias-conflict");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_DIFFERENT_CALLEE:
      return IREE_SV("different-callee");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_REPLACEMENT_LIMIT:
      return IREE_SV("replacement-limit");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_PROVIDER:
      return IREE_SV("no-provider");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH:
      return IREE_SV("domain-mismatch");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT:
      return IREE_SV("barrier-conflict");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF:
      return IREE_SV("occupancy-cliff");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_VERIFICATION_FAILED:
      return IREE_SV("verification-failed");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE:
      return IREE_SV("unprofitable");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_OVERLAP:
      return IREE_SV("overlap");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_DISABLED:
      return IREE_SV("disabled");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_ANALYSIS_ONLY:
      return IREE_SV("analysis-only");
    case LOOM_KERNEL_LAUNCH_FUSION_REASON_FALLBACK:
      return IREE_SV("fallback");
    default:
      return IREE_SV("none");
  }
}

iree_string_view_t loom_kernel_fusion_idiom_name(
    loom_kernel_body_idiom_t idiom) {
  switch (idiom) {
    case LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE:
      return IREE_SV("row-elementwise");
    case LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION:
      return IREE_SV("row-reduction");
    case LOOM_KERNEL_BODY_IDIOM_DOT:
      return IREE_SV("dot");
    case LOOM_KERNEL_BODY_IDIOM_PACKED_DOT:
      return IREE_SV("packed-dot");
    case LOOM_KERNEL_BODY_IDIOM_SCAN:
      return IREE_SV("scan");
    case LOOM_KERNEL_BODY_IDIOM_GATHER:
      return IREE_SV("gather");
    case LOOM_KERNEL_BODY_IDIOM_SCATTER:
      return IREE_SV("scatter");
    case LOOM_KERNEL_BODY_IDIOM_ACTIVATION:
      return IREE_SV("activation");
    case LOOM_KERNEL_BODY_IDIOM_NORMALIZATION:
      return IREE_SV("normalization");
    case LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION:
      return IREE_SV("quantized-contraction");
    case LOOM_KERNEL_BODY_IDIOM_RECURRENT:
      return IREE_SV("recurrent");
    case LOOM_KERNEL_BODY_IDIOM_COLLECTIVE:
      return IREE_SV("collective");
    case LOOM_KERNEL_BODY_IDIOM_REDUCTION_RSQRT:
      return IREE_SV("reduction-rsqrt");
    case LOOM_KERNEL_BODY_IDIOM_EXP_REDUCTION:
      return IREE_SV("exp-reduction");
    case LOOM_KERNEL_BODY_IDIOM_TILED_MATRIX:
      return IREE_SV("tiled-matrix");
    default:
      return IREE_SV("unknown");
  }
}

iree_string_view_t loom_kernel_fusion_match_name(
    loom_kernel_fusion_match_t match) {
  switch (match) {
    case LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN:
      return IREE_SV("row-elementwise-chain");
    case LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE:
      return IREE_SV("row-reduction-epilogue");
    case LOOM_KERNEL_FUSION_MATCH_MIXED_ROW_CHAIN:
      return IREE_SV("mixed-row-chain");
    case LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN:
      return IREE_SV("dot-chain");
    case LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN:
      return IREE_SV("packed-dot-chain");
    case LOOM_KERNEL_FUSION_MATCH_SCAN_CHAIN:
      return IREE_SV("scan-chain");
    case LOOM_KERNEL_FUSION_MATCH_GATHER_CHAIN:
      return IREE_SV("gather-chain");
    case LOOM_KERNEL_FUSION_MATCH_ACTIVATION_RESIDUAL_CHAIN:
      return IREE_SV("activation-residual-chain");
    case LOOM_KERNEL_FUSION_MATCH_NORMALIZATION_CHAIN:
      return IREE_SV("normalization-chain");
    case LOOM_KERNEL_FUSION_MATCH_QUANTIZED_CHAIN:
      return IREE_SV("quantized-chain");
    case LOOM_KERNEL_FUSION_MATCH_SHARED_PROJECTION_CHAIN:
      return IREE_SV("shared-projection-chain");
    case LOOM_KERNEL_FUSION_MATCH_SCATTER_ROUTING_CHAIN:
      return IREE_SV("scatter-routing-chain");
    case LOOM_KERNEL_FUSION_MATCH_RECURRENT_CHAIN:
      return IREE_SV("recurrent-chain");
    case LOOM_KERNEL_FUSION_MATCH_COLLECTIVE_CHAIN:
      return IREE_SV("collective-chain");
    case LOOM_KERNEL_FUSION_MATCH_GEMM_CHAIN:
      return IREE_SV("gemm-chain");
    case LOOM_KERNEL_FUSION_MATCH_GEMV_CHAIN:
      return IREE_SV("gemv-chain");
    case LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN:
      return IREE_SV("tiled-chain");
    default:
      return IREE_SV("unknown");
  }
}

iree_string_view_t loom_kernel_fusion_shape_class_name(
    loom_kernel_fusion_shape_class_t shape_class) {
  switch (shape_class) {
    case LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP:
      return IREE_SV("single-workgroup");
    case LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL:
      return IREE_SV("row-small");
    case LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE:
      return IREE_SV("row-large");
    case LOOM_KERNEL_FUSION_SHAPE_TILED:
      return IREE_SV("tiled");
    default:
      return IREE_SV("unknown");
  }
}

// Derives geometry, guard and shape facts from both validated endpoints.
iree_status_t loom_kernel_fusion_evaluate(
    const loom_target_facts_t* target_facts,
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    loom_kernel_launch_fusion_candidate_t* candidate,
    loom_kernel_fusion_decision_t* decision) {
  const loom_target_dispatch_workgroup_count_t a = first->workgroup_count,
                                               b = second->workgroup_count;
  const loom_target_workgroup_size_t sa = first->workgroup_size,
                                     sb = second->workgroup_size;
  const uint32_t grid_a[3] = {a.x, a.y, a.z}, grid_b[3] = {b.x, b.y, b.z};
  const uint32_t size_a[3] = {sa.x, sa.y, sa.z}, size_b[3] = {sb.x, sb.y, sb.z};
  const uint64_t ga = loom_kernel_fusion_grid_workgroups(grid_a);
  const uint64_t gb = loom_kernel_fusion_grid_workgroups(grid_b);
  const uint64_t na = loom_kernel_fusion_size_threads(size_a);
  const uint64_t nb = loom_kernel_fusion_size_threads(size_b);
  const loom_kernel_fusion_shape_class_t shape =
      first->body.has_matrix_operations || second->body.has_matrix_operations
          ? LOOM_KERNEL_FUSION_SHAPE_TILED
          : (ga == 1 && gb == 1
                 ? LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP
                 : (ga <= 64 && gb <= 64 ? LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL
                                         : LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE));
  if (!candidate->legal) {
    *decision = (loom_kernel_fusion_decision_t){
        .shape_class = shape,
        .match = loom_kernel_fusion_match_bodies(&first->body, &second->body,
                                                 candidate->kind),
        .structural_hash = loom_kernel_fusion_pair_structural_hash(
            &first->body, &second->body, candidate->kind),
        .reason = candidate->reason};
    return iree_ok_status();
  }
  const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
  if (candidate->scope == LOOM_KERNEL_DEPENDENCY_WORKGROUP && bundle &&
      bundle->snapshot && bundle->snapshot->subgroup_size >= na) {
    candidate->scope = LOOM_KERNEL_DEPENDENCY_SUBGROUP;
  }
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_policy_decide_with_exchange(
      target_facts, &first->body, &second->body, candidate->kind, grid_a,
      grid_b, size_a, size_b, shape, na != nb, false, candidate->exchange,
      decision));
  // Only promote a proven broadcast on the concrete wave64 target. The
  // single-wave path requires all lanes active. Wider launches publish to
  // disjoint slots in bounded workgroup storage before the uniform read.
  if (candidate->broadcasts_first && bundle && bundle->snapshot &&
      decision->provider && decision->provider->subgroup_size == 64 &&
      bundle->snapshot->subgroup_size == 64) {
    if (na == 64) {
      candidate->exchange = LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST;
    } else if (na > 64 && na <= 256 &&
               !first->body.has_dynamic_workgroup_storage &&
               !second->body.has_dynamic_workgroup_storage &&
               !first->body.workgroup_storage_bytes &&
               !second->body.workgroup_storage_bytes &&
               bundle->snapshot->max_workgroup_storage_bytes >= na * 4) {
      candidate->exchange = LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST;
    }
    loom_kernel_fusion_policy_refine_exchange(
        decision, &first->body, &second->body, target_facts,
        candidate->exchange, grid_a, grid_b, size_a);
  }
  // A specialized exchange may replace a costly memory barrier estimate,
  // never a legality or resource veto.
  if (candidate->exchange != LOOM_KERNEL_EXCHANGE_MEMORY &&
      (decision->allowed ||
       decision->reason == LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE)) {
    decision->allowed = true;
    decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE;
    decision->launches_saved = 1;
    if (decision->cost.total_ns <= 0) {
      // Keep a positive launch-saving estimate for a proven specialized
      // exchange even when the generic model cannot price its bytes.
      const int64_t prior_total = decision->cost.total_ns;
      decision->cost.total_ns = 1;
      decision->cost.memory_delta_ns += 1 - prior_total;
      decision->expected_savings_ns = 1;
    } else {
      decision->expected_savings_ns = (uint32_t)iree_min(
          (uint64_t)decision->cost.total_ns, (uint64_t)UINT32_MAX);
    }
  }
  if (!decision->allowed) {
    candidate->legal = false;
    candidate->reason = decision->reason;
  }
  return iree_ok_status();
}
