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
        // A contraction pair co-schedules like a row-elementwise pair: the
        // same bodies in one launch, each in its own workgroup.
        .name = IREE_SVL("gfx908-wave64-contraction-horizontal"),
        .target_family = IREE_SVL("amdgpu"),
        .target_identity = IREE_SVL("gfx908"),
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        .match = LOOM_KERNEL_FUSION_MATCH_LOOP_CONTRACTION_CHAIN,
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
        .match = LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE,
        .allow = true,
        .max_flat_workgroup_size = 0,
        .max_flat_grid_workgroups = 0,
        // Measured prefill reduction epilogues with multi-dimensional source
        // grids regressed when their branches were flattened into one grid.
        // One-dimensional reduction pairs, including the decode Q8 GEMV chain,
        // remain eligible.
        .min_imbalance_grid_workgroups = 512,
        .max_grid_imbalance_ratio = 2,
        .reject_multidimensional_grid = true,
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

// Priors shared by every model: coordinate remapping, inactive-workitem
// guards and tiled chains each add a fixed overhead to the fused kernel.
#define LOOM_FUSION_COST_PRIORS \
  .remap_ns = 150, .guard_ns = 100, .tiling_ns = 50

// One execution-time cost model row. A zero subgroup size, NONE kind, zero
// host thread count or UNKNOWN match matches any value of that field.
typedef struct loom_kernel_fusion_cost_row_t {
  uint32_t subgroup_size;
  loom_kernel_launch_fusion_kind_t kind;
  uint32_t host_threads;
  loom_kernel_fusion_match_t match;
  loom_kernel_fusion_cost_model_t model;
} loom_kernel_fusion_cost_row_t;

// Reduction-epilogue bands at 256 host threads on a wave64 target. At
// saturation, asymmetric reduction branches can cost more than the launch
// they replace: the 3:2 and 2:1 grids lost time over 104 gfx908 rank
// submissions, including a competing 3:2 edge that only became profitable to
// the planner after excluding the 2:1 pairs. A 2:1 split at 288 groups still
// benefited, so the imbalance loss starts at 1024 combined groups.
#define LOOM_FUSION_REDUCTION_COST_ROW(match_)                              \
  {                                                                        \
    .subgroup_size = 64,                                                   \
    .kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,                          \
    .host_threads = 256,                                                   \
    .match = match_,                                                       \
    .model = {                                                             \
        .launch_ns = 7400,                                                 \
        .bands = {{32, 7400}, {160, 5600}, {1023, 1000}, {UINT64_MAX, 100}}, \
        .band_count = 4,                                                   \
        .imbalance_groups = 1024,                                          \
        LOOM_FUSION_COST_PRIORS,                                           \
    },                                                                     \
  }

// Execution-time cost model rows. More specific rows win and the first row is
// the default for un-tuned classes. The gfx908 values are per-occurrence
// deltas from 132 matched decode rank-steps (tools/mi100/dispatch_delta.py).
static const loom_kernel_fusion_cost_row_t kFusionCostRows[] = {
    {
        // One launch overhead, independent of the grid.
        .model = {.launch_ns = 1000, LOOM_FUSION_COST_PRIORS},
    },
    {
        // A vertical product at one wave per workgroup saves most of a
        // launch; a workgroup spanning several waves loses more to barrier
        // serialization than the launch it removes.
        .subgroup_size = 64,
        .kind = LOOM_KERNEL_LAUNCH_FUSION_VERTICAL,
        .model = {
            .launch_ns = 900,
            .multi_wave_loss_ns = 2000,
            LOOM_FUSION_COST_PRIORS,
        },
    },
    LOOM_FUSION_REDUCTION_COST_ROW(
        LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE),
    LOOM_FUSION_REDUCTION_COST_ROW(LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN),
    LOOM_FUSION_REDUCTION_COST_ROW(LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN),
};

const loom_kernel_fusion_cost_model_t* loom_kernel_fusion_find_cost_model(
    uint32_t subgroup_size, loom_kernel_launch_fusion_kind_t kind,
    uint32_t host_threads, loom_kernel_fusion_match_t match) {
  const loom_kernel_fusion_cost_model_t* best = &kFusionCostRows[0].model;
  uint32_t best_score = 0;
  for (iree_host_size_t i = 1; i < IREE_ARRAYSIZE(kFusionCostRows); ++i) {
    const loom_kernel_fusion_cost_row_t* row = &kFusionCostRows[i];
    if ((row->subgroup_size != 0 && row->subgroup_size != subgroup_size) ||
        (row->kind != LOOM_KERNEL_LAUNCH_FUSION_NONE && row->kind != kind) ||
        (row->host_threads != 0 && row->host_threads != host_threads) ||
        (row->match != LOOM_KERNEL_FUSION_MATCH_UNKNOWN &&
         row->match != match)) {
      continue;
    }
    const uint32_t score =
        (row->subgroup_size != 0) +
        (row->kind != LOOM_KERNEL_LAUNCH_FUSION_NONE) +
        (row->host_threads != 0) +
        (row->match != LOOM_KERNEL_FUSION_MATCH_UNKNOWN);
    if (score > best_score) {
      best = &row->model;
      best_score = score;
    }
  }
  return best;
}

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

// The idioms whose bodies work one row or lane at a time without a
// reduction: they pair with one another as a row-elementwise chain.
static bool loom_kernel_fusion_is_row_class(loom_kernel_body_idiom_t idiom) {
  return idiom == LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE ||
         idiom == LOOM_KERNEL_BODY_IDIOM_RECURRENT ||
         idiom == LOOM_KERNEL_BODY_IDIOM_DEQUANTIZATION ||
         idiom == LOOM_KERNEL_BODY_IDIOM_QUANTIZATION ||
         idiom == LOOM_KERNEL_BODY_IDIOM_ROUTING ||
         idiom == LOOM_KERNEL_BODY_IDIOM_TOP_K;
}

loom_kernel_fusion_match_t loom_kernel_fusion_match_bodies(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind) {
  (void)kind;
  if (first == NULL || second == NULL) {
    return LOOM_KERNEL_FUSION_MATCH_UNKNOWN;
  }
  // A contraction that decodes its weights is a quantized contraction, so
  // the flag rather than the idiom says that a body holds a contraction.
  const bool first_contraction = first->has_loop_contraction;
  const bool second_contraction = second->has_loop_contraction;
  // Matrix operations keep their tiled match even when the body's loop
  // contracts.
  if ((first->has_matrix_operations || second->has_matrix_operations) &&
      !first_contraction && !second_contraction) {
    return LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_PACKED_DOT ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_PACKED_DOT) {
    return LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN;
  }
  if (first->idiom == LOOM_KERNEL_BODY_IDIOM_DOT ||
      second->idiom == LOOM_KERNEL_BODY_IDIOM_DOT) {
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
  // Two contractions form their own chain. Beside another row-class body a
  // contraction pairs as a row-elementwise body does, so a projection and
  // its epilogue keep the match they had before contractions were told apart.
  if (first_contraction && second_contraction) {
    return LOOM_KERNEL_FUSION_MATCH_LOOP_CONTRACTION_CHAIN;
  }
  const bool first_reduction =
      first->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION ||
      first->reductions != 0;
  const bool second_reduction =
      second->idiom == LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION ||
      second->reductions != 0;
  // A decode or a quantization epilogue works per row as an elementwise
  // body does, and pairs with any row-class body the same way.
  const bool first_row =
      loom_kernel_fusion_is_row_class(first->idiom) || first_contraction ||
      first_reduction;
  const bool second_row =
      loom_kernel_fusion_is_row_class(second->idiom) || second_contraction ||
      second_reduction;
  if (first_reduction || second_reduction) {
    if (first_row && second_row) {
      return LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE;
    }
  }
  if ((loom_kernel_fusion_is_row_class(first->idiom) || first_contraction) &&
      (loom_kernel_fusion_is_row_class(second->idiom) || second_contraction)) {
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

static bool loom_kernel_fusion_grid_is_multidimensional(
    const uint32_t grid[3]) {
  const unsigned non_unit =
      (grid[0] > 1 ? 1u : 0u) + (grid[1] > 1 ? 1u : 0u) +
      (grid[2] > 1 ? 1u : 0u);
  return non_unit >= 2;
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

static void loom_kernel_fusion_fill_alternatives(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_fusion_match_t match,
    const loom_kernel_fusion_provider_t* selected,
    loom_kernel_fusion_decision_t* decision);

iree_status_t loom_kernel_fusion_policy_decide(
    const loom_target_facts_t* target_facts,
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind, const uint32_t first_grid[3],
    const uint32_t second_grid[3], const uint32_t first_size[3],
    const uint32_t second_size[3], loom_kernel_fusion_shape_class_t shape_class,
    bool has_guard, bool guard_has_sync,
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
  loom_kernel_fusion_fill_alternatives(target_facts, kind, out_decision->match,
                                       provider, out_decision);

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
  if (tuning != NULL && tuning->reject_multidimensional_grid &&
      (loom_kernel_fusion_grid_is_multidimensional(first_grid) ||
       loom_kernel_fusion_grid_is_multidimensional(second_grid))) {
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
    // A vertical fusion separates the two bodies' workgroup storage
    // lifetimes with a barrier, so lowering packs them into one range and the
    // fused product needs the larger body's storage. A horizontal fusion runs
    // both bodies at once and needs the sum.
    const uint64_t storage_bytes =
        kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL
            ? iree_max(first->workgroup_storage_bytes,
                       second->workgroup_storage_bytes)
            : first->workgroup_storage_bytes +
                  second->workgroup_storage_bytes;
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

  // The unfused schedule has zero incremental cost. Savings come from the
  // execution-time cost model of the selected class: the launch overhead it
  // removes, less grid-scale, multi-wave, imbalance, remap, guard and tiling
  // costs. These are estimates, never legality proofs.
  const loom_kernel_fusion_cost_model_t* cost_model =
      loom_kernel_fusion_find_cost_model(provider->subgroup_size, kind,
                                         host_threads, out_decision->match);
  const uint64_t groups = first_workgroups + second_workgroups;
  int64_t gain = cost_model->launch_ns;
  for (uint32_t i = 0; i < cost_model->band_count; ++i) {
    if (groups <= cost_model->bands[i].max_groups) {
      gain = cost_model->bands[i].gain_ns;
      break;
    }
  }
  if (cost_model->multi_wave_loss_ns != 0 && provider->subgroup_size != 0 &&
      host_threads > provider->subgroup_size) {
    gain -= cost_model->multi_wave_loss_ns;
  }
  if (cost_model->imbalance_groups != 0 &&
      groups >= cost_model->imbalance_groups) {
    // Compare against half the smaller grid, rounded up, without
    // multiplying either count.
    const uint64_t larger = iree_max(first_workgroups, second_workgroups);
    const uint64_t smaller = iree_min(first_workgroups, second_workgroups);
    if (larger - smaller >= smaller - smaller / 2) {
      gain = 0;
    }
  }
  if (size_remap) {
    gain -= cost_model->remap_ns;
  }
  if (has_guard) {
    gain -= cost_model->guard_ns;
  }
  if (out_decision->match == LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN) {
    gain -= cost_model->tiling_ns;
  }
  if (gain <= 0) {
    out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE;
    return iree_ok_status();
  }
  out_decision->allowed = true;
  out_decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE;
  out_decision->launches_saved = 1;
  out_decision->expected_savings_ns = (uint32_t)gain;
  return iree_ok_status();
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
    case LOOM_KERNEL_BODY_IDIOM_REDUCTION_RSQRT:
      return IREE_SV("reduction-rsqrt");
    case LOOM_KERNEL_BODY_IDIOM_EXP_REDUCTION:
      return IREE_SV("exp-reduction");
    case LOOM_KERNEL_BODY_IDIOM_TILED_MATRIX:
      return IREE_SV("tiled-matrix");
    case LOOM_KERNEL_BODY_IDIOM_SCATTER:
      return IREE_SV("scatter");
    case LOOM_KERNEL_BODY_IDIOM_ACTIVATION:
      return IREE_SV("activation");
    case LOOM_KERNEL_BODY_IDIOM_ACTIVATION_RESIDUAL:
      return IREE_SV("activation-residual");
    case LOOM_KERNEL_BODY_IDIOM_NORMALIZATION:
      return IREE_SV("normalization");
    case LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION:
      return IREE_SV("quantized-contraction");
    case LOOM_KERNEL_BODY_IDIOM_RECURRENT:
      return IREE_SV("recurrent");
    case LOOM_KERNEL_BODY_IDIOM_COLLECTIVE:
      return IREE_SV("collective");
    case LOOM_KERNEL_BODY_IDIOM_LOOP_CONTRACTION:
      return IREE_SV("loop-contraction");
    case LOOM_KERNEL_BODY_IDIOM_DEQUANTIZATION:
      return IREE_SV("dequantization");
    case LOOM_KERNEL_BODY_IDIOM_QUANTIZATION:
      return IREE_SV("quantization");
    case LOOM_KERNEL_BODY_IDIOM_ROUTING:
      return IREE_SV("routing");
    case LOOM_KERNEL_BODY_IDIOM_TOP_K:
      return IREE_SV("top-k");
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
    case LOOM_KERNEL_FUSION_MATCH_LOOP_CONTRACTION_CHAIN:
      return IREE_SV("loop-contraction-chain");
    case LOOM_KERNEL_FUSION_MATCH_GATHER_CHAIN:
      return IREE_SV("gather-chain");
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

static void loom_kernel_fusion_fill_alternatives(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_fusion_match_t match,
    const loom_kernel_fusion_provider_t* selected,
    loom_kernel_fusion_decision_t* decision) {
  decision->alternative_provider_count = 0;
  const iree_string_view_t target_family =
      loom_kernel_fusion_target_family(target_facts);
  const iree_string_view_t target_identity =
      loom_kernel_fusion_target_identity(target_facts);
  const loom_target_bundle_t* bundle = loom_target_facts_bundle(target_facts);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kFusionProviders); ++i) {
    const loom_kernel_fusion_provider_t* provider = &kFusionProviders[i];
    if (provider == selected || provider->kind != kind) {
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
    if (provider->subgroup_size && bundle && bundle->snapshot &&
        bundle->snapshot->subgroup_size &&
        provider->subgroup_size != bundle->snapshot->subgroup_size) {
      continue;
    }
    if (decision->alternative_provider_count <
        LOOM_KERNEL_FUSION_MAX_ALTERNATIVES) {
      decision->alternative_providers[
          decision->alternative_provider_count] = provider->name;
    }
    ++decision->alternative_provider_count;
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
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_policy_decide(
      target_facts, &first->body, &second->body, candidate->kind, grid_a,
      grid_b, size_a, size_b, shape, na != nb, false, decision));
  // Only promote a proven broadcast on the concrete wave64 target. The
  // single-wave path requires all lanes active. Wider launches publish to
  // disjoint slots in bounded workgroup storage before the uniform read.
  if (candidate->broadcasts_first && bundle && bundle->snapshot &&
      decision->provider && decision->provider->subgroup_size == 64 &&
      bundle->snapshot->subgroup_size == 64) {
    const uint64_t broadcast_lanes = first->body.output.vector
                                         ? first->body.output.element_count
                                         : 1;
    const uint32_t element_bytes =
        loom_scalar_type_bitwidth(first->body.output.element) / 8;
    const uint64_t broadcast_storage =
        (element_bytes && broadcast_lanes &&
         na <= UINT64_MAX / broadcast_lanes / element_bytes)
            ? na * broadcast_lanes * element_bytes
            : UINT64_MAX;
    if (na == 64) {
      candidate->exchange = LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST;
    } else if (na > 64 && na <= 256 &&
               !first->body.has_dynamic_workgroup_storage &&
               !second->body.has_dynamic_workgroup_storage &&
               !first->body.workgroup_storage_bytes &&
               !second->body.workgroup_storage_bytes &&
               broadcast_storage != UINT64_MAX &&
               bundle->snapshot->max_workgroup_storage_bytes >=
                   broadcast_storage) {
      candidate->exchange = LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST;
    }
  }
  // A permuted exchange that the shuffle cannot carry, in a workgroup wider
  // than one subgroup or on a target without the matching wave, moves
  // through workgroup storage as a broadcast does when the staging fits
  // beside the bodies' storage: registers first, then storage, then memory.
  if (candidate->permutes_first &&
      candidate->exchange == LOOM_KERNEL_EXCHANGE_MEMORY && bundle &&
      bundle->snapshot && bundle->snapshot->max_workgroup_storage_bytes &&
      !first->body.has_dynamic_workgroup_storage &&
      !second->body.has_dynamic_workgroup_storage) {
    const uint64_t permute_lanes = first->body.output.vector
                                       ? first->body.output.element_count
                                       : 1;
    const uint32_t permute_bytes =
        loom_scalar_type_bitwidth(first->body.output.element) / 8;
    const uint64_t permute_storage =
        (permute_bytes && permute_lanes &&
         na <= UINT64_MAX / permute_lanes / permute_bytes)
            ? na * permute_lanes * permute_bytes
            : UINT64_MAX;
    if (permute_storage != UINT64_MAX &&
        permute_storage <=
            bundle->snapshot->max_workgroup_storage_bytes) {
      candidate->exchange = LOOM_KERNEL_EXCHANGE_WORKGROUP_PERMUTE;
    }
  }
  // A memory exchange through a private intermediate moves that
  // intermediate into workgroup storage when the frame fits beside the
  // larger body's storage, which the two bodies share across the seam. The
  // intermediate spans both phases and adds to it in full.
  candidate->local_intermediate = false;
  if (candidate->kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL &&
      candidate->exchange == LOOM_KERNEL_EXCHANGE_MEMORY &&
      candidate->intermediate_allocation != NULL && bundle &&
      bundle->snapshot && bundle->snapshot->max_workgroup_storage_bytes &&
      !first->body.has_dynamic_workgroup_storage &&
      !second->body.has_dynamic_workgroup_storage) {
    const uint64_t larger = iree_max(first->body.workgroup_storage_bytes,
                                     second->body.workgroup_storage_bytes);
    const uint64_t bytes = candidate->intermediate_bytes;
    if (bytes <= UINT64_MAX - larger &&
        bytes + larger <= bundle->snapshot->max_workgroup_storage_bytes) {
      candidate->local_intermediate = true;
    }
  }
  // A permuted exchange is one subgroup shuffle only when the workgroup is
  // exactly one wave64 subgroup on the concrete wave64 target; any wider
  // launch spans several subgroups and keeps its synchronization boundary.
  if (candidate->permutes_first && bundle && bundle->snapshot &&
      decision->provider && decision->provider->subgroup_size == 64 &&
      bundle->snapshot->subgroup_size == 64 && na == 64) {
    candidate->exchange = LOOM_KERNEL_EXCHANGE_SUBGROUP_SHUFFLE;
  }
  // A specialized exchange may replace a costly memory barrier estimate,
  // never a legality or resource veto.
  if (candidate->exchange != LOOM_KERNEL_EXCHANGE_MEMORY &&
      (decision->allowed ||
       decision->reason == LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE)) {
    decision->allowed = true;
    decision->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE;
    decision->launches_saved = 1;
    decision->expected_savings_ns =
        candidate->exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD ||
                candidate->exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS
            ? 1400
            : candidate->exchange == LOOM_KERNEL_EXCHANGE_REGISTER ? 1500
        : candidate->exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_PERMUTE ||
                  candidate->exchange ==
                      LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST
            ? 1100
        : candidate->exchange == LOOM_KERNEL_EXCHANGE_SUBGROUP_SHUFFLE
            ? 1100
            : 300;
  }
  if (!decision->allowed) {
    candidate->legal = false;
    candidate->reason = decision->reason;
  }
  return iree_ok_status();
}
