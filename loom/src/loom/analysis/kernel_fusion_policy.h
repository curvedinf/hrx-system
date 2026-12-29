// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Canonical fusion idiom matching, provider selection, and target cost gating.
//
// The matcher derives a structural identity from inferred body summaries and
// launch geometry without consulting symbol or model names. Providers are
// declarative capability descriptors selected by target facts identity and
// canonical match class. A deterministic shape-class tuning table and target
// resource limits gate legal variants and reject occupancy regressions.

#ifndef LOOM_ANALYSIS_KERNEL_FUSION_POLICY_H_
#define LOOM_ANALYSIS_KERNEL_FUSION_POLICY_H_

#include "iree/base/api.h"
#include "loom/analysis/kernel_launch_graph.h"
#include "loom/target/facts.h"
#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Shape class inferred from static launch and body facts.
typedef enum loom_kernel_fusion_shape_class_e {
  LOOM_KERNEL_FUSION_SHAPE_UNKNOWN = 0,
  // One workgroup in the dispatch grid.
  LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP = 1,
  // Small multi-workgroup row grid (decode-like rows).
  LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL = 2,
  // Full multi-workgroup row grid (prefill-like rows).
  LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE = 3,
  // Matrix/tiled body class.
  LOOM_KERNEL_FUSION_SHAPE_TILED = 4,
} loom_kernel_fusion_shape_class_t;

// Canonical structural idiom match for a launch pair.
typedef enum loom_kernel_fusion_match_e {
  LOOM_KERNEL_FUSION_MATCH_UNKNOWN = 0,
  // Both bodies are inferred row-elementwise work.
  LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN = 1,
  // A row-reduction body paired with a row elementwise/reduction epilogue.
  LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE = 2,
  // One row elementwise body paired with another row-class body.
  LOOM_KERNEL_FUSION_MATCH_MIXED_ROW_CHAIN = 3,
  // Either body contains matrix fragment/MMA operations.
  LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN = 4,
  LOOM_KERNEL_FUSION_MATCH_DOT_CHAIN,
  LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN,
  LOOM_KERNEL_FUSION_MATCH_SCAN_CHAIN,
  LOOM_KERNEL_FUSION_MATCH_GATHER_CHAIN,
  // Both bodies are loop contractions.
  LOOM_KERNEL_FUSION_MATCH_LOOP_CONTRACTION_CHAIN,
} loom_kernel_fusion_match_t;

// Declarative fusion provider descriptor.
typedef struct loom_kernel_fusion_provider_t {
  // Stable provider spelling recorded in diagnostics and reports.
  iree_string_view_t name;
  // Target fact-family name ("amdgpu", ...), or empty for any target.
  iree_string_view_t target_family;
  // Exact target facts identity name ("gfx908", ...), or empty for any.
  iree_string_view_t target_identity;
  // Required subgroup width, or zero for the portable provider.
  uint32_t subgroup_size;
  // Fusion kind implemented by this provider.
  loom_kernel_launch_fusion_kind_t kind;
  // Required canonical match class, or UNKNOWN for any.
  loom_kernel_fusion_match_t match;
  // Selection priority; higher wins among matching providers.
  uint32_t priority;
  // Additional flat-workgroup cap, or zero for no extra cap.
  uint32_t max_flat_workgroup_size;
  // Additional flat grid workgroup cap, or zero for no extra cap.
  uint64_t max_flat_grid_workgroups;
  // Capability flags for structural patterns in fused bodies.
  bool allows_workgroup_collectives;
  bool allows_barriers;
  bool allows_atomics;
  bool allows_workgroup_size_remap;
  bool allows_guard_inactive_threads;
} loom_kernel_fusion_provider_t;

// Deterministic shape-class tuning row.
typedef struct loom_kernel_fusion_tuning_row_t {
  // Target fact-family name, or empty/"*" for any.
  iree_string_view_t target_family;
  // Exact target identity, or empty/"*" for any.
  iree_string_view_t target_identity;
  // Fusion kind, or NONE for any.
  loom_kernel_launch_fusion_kind_t kind;
  // Shape class, or UNKNOWN for any.
  loom_kernel_fusion_shape_class_t shape_class;
  // Canonical match class, or UNKNOWN for any.
  loom_kernel_fusion_match_t match;
  // Whether this class is enabled.
  bool allow;
  // Additional flat-workgroup cap, or zero for no extra cap.
  uint32_t max_flat_workgroup_size;
  // Additional flat grid workgroup cap, or zero for no extra cap.
  uint64_t max_flat_grid_workgroups;
  // Minimum combined grid workgroups before imbalance tuning applies; zero
  // disables the check.
  uint64_t min_imbalance_grid_workgroups;
  // Maximum larger/smaller branch grid ratio accepted for horizontal fusion;
  // zero disables the check.
  uint32_t max_grid_imbalance_ratio;
  // Reject pairs whose source grids have more than one non-unit dimension.
  // Flattening such branches changes the workgroup-to-row mapping and has
  // regressed measured gfx908 reduction epilogues.
  bool reject_multidimensional_grid;
} loom_kernel_fusion_tuning_row_t;

// Maximum piecewise bands in one grid-geometry cost model.
#define LOOM_KERNEL_FUSION_MAX_GEOMETRY_BANDS 4

// One band of grid-scale savings. A fused grid pays tail and imbalance costs
// that grow with its workgroup count, so the launch overhead it removes is
// worth less at scale.
typedef struct loom_kernel_fusion_geometry_band_t {
  // Combined grid workgroups this band covers, from the previous exclusive
  // bound up to and including this value; UINT64_MAX for the last band.
  uint64_t max_groups;
  // Launch overhead removed in this band.
  uint32_t gain_ns;
} loom_kernel_fusion_geometry_band_t;

// Execution-time cost model for one fusion class. Fusing two dispatches into
// one removes a launch overhead and adds costs the fused kernel pays alone:
// grid-scale tail and imbalance effects, barrier losses inside a workgroup
// that spans several waves, and coordinate remapping, inactive-workitem
// guards or tiling overhead. Savings are the overhead minus those costs; a
// non-positive result is unprofitable. The coefficients are estimates
// calibrated from measured rank-steps, never legality proofs.
typedef struct loom_kernel_fusion_cost_model_t {
  // Launch overhead removed by replacing two dispatches with one.
  uint32_t launch_ns;
  // Loss when the fused workgroup spans more than one wave.
  uint32_t multi_wave_loss_ns;
  // Piecewise launch overhead by combined grid workgroups; empty for a flat
  // overhead that does not depend on the grid.
  loom_kernel_fusion_geometry_band_t
      bands[LOOM_KERNEL_FUSION_MAX_GEOMETRY_BANDS];
  uint32_t band_count;
  // Combined grid workgroups from which an imbalanced branch pair is a loss;
  // zero disables the check.
  uint64_t imbalance_groups;
  // Priors for coordinate remapping, inactive-workitem guards and tiled
  // chains.
  uint32_t remap_ns;
  uint32_t guard_ns;
  uint32_t tiling_ns;
} loom_kernel_fusion_cost_model_t;

// Finds the most specific cost model for the selected provider's subgroup
// size, fusion kind, fused host threads and match class. The default model
// matches every class, so the result is never NULL.
const loom_kernel_fusion_cost_model_t* loom_kernel_fusion_find_cost_model(
    uint32_t subgroup_size, loom_kernel_launch_fusion_kind_t kind,
    uint32_t host_threads, loom_kernel_fusion_match_t match);

// One policy decision for a candidate launch pair.
#define LOOM_KERNEL_FUSION_MAX_ALTERNATIVES 16

typedef struct loom_kernel_fusion_decision_t {
  // True when the candidate may be rewritten.
  bool allowed;
  // Rejection reason when |allowed| is false.
  loom_kernel_launch_fusion_reason_t reason;
  // Selected provider when allowed.
  const loom_kernel_fusion_provider_t* provider;
  // Canonical match class inferred from both bodies.
  loom_kernel_fusion_match_t match;
  // Capable providers other than |provider|, in registry order. These are the
  // implementation alternatives available for the same candidate.
  uint32_t alternative_provider_count;
  iree_string_view_t alternative_providers[LOOM_KERNEL_FUSION_MAX_ALTERNATIVES];
  // Structural identity of the pair, independent of names and of the order
  // of independent definitions.
  uint64_t structural_hash;
  // Shape class used for tuning and reporting.
  loom_kernel_fusion_shape_class_t shape_class;
  // Estimated launch savings when allowed (1 replaced launch).
  uint32_t launches_saved;
  // Estimated device time saved relative to the original two dispatches.
  uint32_t expected_savings_ns;
} loom_kernel_fusion_decision_t;

// Every candidate has already proved the first launch can move past all
// intervening launches. Only its two endpoints are consumed by the rewrite.
#define LOOM_KERNEL_FUSION_PLAN_STATES \
  (1u << (LOOM_KERNEL_LAUNCH_MAX_DISTANCE + 1))
typedef struct loom_kernel_fusion_edge_t {
  uint32_t first_site;
  uint32_t second_site;
  uint32_t expected_savings_ns;
  // Solver scratch and result. Neither is retained in the IR.
  uint8_t predecessor[LOOM_KERNEL_FUSION_PLAN_STATES];
  bool selected;
} loom_kernel_fusion_edge_t;

// Maximize total savings over endpoint-disjoint pairs sorted by end site.
// Emit shorter alternatives first at equal endpoints to prefer them on ties.
uint64_t loom_kernel_fusion_plan_pairs(loom_kernel_fusion_edge_t* edges,
                                       iree_host_size_t count);

// Derives geometry, guard and shape facts from both validated endpoints.
iree_status_t loom_kernel_fusion_evaluate(
    const loom_target_facts_t* target_facts,
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    loom_kernel_launch_fusion_candidate_t* candidate,
    loom_kernel_fusion_decision_t* decision);

// Computes the canonical structural identity for a pair of bodies and kind.
uint64_t loom_kernel_fusion_pair_structural_hash(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind);

// Classifies a launch pair into one canonical structural match class.
loom_kernel_fusion_match_t loom_kernel_fusion_match_bodies(
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind);

// Selects the highest-priority provider matching target facts and match class.
const loom_kernel_fusion_provider_t* loom_kernel_fusion_select_provider(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_fusion_match_t match);

// Stable diagnostic spellings for policy enums.
iree_string_view_t loom_kernel_fusion_kind_name(
    loom_kernel_launch_fusion_kind_t kind);
iree_string_view_t loom_kernel_fusion_reason_name(
    loom_kernel_launch_fusion_reason_t reason);
iree_string_view_t loom_kernel_fusion_idiom_name(
    loom_kernel_body_idiom_t idiom);
iree_string_view_t loom_kernel_fusion_match_name(
    loom_kernel_fusion_match_t match);
iree_string_view_t loom_kernel_fusion_shape_class_name(
    loom_kernel_fusion_shape_class_t shape_class);

// Selects the host workgroup size for a fused pair.
bool loom_kernel_fusion_select_host_size(const uint32_t first[3],
                                         const uint32_t second[3],
                                         uint32_t out_host[3]);

// Finds the most specific tuning row for key fields, or NULL for default.
const loom_kernel_fusion_tuning_row_t* loom_kernel_fusion_find_tuning(
    const loom_target_facts_t* target_facts,
    loom_kernel_launch_fusion_kind_t kind,
    loom_kernel_fusion_shape_class_t shape_class,
    loom_kernel_fusion_match_t match);

// Evaluates legality, provider selection, target resource containment, and
// deterministic shape-class tuning for one candidate.
iree_status_t loom_kernel_fusion_policy_decide(
    const loom_target_facts_t* target_facts,
    const loom_kernel_body_summary_t* first,
    const loom_kernel_body_summary_t* second,
    loom_kernel_launch_fusion_kind_t kind, const uint32_t first_grid[3],
    const uint32_t second_grid[3], const uint32_t first_size[3],
    const uint32_t second_size[3], loom_kernel_fusion_shape_class_t shape_class,
    bool has_guard, bool guard_has_sync,
    loom_kernel_fusion_decision_t* out_decision);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_KERNEL_FUSION_POLICY_H_
