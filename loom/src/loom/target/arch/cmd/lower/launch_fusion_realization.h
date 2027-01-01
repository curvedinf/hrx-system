// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Command-plan realization of adjacent dispatch fusion.
//
// After command normalization, compatible adjacent kernel.dispatch sites with
// static geometry are fused by materializing their exact kernel class products,
// cloning both bodies into a generated kernel definition, and replacing the
// two dispatches with one dispatch whose entry is published as an
// independently closed generated source product.

#ifndef LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_FUSION_REALIZATION_H_
#define LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_FUSION_REALIZATION_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/kernel_fusion_policy.h"
#include "loom/analysis/kernel_launch_graph.h"
#include "loom/error/emitter.h"
#include "loom/ir/module.h"
#include "loom/link/materialization_environment.h"
#include "loom/transforms/kernel/kernel_class_materializer.h"
#include "loom/transforms/kernel/kernel_request_producer.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Per-build controls. Overlap can consume independence proofs without fusing.
typedef struct loom_cmd_launch_fusion_product_cache
    loom_cmd_launch_fusion_product_cache_t;

typedef struct loom_cmd_launch_fusion_options_t {
  bool disable_vertical;
  bool disable_horizontal;
  bool analyze_only;
  bool overlap_independent;
  // Consider endpoint pairs across whole transparent dispatch regions rather
  // than only the three-launch adjacency window.
  bool region_wide;
  // Optional session-owned cache of generated fusion products. A pair of
  // source kernels that an earlier plan in the session fused takes that
  // plan's product instead of building one; a product this plan builds for
  // such a pair moves into the cache once built. NULL keeps every product
  // private to the plan, as before.
  loom_cmd_launch_fusion_product_cache_t* product_cache;
} loom_cmd_launch_fusion_options_t;

// Shape class is shared with the target-independent fusion policy.
typedef loom_kernel_fusion_shape_class_t loom_cmd_launch_fusion_shape_class_t;

#define LOOM_CMD_LAUNCH_FUSION_SHAPE_UNKNOWN LOOM_KERNEL_FUSION_SHAPE_UNKNOWN
#define LOOM_CMD_LAUNCH_FUSION_SHAPE_SINGLE_WORKGROUP \
  LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP
#define LOOM_CMD_LAUNCH_FUSION_SHAPE_ROW_SMALL \
  LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL
#define LOOM_CMD_LAUNCH_FUSION_SHAPE_ROW_LARGE \
  LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE
#define LOOM_CMD_LAUNCH_FUSION_SHAPE_TILED LOOM_KERNEL_FUSION_SHAPE_TILED

// One visited adjacent launch-pair decision.
typedef struct loom_cmd_launch_fusion_row_t {
  // Candidate direction, or NONE when no direction can be proved.
  loom_kernel_launch_fusion_kind_t kind;
  // Rejection or fallback reason, or NONE when fused.
  loom_kernel_launch_fusion_reason_t reason;
  // Inferred first and second body idioms.
  loom_kernel_body_idiom_t first_idiom;
  loom_kernel_body_idiom_t second_idiom;
  // Inferred shape class for the pair.
  loom_cmd_launch_fusion_shape_class_t shape_class;
  // Canonical structural match class selected by the matcher.
  loom_kernel_fusion_match_t match;
  // Provider name selected for the fused variant, empty on fallback.
  iree_string_view_t provider;
  // Capable providers other than |provider|, in registry order.
  uint32_t alternative_provider_count;
  iree_string_view_t alternative_providers[
      LOOM_KERNEL_FUSION_MAX_ALTERNATIVES];
  // Canonical structural identity of the pair.
  uint64_t structural_hash;
  // True when the pair was rewritten into one fused dispatch.
  bool fused;
  // Number of dispatches eliminated by the decision.
  uint32_t launches_saved;
  // Stable ordinals within the normalized plan and static dispatch grids.
  loom_kernel_exchange_t exchange;
  uint32_t expected_savings_ns;
  // Number of proven producer-to-consumer forwarded values and their logical
  // bytes. Zero for plain memory or shared-load exchanges.
  uint32_t forward_count;
  uint64_t forwarded_bytes;
  // Producer stores removed from a fused body after proving the intermediate
  // allocation is private to the two launches.
  uint32_t elided_store_count;
  // One-based product ordinal within the plan. Zero leaves both entries, or
  // names a product a later round fused again until nothing dispatches it.
  uint32_t product_id;
  bool product_reused;
  // True for two original dispatches placed together without fusion.
  bool same_wave;
  // True when the evaluation moved a private intermediate of a memory
  // exchange into workgroup storage; the product then allocates it there.
  bool local_intermediate;
  // Logical scalar read bytes avoided by this exchange if selected.
  // Does not predict cache hits or physical transactions.
  uint64_t potential_load_bytes_saved;
  // Two independent projections of one activation over one reduction
  // dimension, with any output geometry. A recognition the exchange does
  // not yet act on: each body still reads the activation on its own.
  bool shared_projection;
  // Static workgroup storage of both bodies plus any exchange scratch.
  uint64_t workgroup_storage_bytes;
  bool storage_known;
  uint32_t first_site;
  uint32_t second_site;
  uint32_t first_entry;
  uint32_t second_entry;
  uint32_t scope;
  uint32_t first_grid_x;
  uint32_t first_grid_y;
  uint32_t first_grid_z;
  uint32_t second_grid_x;
  uint32_t second_grid_y;
  uint32_t second_grid_z;
} loom_cmd_launch_fusion_row_t;

// One generated fused kernel product bound to a plan-module entry declaration.
typedef struct loom_cmd_launch_fusion_kernel_t {
  // Generated plan-module kernel.entry.decl symbol replaced at launch sites.
  loom_symbol_ref_t entry;

  // Independently closed source product containing the fused kernel. Owned
  // by the realization unless |borrowed_product| is set, when the session's
  // product cache owns it and the realization only borrows it.
  loom_kernel_class_product_t product;
  bool borrowed_product;
  // True when an earlier plan in the session built the product and this
  // plan took it from the session's cache.
  bool session_product;

  // Original argument ordinals retained by the fused kernel, in increasing
  // order. Borrowed from the realization arena, or from the session's
  // product cache with a borrowed product.
  const uint16_t* used_argument_indices;
  uint16_t used_argument_count;

  // Number of original dispatches replaced by this generated entry.
  uint32_t launches_replaced;
  // One-based class this product was adopted as for a later fusion round, or
  // zero while no round has needed it.
  uint32_t adopted_class_plus_one;
} loom_cmd_launch_fusion_kernel_t;

// Generated fusion products and decision statistics for one plan build.
typedef struct loom_cmd_launch_fusion_realization_t {
  // Scratch-backed generated products in construction order.
  loom_cmd_launch_fusion_kernel_t* kernels;

  // Number of entries in |kernels|.
  iree_host_size_t kernel_count;

  // Allocated entries in |kernels|.
  iree_host_size_t kernel_capacity;

  // O(1) generated-product lookup by plan-module symbol ID.
  const loom_cmd_launch_fusion_kernel_t** kernel_by_symbol;

  // Number of entries in |kernel_by_symbol|.
  iree_host_size_t symbol_count;

  // True when any dispatch was rewritten.
  bool changed;

  // Scratch-backed decision rows in visitation order, one round after
  // another. Site ordinals of a row of a later round count the sites of the
  // rounds before it as well, so they stay unique within the plan.
  loom_cmd_launch_fusion_row_t* rows;

  // Number of entries in |rows|.
  iree_host_size_t row_count;

  // Allocated entries in |rows|.
  iree_host_size_t row_capacity;

  // Decision statistics for diagnostics and reporting.
  // Dispatches of the first round; later rounds see fewer.
  int64_t sites_visited;
  // Rounds of pair fusion run; one when nothing fused again.
  uint32_t rounds;
  int64_t candidates_considered;
  uint64_t source_groups;
  uint64_t source_classes;
  uint64_t product_hits;
  // Products this plan took from the session's cache rather than built.
  uint64_t session_products;
  int64_t vertical_fused;
  int64_t horizontal_fused;
  int64_t rejected;

} loom_cmd_launch_fusion_realization_t;

// Source hooks required to materialize candidate kernel class products.
typedef struct loom_cmd_launch_fusion_source_t {
  // Indexed kernel request provider.
  loom_kernel_request_provider_t provider;

  // Invocation environment providing diagnostics and specialization.
  const loom_link_plan_materialization_environment_t* environment;

  // Dense source-definition projection by plan-module symbol ID.
  const iree_host_size_t* source_definitions;

  // Number of entries in |source_definitions|.
  iree_host_size_t source_definition_count;

  // Bounded semantic class collection policy.
  loom_kernel_class_collection_options_t collection_options;
  loom_cmd_launch_fusion_options_t fusion;
} loom_cmd_launch_fusion_source_t;

// Fuses eligible adjacent dispatches in |root_ops|.
//
// |facts| must describe the normalized plan module. Requires |source| and its
// provider; when absent the function returns without changing the module.
// Generated products remain owned by |out_realization| until deinitialization.
// Candidate materialization failures leave the original dispatches untouched.
iree_status_t loom_cmd_launch_fusion_realize(
    loom_module_t* module, loom_op_t* const* root_ops,
    iree_host_size_t root_count, const loom_value_fact_table_t* facts,
    const loom_cmd_launch_fusion_source_t* source,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* scratch_arena,
    iree_allocator_t host_allocator, bool* out_valid,
    loom_cmd_launch_fusion_realization_t* out_realization);

// Allocates a session-wide cache of generated fusion products with
// 1 << |slot_count_log2| slots. The cache owns the products and argument
// lists it keeps until it is freed; the plans that borrow them are built
// within the session. Lookups and insertions are safe across threads.
iree_status_t loom_cmd_launch_fusion_product_cache_allocate(
    uint8_t slot_count_log2, iree_allocator_t allocator,
    loom_cmd_launch_fusion_product_cache_t** out_cache);

// Frees a product cache and every product it owns. Plans that borrowed from
// it must have finished building.
void loom_cmd_launch_fusion_product_cache_free(
    loom_cmd_launch_fusion_product_cache_t* cache);

// Returns the generated fusion kernel bound to |entry|, or NULL.
static inline const loom_cmd_launch_fusion_kernel_t*
loom_cmd_launch_fusion_realization_lookup(
    const loom_cmd_launch_fusion_realization_t* realization,
    loom_symbol_ref_t entry) {
  if (realization == NULL || !loom_symbol_ref_is_valid(entry) ||
      entry.module_id != 0 || entry.symbol_id >= realization->symbol_count ||
      realization->kernel_by_symbol == NULL) {
    return NULL;
  }
  return realization->kernel_by_symbol[entry.symbol_id];
}

// Releases every generated source product and resets |realization|.
void loom_cmd_launch_fusion_realization_deinitialize(
    loom_cmd_launch_fusion_realization_t* realization);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_FUSION_REALIZATION_H_
