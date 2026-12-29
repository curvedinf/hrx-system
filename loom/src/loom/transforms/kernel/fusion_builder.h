// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared body construction for materialized and same-module launch pairs.
// Both source definitions and the new symbol belong to the destination module.

#ifndef LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_
#define LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_

#include "loom/analysis/kernel_launch_graph.h"
#include "loom/rewrite/rewriter.h"

#ifdef __cplusplus
extern "C" {
#endif

// A private intermediate moved into workgroup storage for a memory
// exchange. Both bodies reach it through their arguments at |producer_argument|
// and |consumer_argument|; the fused kernel allocates it in the workgroup
// space with |bytes| and |alignment| instead of taking it as an argument.
typedef struct loom_kernel_fusion_local_intermediate_t {
  uint64_t bytes;
  uint32_t alignment;
  uint16_t producer_argument;
  uint16_t consumer_argument;
} loom_kernel_fusion_local_intermediate_t;

// How a fused kernel realizes the exchange between its two bodies. Every
// field records a decision the launch classification and its policy made.
typedef struct loom_kernel_fusion_options_t {
  loom_kernel_launch_fusion_kind_t kind;
  loom_kernel_exchange_t exchange;
  // Proven store-to-load bindings for multi-value or vector forwarding.
  const loom_kernel_forward_binding_t* bindings;
  uint16_t binding_count;
  // Loads both bodies of a horizontal pair read from the same actual
  // arguments with the same footprints. The fused workgroup performs the
  // producer's once and hands its result to the consumer's in place of its
  // own load.
  const loom_kernel_forward_binding_t* shared_loads;
  uint16_t shared_load_count;
  // The producer's bound stores are unobservable and may be dropped.
  bool elide_stores;
  // A private intermediate moved into workgroup storage, or NULL to keep it
  // in global memory as the bodies' arguments supply it.
  const loom_kernel_fusion_local_intermediate_t* local_intermediate;
} loom_kernel_fusion_options_t;

// Builds the fused kernel of |first| and |second| into |module| under
// |fused_ref|. Both source definitions and the new symbol belong to |module|.
iree_status_t loom_kernel_fusion_build(
    loom_module_t* module, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_fusion_options_t* options, loom_symbol_ref_t fused_ref,
    bool prune_unused_arguments, const uint16_t** out_used_argument_indices,
    uint16_t* out_used_argument_count, iree_arena_allocator_t* arena);

// Removes fused entry arguments that the fused body and predicates do not
// use. The returned indices are original argument ordinals in increasing order
// and remain valid until |arena| is released. The caller must update every
// launch site to pass exactly the retained arguments.
iree_status_t loom_kernel_fusion_prune_unused_arguments(
    loom_module_t* module, loom_op_t* kernel_op, iree_arena_allocator_t* arena,
    const uint16_t** out_used_argument_indices,
    uint16_t* out_used_argument_count);

// Erases dead private intermediate views and their unused allocation roots.
// Values that remain used elsewhere are left untouched.
iree_status_t loom_kernel_fusion_erase_dead_intermediates(
    loom_rewriter_t* rewriter, const loom_value_id_t* values, uint16_t count);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_KERNEL_FUSION_BUILDER_H_
