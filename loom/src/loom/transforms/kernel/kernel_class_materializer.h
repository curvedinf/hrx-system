// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Independent kernel source products specialized to one live launch class.

#ifndef LOOM_TRANSFORMS_KERNEL_KERNEL_CLASS_MATERIALIZER_H_
#define LOOM_TRANSFORMS_KERNEL_KERNEL_CLASS_MATERIALIZER_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/ir.h"
#include "loom/transforms/kernel/kernel_class_collection.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Independently owned source product for one live kernel class.
typedef struct loom_kernel_class_product_t {
  // Standalone source module owned by the product.
  loom_module_t* module;

  // Module-local root naming the specialized kernel definition in |module|.
  loom_symbol_ref_t kernel;
} loom_kernel_class_product_t;

// Releases all storage owned by |product|.
void loom_kernel_class_product_deinitialize(
    loom_kernel_class_product_t* product);

// Materializes the standalone product of an external kernel: a clone of the
// module holding |kernel|, a kernel.extern, with the definition as the
// product's root. There is no body to classify, specialize or compose, so
// the clone is the whole product.
iree_status_t loom_kernel_class_materialize_extern(
    const loom_module_t* module, loom_symbol_ref_t kernel,
    iree_arena_block_pool_t* block_pool, iree_allocator_t allocator,
    loom_kernel_class_product_t* out_product);

// Materializes one independently owned kernel source module for
// |class_ordinal|.
//
// Accepted local providers compose through the shared callable planner before
// caller facts are exported. Only arguments still used by the specialized
// program receive caller refinements; authored contracts remain intact.
// Decisions intentionally skipped during collection remain generic template
// applications. No classifier or collection state is retained by the returned
// product. The caller must release it with
// loom_kernel_class_product_deinitialize(). Rejection emits structured
// diagnostics and returns OK with a NULL product module.
//
// The classifier, collection, and source module must describe the same
// immutable compiler snapshot. |class_ordinal| must name a live class in
// |collection|. These are trusted compiler invariants rather than user-input
// validation boundaries.
iree_status_t loom_kernel_class_materialize(
    const loom_kernel_class_classifier_t* classifier,
    const loom_kernel_class_collection_t* collection,
    loom_decision_class_ordinal_t class_ordinal,
    iree_diagnostic_emitter_t diagnostics, iree_arena_block_pool_t* block_pool,
    iree_allocator_t allocator, loom_kernel_class_product_t* out_product);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_TRANSFORMS_KERNEL_KERNEL_CLASS_MATERIALIZER_H_
