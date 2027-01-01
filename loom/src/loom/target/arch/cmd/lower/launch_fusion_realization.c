// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/launch_fusion_realization.h"

#include <string.h>

#include "loom/analysis/kernel_fusion_policy.h"
#include "loom/analysis/kernel_launch_graph.h"
#include "loom/analysis/symbol_facts.h"
#include "loom/ir/ir.h"
#include "loom/link/linker.h"
#include "loom/link/symbol_policy.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/target/facts.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/kernel/fusion_builder.h"
#include "iree/base/threading/mutex.h"

// Products are owned by the class pool, never by individual launch sites.
// A class adopted for a fused product borrows it instead: the realization
// owns that product and frees it with its kernel list.
typedef struct loom_cmd_fusion_class_t {
  loom_kernel_class_product_t product;
  loom_kernel_body_summary_t summary;
  loom_target_workgroup_size_t workgroup_size;
  bool has_size;
  bool borrowed;
} loom_cmd_fusion_class_t;

// Pairwise fusion composes: a fused kernel is a kernel a later round can
// pair with a neighbour, so three or more operations fuse through rounds
// until a round fuses nothing. Each round that fuses removes a dispatch, so
// the rounds end; the bound only keeps a pathological plan bounded.
#define LOOM_CMD_FUSION_MAX_ROUNDS 16

// Each entry publishes exactly once, using its complete ordered site set.
typedef struct loom_cmd_fusion_group_t {
  iree_host_size_t offset;
  iree_host_size_t count;
  const loom_decision_class_ordinal_t* ordinals;
  bool published;
} loom_cmd_fusion_group_t;

// One slot per unique ordered class pair and launch geometry. Exact keys
// disambiguate collisions. Indices remain valid across product array growth.
// Words in a pair slot's product key: two entries with their classes, the
// kind, the exchange, the forward and shared-load bindings' hashes, the
// store and intermediate shapes, and both grids.
#define LOOM_CMD_FUSION_PAIR_KEY_WORDS 16

typedef struct loom_cmd_fusion_pair_slot_t {
  uint32_t key[LOOM_CMD_FUSION_PAIR_KEY_WORDS];
  iree_host_size_t kernel_plus_one;
} loom_cmd_fusion_pair_slot_t;

// A fusion product shared by the plans of one session.
#define LOOM_CMD_FUSION_PRODUCT_KEY_WORDS 20

typedef struct loom_cmd_fusion_product_slot_t {
  uint32_t key[LOOM_CMD_FUSION_PRODUCT_KEY_WORDS];
  loom_kernel_class_product_t product;
  uint16_t* used_argument_indices;
  uint16_t used_argument_count;
  bool used;
} loom_cmd_fusion_product_slot_t;

struct loom_cmd_launch_fusion_product_cache {
  iree_slim_mutex_t mutex;
  iree_allocator_t allocator;
  loom_cmd_fusion_product_slot_t* slots;
  uint32_t mask;
  // Occupied slots, and the table's size as a power of two.
  uint32_t used_count;
  uint8_t slot_count_log2;
};

iree_status_t loom_cmd_launch_fusion_product_cache_allocate(
    uint8_t slot_count_log2, iree_allocator_t allocator,
    loom_cmd_launch_fusion_product_cache_t** out_cache) {
  *out_cache = NULL;
  if (slot_count_log2 > 16) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "fusion product cache too large");
  }
  loom_cmd_launch_fusion_product_cache_t* cache = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*cache), (void**)&cache));
  const iree_host_size_t slot_count = (iree_host_size_t)1 << slot_count_log2;
  iree_status_t status = iree_allocator_malloc(
      allocator, slot_count * sizeof(*cache->slots), (void**)&cache->slots);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, cache);
    return status;
  }
  memset(cache->slots, 0, slot_count * sizeof(*cache->slots));
  cache->allocator = allocator;
  cache->mask = (uint32_t)(slot_count - 1);
  cache->slot_count_log2 = slot_count_log2;
  iree_slim_mutex_initialize(&cache->mutex);
  *out_cache = cache;
  return iree_ok_status();
}

void loom_cmd_launch_fusion_product_cache_free(
    loom_cmd_launch_fusion_product_cache_t* cache) {
  if (cache == NULL) {
    return;
  }
  for (iree_host_size_t i = 0; i <= cache->mask; ++i) {
    loom_cmd_fusion_product_slot_t* slot = &cache->slots[i];
    if (!slot->used) {
      continue;
    }
    loom_kernel_class_product_deinitialize(&slot->product);
    iree_allocator_free(cache->allocator, slot->used_argument_indices);
  }
  iree_slim_mutex_deinitialize(&cache->mutex);
  iree_allocator_free(cache->allocator, cache->slots);
  iree_allocator_free(cache->allocator, cache);
}

// The slot a |key| occupies or would occupy, or NULL when every slot is
// occupied and none holds the key. The scan visits each slot at most once,
// so a miss in a full table returns instead of searching forever.
static loom_cmd_fusion_product_slot_t* loom_cmd_fusion_product_probe(
    loom_cmd_launch_fusion_product_cache_t* cache, const uint32_t* key) {
  uint32_t hash = 2166136261u;
  for (iree_host_size_t i = 0; i < LOOM_CMD_FUSION_PRODUCT_KEY_WORDS; ++i) {
    hash = (hash ^ key[i]) * 16777619u;
  }
  const uint32_t slot_count = cache->mask + 1;
  for (uint32_t i = 0; i < slot_count; ++i) {
    loom_cmd_fusion_product_slot_t* slot =
        &cache->slots[(hash + i) & cache->mask];
    if (!slot->used || !memcmp(key, slot->key, sizeof(slot->key))) {
      return slot;
    }
  }
  return NULL;
}

// Doubles the table, reinserting every occupied slot. Called with the mutex
// held; the new table is at most half full, so each reinsertion terminates.
static iree_status_t loom_cmd_fusion_product_grow(
    loom_cmd_launch_fusion_product_cache_t* cache) {
  const uint8_t log2 = (uint8_t)(cache->slot_count_log2 + 1);
  const iree_host_size_t slot_count = (iree_host_size_t)1 << log2;
  loom_cmd_fusion_product_slot_t* slots = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      cache->allocator, slot_count * sizeof(*slots), (void**)&slots));
  memset(slots, 0, slot_count * sizeof(*slots));
  loom_cmd_fusion_product_slot_t* const old = cache->slots;
  const uint32_t old_mask = cache->mask;
  cache->slots = slots;
  cache->mask = (uint32_t)(slot_count - 1);
  cache->slot_count_log2 = log2;
  for (uint32_t i = 0; i <= old_mask; ++i) {
    if (old[i].used) {
      *loom_cmd_fusion_product_probe(cache, old[i].key) = old[i];
    }
  }
  iree_allocator_free(cache->allocator, old);
  return iree_ok_status();
}

// Takes a product an earlier plan built for |key|, when there is one. The
// caller borrows the product and its argument list for the plan's build.
static bool loom_cmd_fusion_product_take(
    loom_cmd_launch_fusion_product_cache_t* cache, const uint32_t* key,
    loom_kernel_class_product_t* out_product, const uint16_t** out_indices,
    uint16_t* out_count) {
  if (cache == NULL) {
    return false;
  }
  iree_slim_mutex_lock(&cache->mutex);
  loom_cmd_fusion_product_slot_t* slot =
      loom_cmd_fusion_product_probe(cache, key);
  const bool found = slot != NULL && slot->used;
  if (found) {
    *out_product = slot->product;
    *out_indices = slot->used_argument_indices;
    *out_count = slot->used_argument_count;
  }
  iree_slim_mutex_unlock(&cache->mutex);
  return found;
}

// Gives the cache ownership of a product this plan built for |key|. False
// when the cache already holds one or is full, and the caller keeps it; on
// success the caller's copy borrows the product, which the plan still
// compiles from and must not free.
static bool loom_cmd_fusion_product_keep(
    loom_cmd_launch_fusion_product_cache_t* cache, const uint32_t* key,
    loom_kernel_class_product_t* product, const uint16_t* indices,
    uint16_t count) {
  if (cache == NULL) {
    return false;
  }
  uint16_t* copy = NULL;
  if (count != 0 &&
      !iree_status_is_ok(iree_allocator_malloc_array(
          cache->allocator, count, sizeof(*copy), (void**)&copy))) {
    return false;
  }
  if (count != 0) {
    memcpy(copy, indices, count * sizeof(*copy));
  }
  iree_slim_mutex_lock(&cache->mutex);
  // A table grown at half load keeps its probe chains short. At the largest
  // size a full table keeps nothing more, and the caller keeps the product.
  const bool grow = (cache->used_count + 1) * 2 > cache->mask + 1 &&
                    cache->slot_count_log2 < 16;
  const iree_status_t status =
      grow ? loom_cmd_fusion_product_grow(cache) : iree_ok_status();
  loom_cmd_fusion_product_slot_t* slot =
      iree_status_is_ok(status) ? loom_cmd_fusion_product_probe(cache, key)
                                : NULL;
  const bool kept = slot != NULL && !slot->used;
  if (kept) {
    memcpy(slot->key, key, sizeof(slot->key));
    slot->product = *product;
    slot->used_argument_indices = copy;
    slot->used_argument_count = count;
    slot->used = true;
    ++cache->used_count;
  }
  iree_slim_mutex_unlock(&cache->mutex);
  if (!kept) {
    iree_allocator_free(cache->allocator, copy);
    return false;
  }
  (void)product;
  return true;
}

typedef struct loom_cmd_fusion_cache_t {
  loom_cmd_fusion_group_t* groups;
  loom_kernel_class_site_t* members;
  loom_cmd_fusion_class_t* classes;
  loom_cmd_fusion_pair_slot_t* pairs;
  iree_host_size_t pair_mask;
  // Slots of |classes| the published groups address. Adopted products take
  // the slots after them.
  iree_host_size_t published_capacity;
  iree_host_size_t adopted_classes;
  loom_cmd_launch_fusion_realization_t* stats;
} loom_cmd_fusion_cache_t;


typedef struct loom_cmd_fusion_site_t {
  // Bit d-1 proves independence from the dispatch d sites earlier.
  uint32_t independent_before;
  uint32_t overlap_group;
  // Excludes endpoints replaced by a fusion product.
  bool rewritten;
  // Dispatch operation in the plan module.
  loom_op_t* dispatch_op;
  // Block containing the dispatch.
  loom_block_t* block;
  // Resolved entry declaration reference.
  loom_symbol_ref_t entry_ref;
  // Indexed source definition ordinal, or INVALID_ORDINAL.
  iree_host_size_t source_symbol_ordinal;
  // Borrowed dispatch operand slices.
  loom_value_slice_t counts;
  loom_value_slice_t arguments;
  loom_value_slice_t workgroup_size;
  // True when the entry names an indexed source kernel.
  bool has_source;
  // Site within the complete entry group and class within the plan.
  uint32_t member;
  uint32_t class_id;
  const loom_cmd_fusion_class_t* instance;
  // Inferred body structure summary.
  loom_kernel_body_summary_t summary;
  // Static required workgroup size from the product kernel config.
  loom_target_workgroup_size_t workgroup_size_static;
  // True when |workgroup_size_static| was resolved.
  bool has_static_workgroup_size;
} loom_cmd_fusion_site_t;

// The key of the product a pair of source kernels fuses into. Words in it:
// the two sites' indexed source ordinals and structural hashes, which name
// the specialized kernels as the plan's classes do without the plan, then
// the kind, the exchange, the forward and shared-load bindings' hashes, the
// store and intermediate shapes, and both grids. False for a site that is
// not an indexed source kernel, such as a product an earlier round adopted,
// whose product stays private to the plan.
static bool loom_cmd_fusion_product_key(
    uint32_t key[LOOM_CMD_FUSION_PRODUCT_KEY_WORDS],
    const loom_cmd_fusion_site_t* a, const loom_cmd_fusion_site_t* b,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_exchange_t exchange,
    uint32_t forward_hash, uint32_t shared_hash, bool elide_stores,
    bool local_intermediate, const uint32_t x[3], const uint32_t y[3]) {
  if (a->source_symbol_ordinal == LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL ||
      b->source_symbol_ordinal == LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL) {
    return false;
  }
  const uint64_t words[] = {
      (uint64_t)a->source_symbol_ordinal,
      (uint64_t)b->source_symbol_ordinal,
      a->summary.structural_hash,
      b->summary.structural_hash,
      kind | ((uint64_t)exchange << 32),
      forward_hash | ((uint64_t)shared_hash << 32),
      (elide_stores ? 1u : 0u) |
          ((uint64_t)(local_intermediate ? 1u : 0u) << 32),
      x[0] | ((uint64_t)x[1] << 32),
      x[2] | ((uint64_t)y[0] << 32),
      y[1] | ((uint64_t)y[2] << 32),
  };
  _Static_assert((sizeof(words) / sizeof(words[0])) * 2 ==
                     LOOM_CMD_FUSION_PRODUCT_KEY_WORDS,
                 "product key words match the key");
  memcpy(key, words, sizeof(words));
  return true;
}

// One round of pair fusion over the plan's dispatches.
typedef struct loom_cmd_fusion_round_t {
  loom_cmd_fusion_site_t* sites;
  iree_host_size_t site_count;
  // Decision rows in evaluation order. Their site ordinals count the sites
  // of this round only.
  loom_cmd_launch_fusion_row_t* rows;
  iree_host_size_t row_count;
  // Pairs rewritten into a fused dispatch.
  uint32_t fused_pairs;
} loom_cmd_fusion_round_t;

typedef struct loom_cmd_fusion_capture_t {
  loom_cmd_fusion_class_t* classes;
  iree_host_size_t capacity;
  iree_host_size_t count;
  iree_arena_allocator_t* arena;
  // Materialization diagnostics.
  iree_diagnostic_emitter_t diagnostics;
  // Invocation block pool.
  iree_arena_block_pool_t* block_pool;
  // Host allocator for owned product modules.
  iree_allocator_t allocator;
} loom_cmd_fusion_capture_t;

static iree_status_t loom_cmd_fusion_class_summarize(
    loom_cmd_fusion_class_t* instance, iree_arena_allocator_t* arena);

static iree_status_t loom_cmd_fusion_capture_publish(
    void* user_data, const loom_kernel_request_t* request) {
  loom_cmd_fusion_capture_t* capture = (loom_cmd_fusion_capture_t*)user_data;
  if (request->class_ordinal != capture->count ||
      capture->count >= capture->capacity) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "invalid launch class ordinal");
  }
  loom_cmd_fusion_class_t* instance = &capture->classes[capture->count++];
  IREE_RETURN_IF_ERROR(loom_kernel_request_materialize(
      request, capture->diagnostics, capture->block_pool, capture->allocator,
      &instance->product));
  return loom_cmd_fusion_class_summarize(instance, capture->arena);
}

// Fills a class's body summary and static workgroup size from its product.
static iree_status_t loom_cmd_fusion_class_summarize(
    loom_cmd_fusion_class_t* instance, iree_arena_allocator_t* arena) {
  const loom_module_t* module = instance->product.module;
  const loom_symbol_ref_t ref = instance->product.kernel;
  if (!module || !loom_symbol_ref_is_valid(ref) || ref.module_id != 0 ||
      ref.symbol_id >= module->symbols.count) {
    return iree_ok_status();
  }
  const loom_op_t* op = module->symbols.entries[ref.symbol_id].defining_op;
  if (op && loom_kernel_def_isa(op)) {
    IREE_RETURN_IF_ERROR(
        loom_kernel_body_summary_build(module, op, arena, &instance->summary));
    instance->has_size =
        instance->summary.valid && loom_kernel_def_static_workgroup_size(
                                       module, op, &instance->workgroup_size);
  }
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_collect_dispatches(
    loom_region_t* region, iree_arena_allocator_t* arena,
    loom_cmd_fusion_site_t** inout_sites, iree_host_size_t* inout_count,
    iree_host_size_t* inout_capacity) {
  loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    // Record top-level dispatches of this block contiguously first so block
    // grouping preserves adjacency order, then recurse into nested regions.
    loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      if (!loom_kernel_dispatch_isa(op)) {
        continue;
      }
      if (*inout_count >= *inout_capacity) {
        const iree_host_size_t old_capacity = *inout_capacity;
        const iree_host_size_t new_capacity =
            old_capacity == 0 ? 64 : old_capacity * 2;
        loom_cmd_fusion_site_t* grown = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, new_capacity, sizeof(*grown), (void**)&grown));
        if (*inout_count != 0) {
          memcpy(grown, *inout_sites, *inout_count * sizeof(*grown));
        }
        *inout_sites = grown;
        *inout_capacity = new_capacity;
      }
      loom_cmd_fusion_site_t* site = &(*inout_sites)[*inout_count];
      memset(site, 0, sizeof(*site));
      site->dispatch_op = op;
      site->block = block;
      site->entry_ref = loom_kernel_dispatch_callee(op);
      site->counts = loom_kernel_dispatch_workgroup_counts(op);
      site->arguments = loom_kernel_dispatch_arguments(op);
      site->workgroup_size = loom_kernel_dispatch_workgroup_size(op);
      site->source_symbol_ordinal = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
      ++(*inout_count);
    }
    loom_block_for_each_op(block, op) {
      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t i = 0; i < op->region_count; ++i) {
        if (regions[i] && regions[i]->block_count != 0) {
          IREE_RETURN_IF_ERROR(loom_cmd_fusion_collect_dispatches(
              regions[i], arena, inout_sites, inout_count, inout_capacity));
        }
      }
    }
  }
  return iree_ok_status();
}

static bool loom_cmd_fusion_lookup_exact(const loom_value_fact_table_t* facts,
                                         loom_value_id_t value_id,
                                         int64_t* out_value) {
  if (!facts || value_id == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  return loom_value_facts_as_exact_i64(
      loom_value_fact_table_lookup(facts, value_id), out_value);
}

static loom_value_id_t loom_cmd_fusion_effective_count(
    const loom_cmd_fusion_site_t* site, uint8_t dimension) {
  if (dimension >= site->counts.count) {
    return LOOM_VALUE_ID_INVALID;
  }
  return site->counts.values[dimension];
}

static bool loom_cmd_fusion_site_counts_are_direct(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_cmd_fusion_site_t* site, uint32_t* out_counts) {
  out_counts[0] = 1;
  out_counts[1] = 1;
  out_counts[2] = 1;
  if (site->counts.count == 0 || site->counts.count > 3) {
    return false;
  }
  for (uint8_t dimension = 0; dimension < 3; ++dimension) {
    const loom_value_id_t value =
        loom_cmd_fusion_effective_count(site, dimension);
    if (value == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    const loom_type_t type = loom_module_value_type(module, value);
    if (!loom_type_is_scalar(type) ||
        loom_type_element_type(type) != LOOM_SCALAR_TYPE_INDEX) {
      return false;
    }
    int64_t exact = 0;
    if (!loom_cmd_fusion_lookup_exact(facts, value, &exact) || exact <= 0 ||
        exact > UINT32_MAX) {
      return false;
    }
    out_counts[dimension] = (uint32_t)exact;
  }
  return true;
}

static iree_status_t loom_cmd_fusion_cache_initialize(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    loom_cmd_fusion_site_t* sites, iree_host_size_t count,
    iree_arena_allocator_t* arena, loom_cmd_launch_fusion_realization_t* stats,
    loom_cmd_fusion_cache_t* cache) {
  if (count > UINT32_MAX || count > IREE_HOST_SIZE_MAX / 4) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many launch sites");
  }
  cache->stats = stats;
  // Every fusion round adds one entry symbol per fused pair and removes two
  // dispatches, so the rounds together add fewer symbols than there are
  // sites; each product may then be adopted as one class.
  if (count > IREE_HOST_SIZE_MAX / 4 ||
      module->symbols.count > IREE_HOST_SIZE_MAX - count) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many launch sites");
  }
  cache->published_capacity = count;
  cache->adopted_classes = 0;
  const iree_host_size_t symbol_capacity = module->symbols.count + count;
  iree_host_size_t capacity = 2;
  while (capacity < 2 * count) {
    capacity *= 2;
  }
  cache->pair_mask = capacity - 1;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, capacity, sizeof(*cache->pairs), (void**)&cache->pairs));
  memset(cache->pairs, 0, capacity * sizeof(*cache->pairs));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_capacity, sizeof(*cache->groups), (void**)&cache->groups));
  memset(cache->groups, 0, symbol_capacity * sizeof(*cache->groups));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*cache->members), (void**)&cache->members));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, 2 * count, sizeof(*cache->classes), (void**)&cache->classes));
  memset(cache->classes, 0, 2 * count * sizeof(*cache->classes));
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (sites[i].has_source) {
      loom_cmd_fusion_group_t* group =
          &cache->groups[sites[i].entry_ref.symbol_id];
      sites[i].member = (uint32_t)group->count++;
    }
  }
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
    cache->groups[i].offset = offset;
    offset += cache->groups[i].count;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (!sites[i].has_source) {
      continue;
    }
    const loom_cmd_fusion_group_t* group =
        &cache->groups[sites[i].entry_ref.symbol_id];
    cache->members[group->offset + sites[i].member] =
        (loom_kernel_class_site_t){
            .facts = facts, .argument_values = sites[i].arguments.values};
  }
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_ensure_site_product(
    loom_module_t* module, loom_cmd_fusion_cache_t* cache,
    const loom_cmd_launch_fusion_source_t* source,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* arena,
    iree_allocator_t host_allocator, loom_cmd_fusion_site_t* site) {
  if (site->instance) {
    return iree_ok_status();
  }
  loom_cmd_fusion_group_t* group = &cache->groups[site->entry_ref.symbol_id];
  if (!group->published) {
    loom_cmd_fusion_capture_t capture = {
        .classes = cache->classes + group->offset,
        .capacity = group->count,
        .arena = arena,
        .diagnostics = diagnostic_emitter,
        .block_pool = block_pool,
        .allocator = host_allocator};
    IREE_RETURN_IF_ERROR(source->provider.publish(
        source->provider.user_data, source->environment,
        site->source_symbol_ordinal, module, cache->members + group->offset,
        group->count, &source->collection_options,
        (loom_kernel_request_sink_t){.publish = loom_cmd_fusion_capture_publish,
                                     .user_data = &capture},
        arena, &group->ordinals));
    group->published = true;
    ++cache->stats->source_groups;
    cache->stats->source_classes += capture.count;
    if (group->ordinals) {
      for (iree_host_size_t i = 0; i < group->count; ++i) {
        if (group->ordinals[i] >= capture.count) {
          return iree_make_status(IREE_STATUS_INTERNAL,
                                  "unpublished kernel class");
        }
      }
    }
  }
  if (!group->ordinals) {
    return iree_ok_status();
  }
  site->class_id = (uint32_t)(group->offset + group->ordinals[site->member]);
  site->instance = &cache->classes[site->class_id];
  site->summary = site->instance->summary;
  site->workgroup_size_static = site->instance->workgroup_size;
  site->has_static_workgroup_size = site->instance->has_size;
  return iree_ok_status();
}

static uint32_t loom_cmd_fusion_forward_hash(
    const loom_kernel_forward_binding_t* bindings, uint16_t count) {
  uint32_t hash = 2166136261u;
  for (uint16_t i = 0; i < count; ++i) {
    const uint32_t values[] = {bindings[i].producer_ordinal,
                               bindings[i].consumer_ordinal,
                               bindings[i].producer_parameter,
                               bindings[i].consumer_parameter,
                               (uint32_t)bindings[i].layout_hash,
                               (uint32_t)(bindings[i].layout_hash >> 32)};
    for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(values); ++j) {
      hash = (hash ^ values[j]) * 16777619u;
    }
  }
  return hash;
}

static loom_cmd_fusion_pair_slot_t* loom_cmd_fusion_cache_slot(
    loom_cmd_fusion_cache_t* cache, const loom_cmd_fusion_site_t* a,
    const loom_cmd_fusion_site_t* b, loom_kernel_launch_fusion_kind_t kind,
    loom_kernel_exchange_t exchange, uint32_t forward_hash,
    uint32_t shared_hash, bool elide_stores, bool local_intermediate,
    const uint32_t x[3], const uint32_t y[3]) {
  // Class identity includes the bound target, all scalar and layout facts,
  // predicates and the static workgroup size. No hash is used as identity.
  const uint32_t key[] = {a->entry_ref.symbol_id,
                          a->class_id,
                          b->entry_ref.symbol_id,
                          b->class_id,
                          kind,
                          exchange,
                          forward_hash,
                          // The loads a shared traversal pairs decide the
                          // fused body's shape as much as the forwarded ones.
                          shared_hash,
                          elide_stores ? 1u : 0u,
                          // A private intermediate in workgroup storage is a
                          // different product from one in global memory.
                          local_intermediate ? 1u : 0u,
                          x[0],
                          x[1],
                          x[2],
                          y[0],
                          y[1],
                          y[2]};
  // A key longer than the slot's array would overflow into the slots after it.
  IREE_STATIC_ASSERT_ENUM_EQ(IREE_ARRAYSIZE(key),
                             LOOM_CMD_FUSION_PAIR_KEY_WORDS,
                             "pair key must fit the pair slot");
  uint32_t hash = 2166136261u;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(key); ++i) {
    hash = (hash ^ key[i]) * 16777619u;
  }
  for (iree_host_size_t i = hash;; ++i) {
    loom_cmd_fusion_pair_slot_t* slot = &cache->pairs[i & cache->pair_mask];
    if (!slot->kernel_plus_one) {
      memcpy(slot->key, key, sizeof(key));
      return slot;
    }
    if (!memcmp(key, slot->key, sizeof(key))) {
      return slot;
    }
  }
}

static iree_status_t loom_cmd_fusion_build_index_constant(
    loom_builder_t* builder, int64_t value, loom_location_id_t location,
    loom_value_id_t* out_value) {
  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(value), loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      location, &constant_op));
  *out_value = loom_index_constant_result(constant_op);
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_reserve_symbol(
    loom_module_t* module, const char* prefix, uint32_t* next_name,
    loom_symbol_ref_t* out_symbol) {
  *out_symbol = loom_symbol_ref_null();
  char text[96];
  while (true) {
    iree_snprintf(text, sizeof(text), "%s%u", prefix, (*next_name)++);
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module, iree_make_cstring_view(text), &name_id));
    if (loom_module_find_symbol(module, name_id) != LOOM_SYMBOL_ID_INVALID) {
      continue;
    }
    loom_symbol_id_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_add_symbol(module, name_id, &symbol_id));
    *out_symbol = (loom_symbol_ref_t){
        .module_id = 0,
        .symbol_id = symbol_id,
    };
    return iree_ok_status();
  }
}

static iree_status_t loom_cmd_fusion_deduplicate_source_symbols(
    loom_module_t* target_module, loom_module_t* source_module,
    uint32_t* next_name) {
  for (iree_host_size_t i = 0; i < source_module->symbols.count; ++i) {
    const loom_symbol_t* symbol = &source_module->symbols.entries[i];
    if (symbol->defining_op == NULL ||
        loom_link_symbol_is_declaration(symbol) ||
        !loom_link_symbol_has_global_identity(source_module, symbol)) {
      continue;
    }
    const iree_string_view_t name =
        loom_string_table_get(&source_module->strings, symbol->name_id);
    const loom_string_id_t existing =
        loom_module_lookup_string(target_module, name);
    if (existing == LOOM_STRING_ID_INVALID) {
      continue;
    }
    char suffix[32];
    while (true) {
      iree_snprintf(suffix, sizeof(suffix), "$fuse%u", (*next_name)++);
      char text[512];
      const iree_host_size_t prefix_length =
          name.size < sizeof(text) - sizeof(suffix)
              ? name.size
              : sizeof(text) - sizeof(suffix);
      memcpy(text, name.data, prefix_length);
      const iree_host_size_t suffix_length = strlen(suffix);
      memcpy(text + prefix_length, suffix, suffix_length);
      const iree_string_view_t candidate =
          iree_make_string_view(text, prefix_length + suffix_length);
      loom_string_id_t fresh_id = LOOM_STRING_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_module_intern_string(source_module, candidate, &fresh_id));
      if (loom_module_find_symbol(source_module, fresh_id) !=
          LOOM_SYMBOL_ID_INVALID) {
        continue;
      }
      source_module->symbols.entries[i].name_id = fresh_id;
      break;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_lookup_kernel_op(
    loom_module_t* module, loom_symbol_ref_t kernel_ref, loom_op_t** out_op) {
  *out_op = NULL;
  if (!loom_symbol_ref_is_valid(kernel_ref) ||
      kernel_ref.symbol_id >= module->symbols.count) {
    return iree_ok_status();
  }
  loom_op_t* op = module->symbols.entries[kernel_ref.symbol_id].defining_op;
  if (op && loom_kernel_def_isa(op)) {
    *out_op = op;
  }
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_build_linked_kernel(
    loom_cmd_fusion_site_t* first, loom_cmd_fusion_site_t* second,
    loom_kernel_launch_fusion_kind_t kind, loom_kernel_exchange_t exchange,
    const loom_kernel_forward_binding_t* bindings, uint16_t binding_count,
    const loom_kernel_forward_binding_t* shared_loads,
    uint16_t shared_load_count, bool elide_stores,
    const loom_kernel_fusion_local_intermediate_t* local_intermediate,
    const uint32_t first_counts[3], const uint32_t second_counts[3],
    loom_module_t* plan_module, iree_arena_block_pool_t* block_pool,
    iree_arena_allocator_t* arena, iree_allocator_t host_allocator,
    uint32_t* next_fusion_name, uint32_t* next_rename_ordinal,
    const uint16_t** out_used_argument_indices,
    uint16_t* out_used_argument_count,
    loom_kernel_class_product_t* out_product) {
  *out_product = (loom_kernel_class_product_t){0};
  *out_used_argument_indices = NULL;
  *out_used_argument_count = 0;
  loom_module_t* module_a = first->instance->product.module;
  loom_module_t* module_b = second->instance->product.module;
  loom_linker_t* linker = NULL;
  IREE_RETURN_IF_ERROR(
      loom_linker_allocate(plan_module->context,
                           &(loom_linker_options_t){
                               .module_name = IREE_SV("launch_fusion"),
                           },
                           block_pool, host_allocator, &linker));

  loom_symbol_ref_t* map_a = NULL;
  loom_symbol_ref_t* map_b = NULL;
  iree_status_t status = iree_ok_status();
  if (module_a->symbols.count != 0) {
    status = iree_arena_allocate_array(arena, module_a->symbols.count,
                                       sizeof(*map_a), (void**)&map_a);
  }
  if (iree_status_is_ok(status) && module_b != module_a &&
      module_b->symbols.count != 0) {
    status = iree_arena_allocate_array(arena, module_b->symbols.count,
                                       sizeof(*map_b), (void**)&map_b);
  }
  if (iree_status_is_ok(status)) {
    status = loom_linker_add_exact_module(
        linker, module_a, loom_linker_selected_symbol_target_list_empty(),
        loom_linker_source_symbol_output_list_empty(),
        (loom_linker_target_symbol_list_t){
            .count = module_a->symbols.count,
            .values = map_a,
        });
  }
  // Resolve collisions only during this synchronous add. The source class
  // must keep its original names for every later pair in the same plan.
  loom_string_id_t* names = NULL;
  if (module_a == module_b) {
    map_b = map_a;
  } else if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(arena, module_b->symbols.count,
                                       sizeof(*names), (void**)&names);
    if (iree_status_is_ok(status)) {
      for (iree_host_size_t i = 0; i < module_b->symbols.count; ++i) {
        names[i] = module_b->symbols.entries[i].name_id;
      }
      status = loom_cmd_fusion_deduplicate_source_symbols(module_a, module_b,
                                                          next_rename_ordinal);
    }
  }
  if (iree_status_is_ok(status) && module_a != module_b) {
    status = loom_linker_add_exact_module(
        linker, module_b, loom_linker_selected_symbol_target_list_empty(),
        loom_linker_source_symbol_output_list_empty(),
        (loom_linker_target_symbol_list_t){
            .count = module_b->symbols.count,
            .values = map_b,
        });
  }
  if (names) {
    for (iree_host_size_t i = 0; i < module_b->symbols.count; ++i) {
      module_b->symbols.entries[i].name_id = names[i];
    }
  }
  const bool linker_rejected = loom_linker_is_rejected(linker);
  loom_module_t* linked_module = NULL;
  if (iree_status_is_ok(status) && !linker_rejected) {
    status = loom_linker_finish(linker, &linked_module);
  }
  loom_linker_free(linker);
  if (!iree_status_is_ok(status) || linked_module == NULL) {
    return status;
  }

  // Map both source kernels into the linked module.
  loom_op_t* kernel_op_a = NULL;
  loom_op_t* kernel_op_b = NULL;
  if (first->instance->product.kernel.symbol_id < module_a->symbols.count) {
    status = loom_cmd_fusion_lookup_kernel_op(
        linked_module, map_a[first->instance->product.kernel.symbol_id],
        &kernel_op_a);
  }
  if (iree_status_is_ok(status) &&
      second->instance->product.kernel.symbol_id < module_b->symbols.count) {
    status = loom_cmd_fusion_lookup_kernel_op(
        linked_module, map_b[second->instance->product.kernel.symbol_id],
        &kernel_op_b);
  }
  if (!iree_status_is_ok(status) || !kernel_op_a || !kernel_op_b) {
    loom_module_free(linked_module);
    return status;
  }

  if (!loom_kernel_fusion_contracts_match(linked_module, kernel_op_a,
                                          kernel_op_b)) {
    loom_module_free(linked_module);
    return iree_ok_status();
  }
  loom_symbol_ref_t fused_ref = loom_symbol_ref_null();
  status = loom_cmd_fusion_reserve_symbol(
      linked_module, "__launch_fusion_kernel_", next_fusion_name, &fused_ref);
  if (iree_status_is_ok(status)) {
    // The bodies carry the plan analysis, whose endpoints identify the
    // accesses that reach a kernel parameter in the linked kernels too.
    const loom_kernel_launch_site_t left = {
        .kernel_def_op = kernel_op_a,
        .body = first->summary,
        .workgroup_size = first->workgroup_size_static,
        .workgroup_count = {first_counts[0], first_counts[1], first_counts[2]},
    };
    const loom_kernel_launch_site_t right = {
        .kernel_def_op = kernel_op_b,
        .body = second->summary,
        .workgroup_size = second->workgroup_size_static,
        .workgroup_count = {second_counts[0], second_counts[1],
                            second_counts[2]},
    };
    const loom_kernel_fusion_options_t options = {
        .kind = kind,
        .exchange = exchange,
        .bindings = bindings,
        .binding_count = binding_count,
        .shared_loads = shared_loads,
        .shared_load_count = shared_load_count,
        .elide_stores = elide_stores,
        .local_intermediate = local_intermediate,
    };
    status = loom_kernel_fusion_build(
        linked_module, &left, &right, &options, fused_ref,
        /*prune_unused_arguments=*/true, out_used_argument_indices,
        out_used_argument_count, arena);
  }

  // Project just the fused kernel closure into a standalone product module.
  loom_module_t* product_module = NULL;
  loom_symbol_ref_t product_kernel = loom_symbol_ref_null();
  if (iree_status_is_ok(status) &&
      fused_ref.symbol_id < linked_module->symbols.count) {
    const iree_string_view_t fused_name = loom_string_table_get(
        &linked_module->strings,
        linked_module->symbols.entries[fused_ref.symbol_id].name_id);
    const loom_module_t* sources[] = {linked_module};
    status = loom_link_materialized_modules(
        sources, IREE_ARRAYSIZE(sources),
        &(loom_link_options_t){
            .module_name = IREE_SV("launch_fusion_product"),
            .root_symbols = {.values = &fused_name, .count = 1},
            .root_target_symbols = {.values = &product_kernel, .count = 1},
        },
        block_pool, host_allocator, &product_module);
  }
  loom_module_free(linked_module);
  if (iree_status_is_ok(status) && product_module != NULL &&
      loom_symbol_ref_is_valid(product_kernel)) {
    *out_product = (loom_kernel_class_product_t){
        .module = product_module,
        .kernel = product_kernel,
    };
  } else {
    if (product_module != NULL) {
      loom_module_free(product_module);
    }
  }
  return status;
}

// Appends a record for one more generated fusion kernel.
static iree_status_t loom_cmd_fusion_append_kernel(
    loom_cmd_launch_fusion_realization_t* out, iree_arena_allocator_t* arena,
    loom_cmd_launch_fusion_kernel_t** out_record) {
  if (out->kernel_count >= out->kernel_capacity) {
    const iree_host_size_t new_capacity =
        out->kernel_capacity == 0 ? 16 : out->kernel_capacity * 2;
    loom_cmd_launch_fusion_kernel_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, new_capacity, sizeof(*grown), (void**)&grown));
    if (out->kernel_count != 0) {
      memcpy(grown, out->kernels, out->kernel_count * sizeof(*grown));
    }
    out->kernels = grown;
    out->kernel_capacity = new_capacity;
  }
  *out_record = &out->kernels[out->kernel_count++];
  **out_record =
      (loom_cmd_launch_fusion_kernel_t){.entry = loom_symbol_ref_null()};
  return iree_ok_status();
}

static iree_status_t loom_cmd_fusion_rewrite_pair(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    loom_rewriter_t* rewriter, loom_cmd_fusion_site_t* first,
    loom_cmd_fusion_site_t* second, loom_kernel_launch_fusion_kind_t kind,
    loom_kernel_exchange_t exchange, const uint32_t first_counts[3],
    const uint32_t second_counts[3], const loom_kernel_class_product_t* product,
    loom_cmd_launch_fusion_kernel_t* reuse,
    const uint16_t* used_argument_indices, uint16_t used_argument_count,
    uint32_t* next_entry_name, loom_cmd_launch_fusion_realization_t* out,
    iree_arena_allocator_t* arena) {
  const loom_location_id_t location = first->dispatch_op->location;

  loom_symbol_ref_t new_entry_ref = loom_symbol_ref_null();
  // A product an earlier round of this plan built keeps its entry; one the
  // session's cache lent gets an entry of this plan.
  if (reuse && loom_symbol_ref_is_valid(reuse->entry)) {
    new_entry_ref = reuse->entry;
  } else {
    IREE_RETURN_IF_ERROR(loom_cmd_fusion_reserve_symbol(
        module, "__launch_fusion_entry_", next_entry_name, &new_entry_ref));
    loom_op_t* existing_entry_op =
        module->symbols.entries[first->entry_ref.symbol_id].defining_op;
    loom_op_t* second_entry_op =
        module->symbols.entries[second->entry_ref.symbol_id].defining_op;
    IREE_ASSERT(loom_kernel_entry_decl_isa(existing_entry_op));
    IREE_ASSERT(loom_kernel_entry_decl_isa(second_entry_op));
    const loom_symbol_ref_t target =
        loom_kernel_entry_decl_target(existing_entry_op);
    const loom_func_like_t existing_entry =
        loom_func_like_cast(module, existing_entry_op);
    loom_kernel_entry_decl_build_flags_t entry_flags = 0;
    if (loom_symbol_ref_is_valid(target)) {
      entry_flags |= LOOM_KERNEL_ENTRY_DECL_BUILD_FLAG_HAS_TARGET;
    }
    const loom_parameterized_attr_array_t requirements =
        loom_func_like_requires(existing_entry);
    if (loom_func_like_has_requires(existing_entry)) {
      entry_flags |= LOOM_KERNEL_ENTRY_DECL_BUILD_FLAG_HAS_REQUIRES;
    }
    const loom_value_slice_t first_decl_args =
        loom_kernel_entry_decl_args(existing_entry_op);
    const loom_value_slice_t second_decl_args =
        loom_kernel_entry_decl_args(second_entry_op);
    loom_type_t* argument_types = NULL;
    if (used_argument_count != 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, used_argument_count, sizeof(*argument_types),
          (void**)&argument_types));
      for (uint16_t i = 0; i < used_argument_count; ++i) {
        const uint16_t index = used_argument_indices[i];
        IREE_ASSERT_LT(index, first_decl_args.count + second_decl_args.count);
        argument_types[i] =
            index < first_decl_args.count
                ? loom_module_value_type(module, first_decl_args.values[index])
                : loom_module_value_type(
                      module,
                      second_decl_args.values[index - first_decl_args.count]);
      }
    }
    // The entry declaration is a module-level symbol definition.
    loom_builder_t module_builder;
    loom_builder_initialize(module, &module->arena, loom_module_block(module),
                            &module_builder);
    loom_op_t* entry_op = NULL;
    IREE_RETURN_IF_ERROR(loom_kernel_entry_decl_build(
        &module_builder, entry_flags, /*retain=*/0, target, new_entry_ref,
        argument_types, used_argument_count, requirements, location,
        &entry_op));
    if (reuse) {
      reuse->entry = new_entry_ref;
    }
  }
  loom_builder_t* builder = &rewriter->builder;
  // Insert the fused dispatch at the second site so values defined in
  // transparent operations between both original sites dominate every operand.
  loom_builder_set_before(builder, second->dispatch_op);

  const uint16_t first_argument_count = first->arguments.count;
  const uint16_t total_arguments =
      first_argument_count + second->arguments.count;
  loom_value_id_t* arguments = NULL;
  if (used_argument_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, used_argument_count, sizeof(*arguments),
        (void**)&arguments));
    for (uint16_t i = 0; i < used_argument_count; ++i) {
      const uint16_t index = used_argument_indices[i];
      IREE_ASSERT_LT(index, total_arguments);
      arguments[i] =
          index < first_argument_count
              ? first->arguments.values[index]
              : second->arguments.values[index - first_argument_count];
    }
  }
  loom_value_id_t* unused_values = NULL;
  uint16_t unused_count = 0;
  if (used_argument_count < total_arguments) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        rewriter->arena, total_arguments - used_argument_count,
        sizeof(*unused_values), (void**)&unused_values));
    uint16_t used_index = 0;
    for (uint16_t i = 0; i < total_arguments; ++i) {
      if (used_index < used_argument_count &&
          used_argument_indices[used_index] == i) {
        ++used_index;
        continue;
      }
      unused_values[unused_count++] =
          i < first_argument_count
              ? first->arguments.values[i]
              : second->arguments.values[i - first_argument_count];
    }
  }

  loom_value_id_t counts[3] = {
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
  };
  // A shared traversal and a fused loop dispatch in the first body's grid.
  if (kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL ||
      exchange == LOOM_KERNEL_EXCHANGE_SHARED_LOAD ||
      exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS) {
    // A fused loop dispatches every workgroup of both launches, so its
    // grid is the larger when one-dimensional grids differ.
    const bool fused_larger =
        exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS &&
        second_counts[0] > first_counts[0];
    const bool had_count[3] = {
        first->counts.count > 0 && !fused_larger,
        first->counts.count > 1,
        first->counts.count > 2,
    };
    for (uint8_t dimension = 0; dimension < 3; ++dimension) {
      if (had_count[dimension]) {
        counts[dimension] = first->counts.values[dimension];
      } else {
        IREE_RETURN_IF_ERROR(loom_cmd_fusion_build_index_constant(
            builder,
            dimension == 0 && fused_larger ? (int64_t)second_counts[0] : 1,
            location, &counts[dimension]));
      }
    }
  } else {
    const uint64_t total_a =
        (uint64_t)first_counts[0] * first_counts[1] * first_counts[2];
    const uint64_t total_b =
        (uint64_t)second_counts[0] * second_counts[1] * second_counts[2];
    const uint64_t total = total_a + total_b;
    if (total > UINT32_MAX) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_cmd_fusion_build_index_constant(
        builder, (int64_t)total, location, &counts[0]));
    IREE_RETURN_IF_ERROR(
        loom_cmd_fusion_build_index_constant(builder, 1, location, &counts[1]));
    IREE_RETURN_IF_ERROR(
        loom_cmd_fusion_build_index_constant(builder, 1, location, &counts[2]));
  }
  (void)facts;

  loom_op_t* new_dispatch = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_dispatch_build(
      builder, new_entry_ref, counts, IREE_ARRAYSIZE(counts), arguments,
      used_argument_count, first->workgroup_size.values,
      first->workgroup_size.count, location, &new_dispatch));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, second->dispatch_op));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, first->dispatch_op));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_erase_dead_intermediates(
      rewriter, unused_values, unused_count));

  if (reuse) {
    reuse->launches_replaced += 2;
    ++out->product_hits;
    return iree_ok_status();
  }
  loom_cmd_launch_fusion_kernel_t* record = NULL;
  IREE_RETURN_IF_ERROR(loom_cmd_fusion_append_kernel(out, arena, &record));
  *record = (loom_cmd_launch_fusion_kernel_t){
      .entry = new_entry_ref,
      .product = *product,
      .used_argument_indices = used_argument_indices,
      .used_argument_count = used_argument_count,
      .launches_replaced = 2,
  };
  return iree_ok_status();
}

static loom_kernel_launch_site_t loom_cmd_fusion_endpoint(
    const loom_cmd_fusion_site_t* site, const uint32_t counts[3]) {
  return (loom_kernel_launch_site_t){
      .launch_op = site->dispatch_op,
      .arguments = site->arguments,
      .body = site->summary,
      .has_static_geometry =
          site->has_static_workgroup_size && !site->workgroup_size.count,
      .workgroup_count = {counts[0], counts[1], counts[2]},
      .workgroup_size = site->workgroup_size_static};
}

static iree_status_t loom_cmd_launch_fusion_evaluate_pair(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_target_facts_t* target_facts, loom_cmd_fusion_site_t* first,
    loom_cmd_fusion_site_t* second, loom_cmd_fusion_cache_t* cache,
    loom_cmd_launch_fusion_source_t const* source,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* arena,
    iree_allocator_t host_allocator, loom_cmd_launch_fusion_realization_t* out,
    loom_cmd_launch_fusion_row_t* row) {
  ++out->candidates_considered;
  *row = (loom_cmd_launch_fusion_row_t){
      .kind = LOOM_KERNEL_LAUNCH_FUSION_NONE,
      .reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE,
      .first_idiom = first->summary.valid ? first->summary.idiom
                                          : LOOM_KERNEL_BODY_IDIOM_UNKNOWN,
      .second_idiom = second->summary.valid ? second->summary.idiom
                                            : LOOM_KERNEL_BODY_IDIOM_UNKNOWN,
      .shape_class = LOOM_CMD_LAUNCH_FUSION_SHAPE_UNKNOWN,
  };

  uint32_t first_counts[3] = {1, 1, 1};
  uint32_t second_counts[3] = {1, 1, 1};
  if (!loom_cmd_fusion_site_counts_are_direct(module, facts, first,
                                              first_counts) ||
      !loom_cmd_fusion_site_counts_are_direct(module, facts, second,
                                              second_counts)) {
    row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH;
    ++out->rejected;
    return iree_ok_status();
  }
  row->first_grid_x = first_counts[0];
  row->first_grid_y = first_counts[1];
  row->first_grid_z = first_counts[2];
  row->second_grid_x = second_counts[0];
  row->second_grid_y = second_counts[1];
  row->second_grid_z = second_counts[2];
  if (!first->has_source || !second->has_source) {
    row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_UNAVAILABLE;
    ++out->rejected;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_cmd_fusion_ensure_site_product(
      module, cache, source, diagnostic_emitter, block_pool, arena,
      host_allocator, first));
  IREE_RETURN_IF_ERROR(loom_cmd_fusion_ensure_site_product(
      module, cache, source, diagnostic_emitter, block_pool, arena,
      host_allocator, second));
  row->first_idiom = first->summary.valid ? first->summary.idiom
                                          : LOOM_KERNEL_BODY_IDIOM_UNKNOWN;
  row->second_idiom = second->summary.valid ? second->summary.idiom
                                            : LOOM_KERNEL_BODY_IDIOM_UNKNOWN;
  const loom_kernel_launch_site_t a =
      loom_cmd_fusion_endpoint(first, first_counts);
  const loom_kernel_launch_site_t b =
      loom_cmd_fusion_endpoint(second, second_counts);
  loom_kernel_launch_fusion_candidate_t candidate;
  loom_kernel_launch_classify_pair(module, facts, &a, &b, &candidate);
  loom_kernel_fusion_decision_t policy_decision;
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_evaluate(
      target_facts, &a, &b, &candidate, &policy_decision));
  row->shape_class = policy_decision.shape_class;
  // The evaluation decides where the intermediate lives; the apply pass only
  // re-classifies the pair, so the decision travels with the row.
  row->local_intermediate = candidate.local_intermediate;
  const loom_kernel_launch_fusion_kind_t kind = candidate.kind;
  row->kind = kind;
  row->scope = candidate.scope;
  row->exchange = candidate.exchange;
  row->structural_hash = policy_decision.structural_hash;
  row->match = policy_decision.match;
  row->forward_count = candidate.forward_count;
  row->shared_projection = candidate.shared_projection;
  row->forwarded_bytes = 0;
  for (uint16_t i = 0; i < candidate.forward_count; ++i) {
    if (row->forwarded_bytes <= UINT64_MAX - candidate.forward[i].byte_count) {
      row->forwarded_bytes += candidate.forward[i].byte_count;
    }
  }
  // A specialized exchange spares the consumer its loads: one per paired
  // load of a shared traversal, otherwise the one forwarded load. The
  // producer write may still be observed elsewhere and is retained by the
  // builder.
  const uint64_t access_lanes =
      b.body.input.vector ? b.body.input.element_count : 1;
  const uint32_t access_width =
      loom_scalar_type_bitwidth(b.body.input.element) / 8;
  uint64_t spared_per_invocation = 0;
  for (uint16_t i = 0; i < candidate.shared_load_count; ++i) {
    const uint64_t bytes = candidate.shared_load[i].byte_count;
    if (spared_per_invocation <= UINT64_MAX - bytes) {
      spared_per_invocation += bytes;
    }
  }
  // A fused loop spares the consumer its activation loads: one per
  // iteration of the trip the two loops share.
  if (row->exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS) {
    spared_per_invocation =
        b.body.contraction_count_known
            ? b.body.contraction_count * b.body.contraction_activation_bytes
            : 0;
  } else if (candidate.shared_load_count == 0 &&
             row->exchange != LOOM_KERNEL_EXCHANGE_MEMORY &&
             b.body.input.index) {
    spared_per_invocation = access_lanes * access_width;
  }
  const uint64_t lanes =
      (uint64_t)b.workgroup_size.x * b.workgroup_size.y * b.workgroup_size.z;
  // Only the workgroups the two launches share run the fused loop, so the
  // spared activation loads are those of the smaller grid.
  const uint64_t first_groups =
      (uint64_t)first_counts[0] * first_counts[1] * first_counts[2];
  const uint64_t second_groups =
      (uint64_t)second_counts[0] * second_counts[1] * second_counts[2];
  const uint64_t spared_groups =
      row->exchange == LOOM_KERNEL_EXCHANGE_FUSED_LOOPS
          ? iree_min(first_groups, second_groups)
          : second_groups;
  if (spared_per_invocation && lanes &&
      spared_groups <= UINT64_MAX / lanes / spared_per_invocation) {
    row->potential_load_bytes_saved =
        spared_groups * lanes * spared_per_invocation;
  }
  // A permuted exchange through workgroup storage stages what a broadcast
  // does.
  const uint64_t scratch =
      (row->exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST ||
       row->exchange == LOOM_KERNEL_EXCHANGE_WORKGROUP_PERMUTE) &&
              access_lanes && access_width &&
              lanes <= UINT64_MAX / access_lanes / access_width
          ? lanes * access_lanes * access_width
          : 0;
  // A vertical fusion separates the two bodies' workgroup storage with a
  // barrier, so the product needs the larger body's storage; a horizontal
  // fusion runs both at once and needs the sum. Exchange scratch is reserved
  // for the product's whole lifetime and always adds to it.
  const uint64_t first_storage = a.body.workgroup_storage_bytes;
  const uint64_t second_storage = b.body.workgroup_storage_bytes;
  const bool vertical = kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL;
  // A private intermediate moved into workgroup storage spans both phases.
  const uint64_t intermediate_storage =
      candidate.local_intermediate ? candidate.intermediate_bytes : 0;
  const uint64_t body_storage =
      (vertical ? iree_max(first_storage, second_storage) : 0) +
      intermediate_storage;
  const bool storage_fits =
      vertical ? body_storage <= UINT64_MAX - scratch
               : first_storage <= UINT64_MAX - second_storage &&
                     first_storage + second_storage <= UINT64_MAX - scratch;
  if (a.body.valid && b.body.valid && !a.body.has_dynamic_workgroup_storage &&
      !b.body.has_dynamic_workgroup_storage && storage_fits) {
    row->storage_known = true;
    row->workgroup_storage_bytes =
        (vertical ? body_storage : first_storage + second_storage) + scratch;
  }
  if ((kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL &&
       source->fusion.disable_vertical) ||
      (kind == LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL &&
       source->fusion.disable_horizontal)) {
    row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DISABLED;
    ++out->rejected;
    return iree_ok_status();
  }
  if (!policy_decision.allowed) {
    row->reason = policy_decision.reason;
    row->provider = iree_string_view_empty();
    ++out->rejected;
    return iree_ok_status();
  }
  row->provider = policy_decision.provider != NULL
                      ? policy_decision.provider->name
                      : iree_string_view_empty();
  row->alternative_provider_count =
      policy_decision.alternative_provider_count <
              LOOM_KERNEL_FUSION_MAX_ALTERNATIVES
          ? policy_decision.alternative_provider_count
          : LOOM_KERNEL_FUSION_MAX_ALTERNATIVES;
  for (uint32_t i = 0; i < row->alternative_provider_count; ++i) {
    row->alternative_providers[i] =
        policy_decision.alternative_providers[i];
  }

  row->expected_savings_ns = policy_decision.expected_savings_ns;
  return iree_ok_status();
}

static iree_status_t loom_cmd_launch_fusion_apply_pair(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    loom_cmd_fusion_site_t* first, loom_cmd_fusion_site_t* second,
    loom_rewriter_t* rewriter, loom_cmd_fusion_cache_t* cache,
    loom_cmd_launch_fusion_product_cache_t* product_cache,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* arena,
    iree_allocator_t host_allocator, uint32_t* next_fusion_name,
    uint32_t* next_entry_name, uint32_t* next_rename_ordinal,
    loom_cmd_launch_fusion_realization_t* out,
    loom_cmd_launch_fusion_row_t* row) {
  const loom_kernel_launch_fusion_kind_t kind = row->kind;
  const uint32_t first_counts[] = {row->first_grid_x, row->first_grid_y,
                                   row->first_grid_z};
  const uint32_t second_counts[] = {row->second_grid_x, row->second_grid_y,
                                    row->second_grid_z};
  const loom_kernel_launch_site_t endpoint_a =
      loom_cmd_fusion_endpoint(first, first_counts);
  const loom_kernel_launch_site_t endpoint_b =
      loom_cmd_fusion_endpoint(second, second_counts);
  loom_kernel_launch_fusion_candidate_t candidate = {0};
  loom_kernel_launch_classify_pair(module, facts, &endpoint_a, &endpoint_b,
                                   &candidate);
  const loom_kernel_forward_binding_t* bindings =
      candidate.legal && candidate.kind == kind &&
              candidate.exchange == row->exchange &&
              candidate.forward_count != 0
          ? candidate.forward
          : NULL;
  const uint16_t binding_count = bindings ? candidate.forward_count : 0;
  const uint32_t forward_hash =
      loom_cmd_fusion_forward_hash(bindings, binding_count);
  // The same acceptance the forward bindings receive: the apply pass must
  // reach the exchange the evaluation decided on.
  const loom_kernel_forward_binding_t* shared_loads =
      candidate.legal && candidate.kind == kind &&
              candidate.exchange == row->exchange &&
              candidate.shared_load_count != 0
          ? candidate.shared_load
          : NULL;
  const uint16_t shared_load_count = shared_loads ? candidate.shared_load_count
                                                  : 0;
  const uint32_t shared_hash =
      loom_cmd_fusion_forward_hash(shared_loads, shared_load_count);
  bool elide_stores = bindings != NULL;
  for (uint16_t i = 0; i < binding_count; ++i) {
    elide_stores &= loom_kernel_launch_forward_is_private(
        module, &endpoint_a, &endpoint_b, &bindings[i]);
  }
  const loom_kernel_fusion_local_intermediate_t local_intermediate = {
      .bytes = candidate.intermediate_bytes,
      .alignment = candidate.intermediate_alignment,
      .producer_argument = candidate.producer_write_argument,
      .consumer_argument = candidate.consumer_read_argument,
  };
  const loom_kernel_fusion_local_intermediate_t* local =
      row->local_intermediate ? &local_intermediate : NULL;
  loom_cmd_fusion_pair_slot_t* slot = loom_cmd_fusion_cache_slot(
      cache, first, second, kind, row->exchange, forward_hash, shared_hash,
      elide_stores, local != NULL, first_counts, second_counts);
  if (elide_stores) {
    uint16_t unique = 0;
    for (uint16_t i = 0; i < binding_count; ++i) {
      bool duplicate = false;
      for (uint16_t j = 0; j < i; ++j) {
        duplicate |=
            bindings[i].producer_ordinal == bindings[j].producer_ordinal;
      }
      unique += !duplicate;
    }
    row->elided_store_count = unique;
  }
  loom_cmd_launch_fusion_kernel_t* reuse =
      slot->kernel_plus_one ? &out->kernels[slot->kernel_plus_one - 1] : NULL;
  loom_kernel_class_product_t fused_product = {0};
  const uint16_t* used_argument_indices = NULL;
  uint16_t used_argument_count = 0;
  uint32_t product_key[LOOM_CMD_FUSION_PRODUCT_KEY_WORDS];
  const bool keyed = loom_cmd_fusion_product_key(
      product_key, first, second, kind, row->exchange, forward_hash,
      shared_hash, elide_stores, local != NULL, first_counts, second_counts);
  if (reuse == NULL && keyed &&
      loom_cmd_fusion_product_take(product_cache, product_key,
                                   &fused_product, &used_argument_indices,
                                   &used_argument_count)) {
    // An earlier plan built this product. This plan records it as a kernel
    // of its own that borrows the product, and the rewrite binds a new
    // entry to it.
    IREE_RETURN_IF_ERROR(loom_cmd_fusion_append_kernel(out, arena, &reuse));
    *reuse = (loom_cmd_launch_fusion_kernel_t){
        .entry = loom_symbol_ref_null(),
        .product = fused_product,
        .borrowed_product = true,
        .session_product = true,
        .used_argument_indices = used_argument_indices,
        .used_argument_count = used_argument_count,
    };
    slot->kernel_plus_one = out->kernel_count;
    fused_product = (loom_kernel_class_product_t){0};
    ++out->session_products;
  }
  if (!reuse) {
    iree_status_t link_status = loom_cmd_fusion_build_linked_kernel(
        first, second, kind, row->exchange, bindings, binding_count,
        shared_loads, shared_load_count, elide_stores, local, first_counts,
        second_counts, module, block_pool,
        arena, host_allocator, next_fusion_name, next_rename_ordinal,
        &used_argument_indices, &used_argument_count, &fused_product);
    if (!iree_status_is_ok(link_status)) {
      loom_kernel_class_product_deinitialize(&fused_product);
      row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_VERIFICATION_FAILED;
      row->elided_store_count = 0;
      ++out->rejected;
      return link_status;
    }
    if (fused_product.module == NULL) {
      row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_VERIFICATION_FAILED;
      row->elided_store_count = 0;
      ++out->rejected;
      return iree_ok_status();
    }
  } else {
    used_argument_indices = reuse->used_argument_indices;
    used_argument_count = reuse->used_argument_count;
  }
  iree_status_t status = loom_cmd_fusion_rewrite_pair(
      module, facts, rewriter, first, second, kind, row->exchange, first_counts,
      second_counts, &fused_product, reuse, used_argument_indices,
      used_argument_count, next_entry_name, out, arena);
  if (!iree_status_is_ok(status)) {
    loom_kernel_class_product_deinitialize(&fused_product);
    return status;
  }
  if (!reuse) {
    slot->kernel_plus_one = out->kernel_count;
    // The product moves into the session's cache for later plans, and the
    // record borrows it back.
    loom_cmd_launch_fusion_kernel_t* built =
        &out->kernels[slot->kernel_plus_one - 1];
    built->borrowed_product = loom_cmd_fusion_product_keep(
        product_cache, product_key, &built->product,
        built->used_argument_indices, built->used_argument_count);
  }
  if (kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL) {
    ++out->vertical_fused;
  } else {
    ++out->horizontal_fused;
  }
  row->kind = kind;
  row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE;
  row->fused = true;
  row->product_id = (uint32_t)slot->kernel_plus_one;
  row->product_reused = reuse != NULL;
  row->launches_saved = 1;
  out->changed = true;
  return iree_ok_status();
}

// Form a single schedule wave only if every pair in it is independent.
// Keep the command order, original dispatch geometry, and both surrounding
// joins. Building the region before transient planning makes simultaneous
// lifetimes visible to the allocator. Do not cross explicit schedule scopes,
// indirect dispatches, other commands, or previously rewritten launches.
static iree_status_t loom_cmd_overlap_independent_dispatches(
    loom_cmd_fusion_site_t* sites, iree_host_size_t count,
    loom_rewriter_t* rewriter, bool* changed) {
  for (iree_host_size_t begin = 0; begin < count;) {
    loom_cmd_fusion_site_t* first = &sites[begin];
    if (first->rewritten || !first->dispatch_op->parent_op ||
        !loom_command_def_isa(first->dispatch_op->parent_op)) {
      ++begin;
      continue;
    }
    iree_host_size_t end = begin + 1;
    while (end < count && end - begin <= LOOM_KERNEL_LAUNCH_MAX_DISTANCE) {
      const uint32_t required = (1u << (end - begin)) - 1u;
      if (sites[end].rewritten ||
          (sites[end].independent_before & required) != required ||
          sites[end - 1].dispatch_op->next_op != sites[end].dispatch_op) {
        break;
      }
      ++end;
    }
    if (end > begin + 1) {
      loom_builder_t* builder = &rewriter->builder;
      const loom_location_id_t location = first->dispatch_op->location;
      loom_builder_set_before(builder, first->dispatch_op);
      loom_op_t* group = NULL;
      IREE_RETURN_IF_ERROR(
          loom_command_concurrent_build(builder, location, &group));
      loom_builder_ip_t outer = loom_builder_enter_region(
          builder, group, loom_command_concurrent_body(group));
      loom_op_t* yield = NULL;
      IREE_RETURN_IF_ERROR(loom_command_yield_build(builder, location, &yield));
      loom_builder_restore(builder, outer);
      for (iree_host_size_t i = begin; i < end; ++i) {
        IREE_RETURN_IF_ERROR(
            loom_rewriter_move_before(rewriter, sites[i].dispatch_op, yield));
        sites[i].overlap_group = (uint32_t)begin + 1;
      }
      *changed = true;
    }
    begin = end;
  }
  return iree_ok_status();
}

// Lets a product of an earlier round stand as the one class of its entry,
// so that a later round can fuse it with its neighbours the way it fuses two
// source kernels. The class borrows the product.
static iree_status_t loom_cmd_fusion_adopt_product(
    loom_cmd_fusion_cache_t* cache, iree_arena_allocator_t* arena,
    loom_cmd_launch_fusion_kernel_t* kernel,
    const loom_cmd_fusion_class_t** out_instance) {
  if (kernel->adopted_class_plus_one == 0) {
    if (cache->adopted_classes >= cache->published_capacity) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "too many fused kernel classes");
    }
    loom_cmd_fusion_class_t* instance =
        &cache->classes[cache->published_capacity + cache->adopted_classes];
    ++cache->adopted_classes;
    instance->product = kernel->product;
    instance->borrowed = true;
    IREE_RETURN_IF_ERROR(loom_cmd_fusion_class_summarize(instance, arena));
    kernel->adopted_class_plus_one =
        (uint32_t)(instance - cache->classes) + 1;
  }
  *out_instance = &cache->classes[kernel->adopted_class_plus_one - 1];
  return iree_ok_status();
}

// Gives every dispatch of a round the class it needs before evaluation. The
// first round resolves indexed sources; a later round lets a dispatch that
// survived keep the class the round before resolved, and adopts the product
// of a dispatch to a fused entry.
static iree_status_t loom_cmd_fusion_resolve_round_sites(
    loom_module_t* module, const loom_cmd_launch_fusion_source_t* source,
    loom_cmd_fusion_cache_t* cache, const loom_cmd_fusion_round_t* previous,
    loom_cmd_launch_fusion_realization_t* out, loom_cmd_fusion_round_t* round,
    iree_arena_allocator_t* arena) {
  for (iree_host_size_t i = 0; i < round->site_count; ++i) {
    loom_cmd_fusion_site_t* site = &round->sites[i];
    if (!loom_symbol_ref_is_valid(site->entry_ref) ||
        site->entry_ref.module_id != 0 ||
        site->entry_ref.symbol_id >= module->symbols.count) {
      continue;
    }
    const loom_op_t* entry_op =
        module->symbols.entries[site->entry_ref.symbol_id].defining_op;
    if (!entry_op || !loom_kernel_entry_decl_isa(entry_op)) {
      continue;
    }
    if (previous == NULL) {
      if (site->entry_ref.symbol_id >= source->source_definition_count) {
        continue;
      }
      const iree_host_size_t source_ordinal =
          source->source_definitions[site->entry_ref.symbol_id];
      if (source_ordinal == LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL) {
        continue;
      }
      site->source_symbol_ordinal = source_ordinal;
      site->has_source = true;
      continue;
    }
    loom_cmd_fusion_site_t* earlier = NULL;
    for (iree_host_size_t j = 0; j < previous->site_count; ++j) {
      if (!previous->sites[j].rewritten &&
          previous->sites[j].dispatch_op == site->dispatch_op) {
        earlier = &previous->sites[j];
        break;
      }
    }
    if (earlier != NULL) {
      if (earlier->has_source) {
        site->source_symbol_ordinal = earlier->source_symbol_ordinal;
        site->has_source = true;
        // A site no pair reached in the round before has no class yet and
        // resolves it through its published group as in the first round.
        site->member = earlier->member;
        site->class_id = earlier->class_id;
        site->instance = earlier->instance;
        site->summary = earlier->summary;
        site->has_static_workgroup_size = earlier->has_static_workgroup_size;
        site->workgroup_size_static = earlier->workgroup_size_static;
      }
      continue;
    }
    for (iree_host_size_t k = 0; k < out->kernel_count; ++k) {
      loom_cmd_launch_fusion_kernel_t* kernel = &out->kernels[k];
      if (kernel->entry.symbol_id != site->entry_ref.symbol_id) {
        continue;
      }
      const loom_cmd_fusion_class_t* instance = NULL;
      IREE_RETURN_IF_ERROR(
          loom_cmd_fusion_adopt_product(cache, arena, kernel, &instance));
      site->has_source = true;
      site->class_id = (uint32_t)(instance - cache->classes);
      site->instance = instance;
      site->summary = instance->summary;
      site->has_static_workgroup_size = instance->has_size;
      site->workgroup_size_static = instance->workgroup_size;
      break;
    }
  }
  return iree_ok_status();
}
// Collects the dispatches of every command body as they stand now.
static iree_status_t loom_cmd_fusion_collect_round(
    loom_module_t* module, loom_op_t* const* roots,
    iree_host_size_t root_count, iree_arena_allocator_t* arena,
    loom_cmd_fusion_round_t* round) {
  iree_host_size_t site_capacity = 0;
  for (iree_host_size_t i = 0; i < root_count; ++i) {
    const loom_func_like_t function = loom_func_like_cast(module, roots[i]);
    if (!loom_func_like_isa(function)) {
      continue;
    }
    loom_region_t* body = loom_func_like_body(function);
    if (!body) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_cmd_fusion_collect_dispatches(
        body, arena, &round->sites, &round->site_count, &site_capacity));
  }
  return iree_ok_status();
}

// Evaluates one candidate site pair and fills its report row. Contract
// mismatches are rejected before body materialization; all other pairs pass
// through the shared policy evaluator.
static iree_status_t loom_cmd_fusion_evaluate_site_pair(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    loom_symbol_fact_table_t* symbol_facts,
    loom_cmd_fusion_cache_t* cache,
    const loom_cmd_launch_fusion_source_t* source,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* scratch_arena,
    iree_allocator_t host_allocator,
    loom_cmd_launch_fusion_realization_t* out_realization,
    loom_cmd_fusion_site_t* first, loom_cmd_fusion_site_t* second,
    uint32_t first_site, uint32_t second_site,
    loom_cmd_launch_fusion_row_t* row) {
  *row = (loom_cmd_launch_fusion_row_t){0};
  const loom_target_facts_t* target_facts = NULL;
  if (first->has_source && second->has_source) {
    const loom_op_t* lhs =
        module->symbols.entries[first->entry_ref.symbol_id].defining_op;
    const loom_op_t* rhs =
        module->symbols.entries[second->entry_ref.symbol_id].defining_op;
    if (!loom_kernel_fusion_contracts_match(module, lhs, rhs)) {
      row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH;
      ++out_realization->candidates_considered;
      ++out_realization->rejected;
    } else {
      const loom_symbol_ref_t target = loom_kernel_entry_decl_target(lhs);
      if (loom_symbol_ref_is_valid(target)) {
        const loom_symbol_facts_base_t* base = NULL;
        IREE_RETURN_IF_ERROR(loom_symbol_fact_table_lookup_ref(
            symbol_facts, module, target, &base));
        const loom_target_symbol_facts_t* sf =
            loom_target_symbol_facts_cast(base);
        if (sf) {
          target_facts = sf->projection;
        }
      }
    }
  }
  if (row->reason == LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE) {
    IREE_RETURN_IF_ERROR(loom_cmd_launch_fusion_evaluate_pair(
        module, facts, target_facts, first, second, cache, source,
        diagnostic_emitter, block_pool, scratch_arena, host_allocator,
        out_realization, row));
  }
  row->first_site = first_site;
  row->second_site = second_site;
  row->first_entry = first->entry_ref.symbol_id;
  row->second_entry = second->entry_ref.symbol_id;
  return iree_ok_status();
}

// Appends a row with arena-backed doubling storage. Old arrays remain in the
// scratch arena until the pass completes.
static iree_status_t loom_cmd_fusion_append_row(
    iree_arena_allocator_t* arena, loom_cmd_launch_fusion_row_t** rows,
    iree_host_size_t* count, iree_host_size_t* capacity,
    const loom_cmd_launch_fusion_row_t* row) {
  if (*count == *capacity) {
    const iree_host_size_t new_capacity = *capacity ? *capacity * 2 : 64;
    if (new_capacity < *capacity ||
        new_capacity > SIZE_MAX / sizeof(**rows)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "fusion region row capacity overflow");
    }
    loom_cmd_launch_fusion_row_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, new_capacity, sizeof(*grown), (void**)&grown));
    if (*count) {
      memcpy(grown, *rows, *count * sizeof(*grown));
    }
    *rows = grown;
    *capacity = new_capacity;
  }
  (*rows)[(*count)++] = *row;
  return iree_ok_status();
}

// Chooses non-overlapping pair intervals by total expected savings across the
// complete site range. Rows crossing a non-transparent gap were never
// generated; this DP therefore solves each transparent region jointly with
// the rest of the block without sharing endpoints across pairs.
static iree_status_t loom_cmd_fusion_plan_region(
    const loom_cmd_launch_fusion_row_t* rows, iree_host_size_t row_count,
    uint32_t site_count, iree_arena_allocator_t* arena,
    loom_kernel_fusion_edge_t* edges) {
  if (row_count == 0) {
    return iree_ok_status();
  }
  iree_host_size_t* offsets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, (iree_host_size_t)site_count + 1, sizeof(*offsets),
      (void**)&offsets));
  memset(offsets, 0, ((iree_host_size_t)site_count + 1) * sizeof(*offsets));
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    IREE_ASSERT_LT(rows[i].second_site, site_count);
    ++offsets[rows[i].second_site + 1];
  }
  for (uint32_t i = 0; i < site_count; ++i) {
    offsets[i + 1] += offsets[i];
  }
  iree_host_size_t* order = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, row_count, sizeof(*order), (void**)&order));
  iree_host_size_t* cursor = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, site_count, sizeof(*cursor), (void**)&cursor));
  memcpy(cursor, offsets, site_count * sizeof(*cursor));
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    const uint32_t end = rows[i].second_site;
    order[cursor[end]++] = i;
    edges[i] = (loom_kernel_fusion_edge_t){
        .first_site = rows[i].first_site,
        .second_site = end,
        .expected_savings_ns = rows[i].expected_savings_ns,
    };
  }
  // packed edge predecessor bytes are sized by the adjacency window; this
  // solver uses its own choice table and writes only |selected|.
  uint64_t* scores = NULL;
  int64_t* choice = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, (iree_host_size_t)site_count + 1, sizeof(*scores),
      (void**)&scores));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, (iree_host_size_t)site_count + 1, sizeof(*choice),
      (void**)&choice));
  scores[0] = 0;
  choice[0] = -1;
  for (uint32_t end = 0; end < site_count; ++end) {
    const uint32_t pos = end + 1;
    scores[pos] = scores[pos - 1];
    choice[pos] = -1;
    for (iree_host_size_t at = offsets[end]; at < offsets[end + 1]; ++at) {
      const iree_host_size_t row_index = order[at];
      const loom_cmd_launch_fusion_row_t* row = &rows[row_index];
      if (row->reason != LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE ||
          row->expected_savings_ns == 0) {
        continue;
      }
      const uint64_t gain =
          scores[row->first_site] + row->expected_savings_ns;
      if (gain > scores[pos]) {
        scores[pos] = gain;
        choice[pos] = (int64_t)row_index;
      }
    }
  }
  uint32_t pos = site_count;
  while (pos > 0) {
    const int64_t row_index = choice[pos];
    if (row_index < 0) {
      --pos;
      continue;
    }
    edges[row_index].selected = true;
    pos = rows[row_index].first_site;
  }
  return iree_ok_status();
}

iree_status_t loom_cmd_launch_fusion_realize(
    loom_module_t* module, loom_op_t* const* root_ops,
    iree_host_size_t root_count, const loom_value_fact_table_t* facts,
    const loom_cmd_launch_fusion_source_t* source,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_arena_allocator_t* scratch_arena,
    iree_allocator_t host_allocator, bool* out_valid,
    loom_cmd_launch_fusion_realization_t* out_realization) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(facts);
  IREE_ASSERT_ARGUMENT(scratch_arena);
  IREE_ASSERT_ARGUMENT(out_valid);
  IREE_ASSERT_ARGUMENT(out_realization);
  *out_realization = (loom_cmd_launch_fusion_realization_t){0};
  *out_valid = true;
  if (root_count == 0 || source == NULL || source->provider.publish == NULL ||
      source->environment == NULL || source->source_definitions == NULL) {
    return iree_ok_status();
  }
  loom_op_t** unique_roots = NULL;
  iree_host_size_t unique_root_count = 0;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      scratch_arena, root_count, sizeof(*unique_roots), (void**)&unique_roots));
  for (iree_host_size_t i = 0; i < root_count; ++i) {
    bool duplicate = false;
    for (iree_host_size_t j = 0; j < unique_root_count; ++j) {
      if (unique_roots[j] == root_ops[i]) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      unique_roots[unique_root_count++] = root_ops[i];
    }
  }
  // Rounds of pair fusion. The first sees the plan as authored; each later
  // one sees the fused dispatches of the round before beside whatever that
  // round left alone.
  loom_cmd_fusion_round_t* rounds = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      scratch_arena, LOOM_CMD_FUSION_MAX_ROUNDS, sizeof(*rounds),
      (void**)&rounds));
  memset(rounds, 0, LOOM_CMD_FUSION_MAX_ROUNDS * sizeof(*rounds));
  loom_cmd_fusion_cache_t cache = {0};
  loom_symbol_fact_table_t symbol_facts;
  loom_symbol_fact_table_initialize(&symbol_facts, scratch_arena);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, scratch_arena);
  uint32_t next_fusion_name = 0;
  uint32_t next_entry_name = 0;
  uint32_t next_rename_ordinal = 0;
  // |round_count| counts rounds as they begin: a round that fuses nothing
  // ends the loop by breaking, and its sites and rows are the ones that
  // describe the plan as it finally stands.
  iree_host_size_t round_count = 0;
  iree_status_t status = iree_ok_status();
  while (round_count < LOOM_CMD_FUSION_MAX_ROUNDS &&
         iree_status_is_ok(status)) {
    loom_cmd_fusion_round_t* round = &rounds[round_count++];
    const bool first_round = round_count == 1;
    status = loom_cmd_fusion_collect_round(module, unique_roots,
                                           unique_root_count, scratch_arena,
                                           round);
    if (!iree_status_is_ok(status)) {
      break;
    }
    loom_cmd_fusion_site_t* sites = round->sites;
    const iree_host_size_t site_count = round->site_count;
    if (first_round) {
      out_realization->sites_visited = (int64_t)site_count;
    }
    if (site_count == 0) {
      break;
    }
    status = loom_cmd_fusion_resolve_round_sites(
        module, source, &cache, first_round ? NULL : &rounds[round_count - 2],
        out_realization, round, scratch_arena);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (first_round) {
      status = loom_cmd_fusion_cache_initialize(
          module, facts, sites, site_count, scratch_arena, out_realization,
          &cache);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    // Mark transparent gaps first. Dependence proofs below determine which
    // earlier dispatches may move across an intervening dispatch.
    if (site_count > UINT32_MAX / LOOM_KERNEL_LAUNCH_MAX_DISTANCE) {
      status =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "dispatch window exceeds site ordinal capacity");
      break;
    }
    bool* gaps = NULL;
    status = iree_arena_allocate_array(scratch_arena, site_count,
                                       sizeof(*gaps), (void**)&gaps);
    if (!iree_status_is_ok(status)) {
      break;
    }
    memset(gaps, 0, site_count * sizeof(*gaps));
    iree_host_size_t pair_capacity = 0;
    for (iree_host_size_t block_cursor = 0; block_cursor < site_count;) {
      const loom_block_t* block = sites[block_cursor].block;
      iree_host_size_t block_end = block_cursor;
      while (block_end < site_count && sites[block_end].block == block) {
        ++block_end;
      }
      uint32_t previous = UINT32_MAX;
      for (uint32_t ordinal = (uint32_t)block_cursor;
           ordinal < (uint32_t)block_end; ++ordinal) {
        if (previous != UINT32_MAX) {
          bool transparent = true;
          for (const loom_op_t* op = sites[previous].dispatch_op->next_op;
               op != NULL && op != sites[ordinal].dispatch_op;
               op = op->next_op) {
            if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
              continue;
            }
            if (op->region_count != 0 || op->successor_count != 0 ||
                loom_func_call_isa(op)) {
              transparent = false;
              break;
            }
            if (loom_buffer_alloca_isa(op) || loom_view_alloca_isa(op)) {
              continue;
            }
            const loom_trait_flags_t traits =
                loom_op_effective_traits(module, op);
            if (iree_any_bit_set(
                    traits,
                    LOOM_TRAIT_READS_MEMORY | LOOM_TRAIT_WRITES_MEMORY |
                        LOOM_TRAIT_UNKNOWN_EFFECTS |
                        LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_MEMORY_FENCE |
                        LOOM_TRAIT_CONVERGENT |
                        LOOM_TRAIT_OBSERVABLE_EFFECT |
                        LOOM_TRAIT_TERMINATOR)) {
              transparent = false;
              break;
            }
          }
          if (transparent) {
            gaps[ordinal] = true;
            pair_capacity += LOOM_KERNEL_LAUNCH_MAX_DISTANCE;
          }
        }
        previous = ordinal;
      }
      block_cursor = block_end;
    }
    if (!pair_capacity) {
      break;
    }
    loom_kernel_fusion_edge_t* edges = NULL;
    loom_cmd_launch_fusion_row_t* rows = NULL;
    iree_host_size_t row_count = 0;
    if (!source->fusion.region_wide) {
      status = iree_arena_allocate_array(scratch_arena, pair_capacity,
                                         sizeof(*edges), (void**)&edges);
      if (iree_status_is_ok(status)) {
        status = iree_arena_allocate_array(scratch_arena, pair_capacity,
                                           sizeof(*round->rows),
                                           (void**)&round->rows);
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      rows = round->rows;
      uint32_t independent = 0;
      for (uint32_t end = 1;
           end < site_count && iree_status_is_ok(status); ++end) {
        const uint32_t window =
            loom_kernel_launch_window_advance(independent, gaps[end]);
        independent = 0;
        for (uint32_t d = 1;
             d <= LOOM_KERNEL_LAUNCH_MAX_DISTANCE &&
             iree_status_is_ok(status);
             ++d) {
          const uint32_t bit = 1u << (d - 1);
          if (!(window & bit)) {
            continue;
          }
          loom_cmd_fusion_site_t* first = &sites[end - d];
          loom_cmd_fusion_site_t* second = &sites[end];
          loom_cmd_launch_fusion_row_t row = {0};
          status = loom_cmd_fusion_evaluate_site_pair(
              module, facts, &symbol_facts, &cache, source,
              diagnostic_emitter, block_pool, scratch_arena, host_allocator,
              out_realization, first, second, end - d, end, &row);
          if (!iree_status_is_ok(status)) {
            break;
          }
          if (row.scope == LOOM_KERNEL_DEPENDENCY_INDEPENDENT) {
            independent |= bit;
            second->independent_before |= bit;
          }
          edges[row_count] = (loom_kernel_fusion_edge_t){
              .first_site = row.first_site,
              .second_site = row.second_site,
              .expected_savings_ns = row.expected_savings_ns};
          rows[row_count++] = row;
        }
      }
    } else {
      iree_host_size_t row_capacity = 0;
      for (uint32_t region_begin = 0;
           region_begin < site_count && iree_status_is_ok(status);) {
        uint32_t region_end = region_begin + 1;
        while (region_end < site_count && gaps[region_end]) {
          ++region_end;
        }
        for (uint32_t first_site = region_begin;
             first_site + 1 < region_end && iree_status_is_ok(status);
             ++first_site) {
          bool can_pass_intervening = true;
          for (uint32_t second_site = first_site + 1;
               second_site < region_end &&
               can_pass_intervening && iree_status_is_ok(status);
               ++second_site) {
            loom_cmd_fusion_site_t* first = &sites[first_site];
            loom_cmd_fusion_site_t* second = &sites[second_site];
            loom_cmd_launch_fusion_row_t row = {0};
            status = loom_cmd_fusion_evaluate_site_pair(
                module, facts, &symbol_facts, &cache, source,
                diagnostic_emitter, block_pool, scratch_arena, host_allocator,
                out_realization, first, second, first_site, second_site, &row);
            if (!iree_status_is_ok(status)) {
              break;
            }
            status = loom_cmd_fusion_append_row(scratch_arena, &rows,
                                                &row_count, &row_capacity,
                                                &row);
            if (row.scope != LOOM_KERNEL_DEPENDENCY_INDEPENDENT) {
              can_pass_intervening = false;
            }
          }
        }
        region_begin = region_end;
      }
      if (iree_status_is_ok(status)) {
        status = iree_arena_allocate_array(scratch_arena, row_count,
                                           sizeof(*edges), (void**)&edges);
      }
      if (iree_status_is_ok(status)) {
        round->rows = rows;
      }
      if (iree_status_is_ok(status)) {
        status = loom_cmd_fusion_plan_region(
            rows, row_count, (uint32_t)site_count, scratch_arena, edges);
      }
    }
    if (iree_status_is_ok(status) && !source->fusion.region_wide) {
      loom_kernel_fusion_plan_pairs(edges, row_count);
    }
    for (iree_host_size_t i = 0; i < row_count && iree_status_is_ok(status);
         ++i) {
      loom_cmd_launch_fusion_row_t* row = &rows[i];
      if (row->reason != LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE) {
        continue;
      }
      if (!edges[i].selected) {
        row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OVERLAP;
        ++out_realization->rejected;
      } else if (source->fusion.analyze_only) {
        row->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_ANALYSIS_ONLY;
      } else {
        status = loom_cmd_launch_fusion_apply_pair(
            module, facts, &sites[row->first_site], &sites[row->second_site],
            &rewriter, &cache, source->fusion.product_cache, block_pool,
            scratch_arena, host_allocator, &next_fusion_name,
            &next_entry_name, &next_rename_ordinal, out_realization, row);
        if (row->fused) {
          sites[row->first_site].rewritten = true;
          sites[row->second_site].rewritten = true;
          ++round->fused_pairs;
        }
      }
    }
    round->row_count = row_count;
    if (round->fused_pairs == 0) {
      break;
    }
  }
  out_realization->rounds = (uint32_t)round_count;
  const loom_cmd_fusion_round_t* last =
      round_count != 0 ? &rounds[round_count - 1] : NULL;
  // A round's sites predate its own rewrites. When the last round fused
  // something, the dispatches are collected once more so that the steps
  // below see the plan as it finally stands.
  loom_cmd_fusion_round_t final_round = {0};
  if (iree_status_is_ok(status) && last != NULL && last->fused_pairs != 0) {
    status = loom_cmd_fusion_collect_round(module, unique_roots,
                                           unique_root_count, scratch_arena,
                                           &final_round);
    last = &final_round;
  }
  if (iree_status_is_ok(status) && last != NULL &&
      source->fusion.overlap_independent && !source->fusion.analyze_only) {
    status = loom_cmd_overlap_independent_dispatches(
        last->sites, last->site_count, &rewriter, &out_realization->changed);
    // The waves describe the dispatches as they finally stand, so only the
    // last round's rows can name them.
    for (iree_host_size_t i = 0; i < last->row_count; ++i) {
      loom_cmd_launch_fusion_row_t* row = &last->rows[i];
      const uint32_t group = last->sites[row->first_site].overlap_group;
      row->same_wave =
          group && group == last->sites[row->second_site].overlap_group;
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  if (cache.classes != NULL) {
    for (iree_host_size_t i = 0;
         i < cache.published_capacity + cache.adopted_classes; ++i) {
      if (!cache.classes[i].borrowed) {
        loom_kernel_class_product_deinitialize(&cache.classes[i].product);
      }
    }
  }
  // The report keeps every round's rows. Site ordinals of a round count the
  // sites of the rounds before it, so they stay unique within the plan.
  iree_host_size_t row_total = 0;
  for (iree_host_size_t i = 0; i < round_count; ++i) {
    row_total += rounds[i].row_count;
  }
  if (iree_status_is_ok(status) && row_total != 0) {
    status = iree_arena_allocate_array(scratch_arena, row_total,
                                       sizeof(*out_realization->rows),
                                       (void**)&out_realization->rows);
    if (iree_status_is_ok(status)) {
      uint32_t site_base = 0;
      for (iree_host_size_t i = 0; i < round_count; ++i) {
        memcpy(out_realization->rows + out_realization->row_count,
               rounds[i].rows, rounds[i].row_count * sizeof(*rounds[i].rows));
        for (iree_host_size_t r = 0; r < rounds[i].row_count; ++r) {
          loom_cmd_launch_fusion_row_t* row =
              &out_realization->rows[out_realization->row_count + r];
          row->first_site += site_base;
          row->second_site += site_base;
        }
        out_realization->row_count += rounds[i].row_count;
        site_base += (uint32_t)rounds[i].site_count;
      }
      out_realization->row_capacity = row_total;
    }
  }
  // A product that a later round fused again is dispatched by nothing. It is
  // not compiled or shipped, and the rows that produced it say so.
  if (iree_status_is_ok(status) && last != NULL &&
      out_realization->kernel_count != 0) {
    uint32_t* product_by_symbol = NULL;
    uint32_t* renumbered = NULL;
    bool* dispatched = NULL;
    status = iree_arena_allocate_array(scratch_arena, module->symbols.count,
                                       sizeof(*product_by_symbol),
                                       (void**)&product_by_symbol);
    if (iree_status_is_ok(status)) {
      status = iree_arena_allocate_array(
          scratch_arena, out_realization->kernel_count, sizeof(*renumbered),
          (void**)&renumbered);
    }
    if (iree_status_is_ok(status)) {
      status = iree_arena_allocate_array(
          scratch_arena, out_realization->kernel_count, sizeof(*dispatched),
          (void**)&dispatched);
    }
    if (iree_status_is_ok(status)) {
      memset(product_by_symbol, 0,
             module->symbols.count * sizeof(*product_by_symbol));
      memset(dispatched, 0,
             out_realization->kernel_count * sizeof(*dispatched));
      for (iree_host_size_t k = 0; k < out_realization->kernel_count; ++k) {
        const loom_symbol_ref_t entry = out_realization->kernels[k].entry;
        if (loom_symbol_ref_is_valid(entry) && entry.module_id == 0 &&
            entry.symbol_id < module->symbols.count) {
          product_by_symbol[entry.symbol_id] = (uint32_t)k + 1;
        }
      }
      for (iree_host_size_t i = 0; i < last->site_count; ++i) {
        const loom_symbol_ref_t entry = last->sites[i].entry_ref;
        if (loom_symbol_ref_is_valid(entry) && entry.module_id == 0 &&
            entry.symbol_id < module->symbols.count) {
          const uint32_t product = product_by_symbol[entry.symbol_id];
          if (product != 0) {
            dispatched[product - 1] = true;
          }
        }
      }
      iree_host_size_t kept = 0;
      for (iree_host_size_t k = 0; k < out_realization->kernel_count; ++k) {
        if (!dispatched[k]) {
          if (!out_realization->kernels[k].borrowed_product) {
            loom_kernel_class_product_deinitialize(
                &out_realization->kernels[k].product);
          }
          renumbered[k] = 0;
          continue;
        }
        renumbered[k] = (uint32_t)kept + 1;
        if (kept != k) {
          out_realization->kernels[kept] = out_realization->kernels[k];
        }
        ++kept;
      }
      out_realization->kernel_count = kept;
      out_realization->session_products = 0;
      for (iree_host_size_t k = 0; k < kept; ++k) {
        out_realization->session_products +=
            out_realization->kernels[k].session_product;
      }
      for (iree_host_size_t i = 0; i < out_realization->row_count; ++i) {
        loom_cmd_launch_fusion_row_t* row = &out_realization->rows[i];
        if (row->product_id != 0) {
          row->product_id = renumbered[row->product_id - 1];
        }
      }
    }
  }
  if (iree_status_is_ok(status) && out_realization->changed) {
    out_realization->symbol_count = module->symbols.count;
    if (out_realization->symbol_count != 0) {
      status = iree_arena_allocate_array(
          scratch_arena, out_realization->symbol_count,
          sizeof(*out_realization->kernel_by_symbol),
          (void**)&out_realization->kernel_by_symbol);
      if (iree_status_is_ok(status)) {
        memset(out_realization->kernel_by_symbol, 0,
               out_realization->symbol_count *
                   sizeof(*out_realization->kernel_by_symbol));
        for (iree_host_size_t i = 0; i < out_realization->kernel_count; ++i) {
          const loom_cmd_launch_fusion_kernel_t* kernel =
              &out_realization->kernels[i];
          if (loom_symbol_ref_is_valid(kernel->entry) &&
              kernel->entry.symbol_id < out_realization->symbol_count) {
            out_realization->kernel_by_symbol[kernel->entry.symbol_id] = kernel;
          }
        }
      }
    }
    if (!iree_status_is_ok(status)) {
      // Roll back products on allocation failure.
      loom_cmd_launch_fusion_realization_deinitialize(out_realization);
    }
  } else if (!iree_status_is_ok(status)) {
    loom_cmd_launch_fusion_realization_deinitialize(out_realization);
  }
  if (iree_status_is_ok(status)) {
    *out_valid = true;
  }
  return status;
}

void loom_cmd_launch_fusion_realization_deinitialize(
    loom_cmd_launch_fusion_realization_t* realization) {
  if (!realization) {
    return;
  }
  for (iree_host_size_t i = 0; i < realization->kernel_count; ++i) {
    if (!realization->kernels[i].borrowed_product) {
      loom_kernel_class_product_deinitialize(&realization->kernels[i].product);
    }
  }
  memset(realization, 0, sizeof(*realization));
}
