// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU source allocation layout analysis.
//
// Source-to-low lowering must know storage bases for packets that encode a
// source allocation directly, such as LDS and scratch memory packets. Buffer
// planning records selected allocations into this function-local analysis, and
// packet selectors consume the resulting table through O(1) root lookups. They
// do not recover from a missing entry by rescanning source IR.

#include "loom/target/arch/amdgpu/lower/source_alloca_layout.h"

#include <string.h>

#include "loom/analysis/source_storage_packing.h"
#include "loom/analysis/storage_interference.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/analysis/lds_bank_service.h"
#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/arch/amdgpu/lower/constants.h"
#include "loom/target/low_legality.h"

enum {
  LOOM_AMDGPU_SOURCE_ALLOCA_SPACE_COUNT =
      LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC + 1u,
};

typedef uint8_t loom_amdgpu_source_alloca_layout_entry_flags_t;

#define LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET ((uint8_t)1u << 0)

typedef struct loom_amdgpu_source_alloca_layout_entry_t {
  // Entry state bits.
  loom_amdgpu_source_alloca_layout_entry_flags_t flags;
  // Memory space containing the source allocation root.
  loom_value_fact_memory_space_t memory_space;
  // Analyzed byte offset assigned to the allocation root.
  uint64_t byte_offset;
  // Effective packed base alignment after target bank constraints.
  uint64_t byte_alignment;
} loom_amdgpu_source_alloca_layout_entry_t;

typedef struct loom_amdgpu_source_alloca_layout_segment_t {
  // Shared stable byte-range packing for the memory-space arena.
  loom_source_storage_packing_t* packing;
  // Emitted low-storage arena root, or INVALID before entry setup.
  loom_value_id_t low_storage_value_id;
} loom_amdgpu_source_alloca_layout_segment_t;

typedef struct loom_amdgpu_source_alloca_layout_reservation_t {
  // Source operation whose lowering consumes this compiler-owned reservation.
  const loom_op_t* owner_op;
  // Packed byte offset inside the workgroup arena.
  uint64_t byte_offset;
  // Reserved byte length.
  uint64_t byte_length;
} loom_amdgpu_source_alloca_layout_reservation_t;

struct loom_amdgpu_source_alloca_layout_t {
  // Source value domain covered by entries.
  const loom_local_value_domain_t* value_domain;
  // Module containing source operations and values.
  const loom_module_t* module;
  // Fact table used to derive allocation sizes.
  const loom_value_fact_table_t* fact_table;
  // Arena owning packed allocation records and retained interference facts.
  iree_arena_allocator_t* arena;
  // Source function covered by entries.
  const loom_op_t* source_function_op;
  // Allocation-root entries indexed by source value ordinal.
  loom_amdgpu_source_alloca_layout_entry_t* entries;
  // Number of entry slots.
  iree_host_size_t entry_count;
  // Per-memory-space arenas for selected allocation layout.
  loom_amdgpu_source_alloca_layout_segment_t
      segments[LOOM_AMDGPU_SOURCE_ALLOCA_SPACE_COUNT];
  // Shared lifetime and interference facts for source allocations.
  loom_storage_interference_t* interference;
  // Compiler-owned workgroup arena reservations in registration order.
  loom_amdgpu_source_alloca_layout_reservation_t* reservations;
  // Number of initialized reservation records.
  iree_host_size_t reservation_count;
  // Allocated reservation record capacity.
  iree_host_size_t reservation_capacity;
  // Bank-word byte width selected from the target LDS model, or 0 when no
  // complete target bank model applies.
  uint64_t lds_bank_word_byte_count;
  // Analysis lifecycle bits.
  uint8_t flags;
};

#define LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_INITIALIZED ((uint8_t)1u << 0)
static int loom_amdgpu_source_alloca_layout_state_key;

static const loom_amdgpu_source_alloca_layout_t
    kLoomAmdgpuSourceAllocaLayoutEmpty = {
        .flags = LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_INITIALIZED,
};

static bool loom_amdgpu_source_alloca_layout_matches(
    const loom_amdgpu_source_alloca_layout_t* layout,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    const loom_local_value_domain_t* value_domain,
    loom_func_like_t source_function) {
  return iree_all_bits_set(layout->flags,
                           LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_INITIALIZED) &&
         layout->fact_table == fact_table && layout->module == module &&
         layout->value_domain == value_domain &&
         layout->source_function_op == source_function.op;
}

static void loom_amdgpu_source_alloca_layout_record_entry(
    const loom_local_value_domain_t* value_domain,
    loom_amdgpu_source_alloca_layout_t* layout, loom_value_id_t root_value_id,
    loom_value_fact_memory_space_t memory_space, uint64_t byte_offset,
    uint64_t byte_alignment) {
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_try_ordinal(value_domain, root_value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      value_ordinal >= layout->entry_count) {
    return;
  }
  loom_amdgpu_source_alloca_layout_entry_t* entry =
      &layout->entries[value_ordinal];
  entry->flags = LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET;
  entry->memory_space = memory_space;
  entry->byte_offset = byte_offset;
  entry->byte_alignment = byte_alignment;
}

static iree_status_t
loom_amdgpu_source_alloca_layout_query_workgroup_interference(
    void* user_data, loom_value_id_t lhs_root_value_id,
    loom_value_id_t rhs_root_value_id, bool* out_interferes) {
  loom_amdgpu_source_alloca_layout_t* layout =
      (loom_amdgpu_source_alloca_layout_t*)user_data;
  *out_interferes = true;
  bool proven_nonoverlap = false;
  IREE_RETURN_IF_ERROR(loom_storage_interference_prove_workgroup_nonoverlap(
      layout->interference, lhs_root_value_id, rhs_root_value_id,
      &proven_nonoverlap));
  *out_interferes = !proven_nonoverlap;
  return iree_ok_status();
}

static uint64_t loom_amdgpu_source_alloca_layout_target_bank_word_bytes(
    const loom_target_facts_t* base_target_facts) {
  const loom_amdgpu_target_facts_t* target_facts =
      loom_amdgpu_target_facts_cast(base_target_facts);
  if (target_facts == NULL) {
    return 0;
  }
  loom_amdgpu_lds_bank_service_geometry_t geometry = {0};
  if (!loom_amdgpu_lds_bank_service_model_set_geometry(
          target_facts->properties.lds_bank_service_model_set_ordinal,
          &geometry) ||
      geometry.bank_word_byte_count == 0 ||
      !iree_is_power_of_two_uint64(geometry.bank_word_byte_count)) {
    return 0;
  }
  return geometry.bank_word_byte_count;
}

static uint64_t loom_amdgpu_source_alloca_layout_effective_alignment(
    const loom_amdgpu_source_alloca_layout_t* layout,
    loom_value_fact_memory_space_t memory_space, uint64_t byte_alignment) {
  if (memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP &&
      layout->lds_bank_word_byte_count != 0) {
    return iree_max(byte_alignment, layout->lds_bank_word_byte_count);
  }
  return byte_alignment;
}

static iree_status_t
loom_amdgpu_source_alloca_layout_ensure_workgroup_packing(
    loom_amdgpu_source_alloca_layout_t* layout,
    loom_amdgpu_source_alloca_layout_segment_t* segment) {
  if (segment->packing) {
    return iree_ok_status();
  }
  return loom_source_storage_packing_allocate(
      loom_source_storage_packing_interference_callback_make(
          loom_amdgpu_source_alloca_layout_query_workgroup_interference,
          layout),
      NULL, 0, layout->arena, &segment->packing);
}

static iree_status_t loom_amdgpu_source_alloca_layout_record_allocation(
    loom_amdgpu_source_alloca_layout_t* layout, const loom_op_t* alloca_op,
    uint64_t byte_length) {
  const loom_value_fact_memory_space_t memory_space =
      loom_buffer_alloca_memory_space(alloca_op);
  const loom_value_id_t root_value_id = loom_buffer_alloca_result(alloca_op);
  const uint64_t byte_alignment =
      (uint64_t)loom_buffer_alloca_base_alignment(alloca_op);
  if ((uint32_t)memory_space >= IREE_ARRAYSIZE(layout->segments)) {
    return iree_ok_status();
  }
  if (layout->value_domain == NULL ||
      !loom_local_value_domain_is_acquired(layout->value_domain)) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_try_ordinal(layout->value_domain, root_value_id);
  if (value_ordinal != LOOM_VALUE_ORDINAL_INVALID &&
      value_ordinal < layout->entry_count &&
      iree_all_bits_set(layout->entries[value_ordinal].flags,
                        LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET)) {
    return iree_ok_status();
  }
  if (!loom_storage_interference_root_requires_storage(layout->interference,
                                                       root_value_id)) {
    return iree_ok_status();
  }

  loom_amdgpu_source_alloca_layout_segment_t* segment =
      &layout->segments[memory_space];
  if (!segment->packing) {
    if (memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) {
      IREE_RETURN_IF_ERROR(loom_source_storage_packing_allocate_private(
          layout->interference, layout->arena, &segment->packing));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_source_alloca_layout_ensure_workgroup_packing(layout,
                                                                     segment));
    }
  }
  uint64_t byte_offset = 0;
  const uint64_t effective_alignment =
      loom_amdgpu_source_alloca_layout_effective_alignment(
          layout, memory_space, byte_alignment);
  IREE_RETURN_IF_ERROR(loom_source_storage_packing_append(
      segment->packing, root_value_id, byte_length, effective_alignment,
      &byte_offset));
  loom_amdgpu_source_alloca_layout_record_entry(
      layout->value_domain, layout, root_value_id, memory_space, byte_offset,
      effective_alignment);
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_source_alloca_layout_initialize(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    const loom_local_value_domain_t* value_domain,
    iree_arena_allocator_t* arena, loom_func_like_t source_function,
    const loom_target_facts_t* target_facts,
    loom_storage_interference_t* interference,
    loom_amdgpu_source_alloca_layout_t* layout) {
  layout->value_domain = value_domain;
  layout->module = module;
  layout->fact_table = fact_table;
  layout->arena = arena;
  layout->source_function_op = source_function.op;
  layout->entries = NULL;
  layout->entry_count = value_domain != NULL ? value_domain->value_count : 0;
  layout->interference = interference;
  layout->reservations = NULL;
  layout->reservation_count = 0;
  layout->reservation_capacity = 0;
  layout->lds_bank_word_byte_count =
      loom_amdgpu_source_alloca_layout_target_bank_word_bytes(target_facts);
  layout->flags = 0;
  if (layout->entry_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, layout->entry_count,
                                                   sizeof(*layout->entries),
                                                   (void**)&layout->entries));
    memset(layout->entries, 0, layout->entry_count * sizeof(*layout->entries));
  }

  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(layout->segments); ++i) {
    layout->segments[i] = (loom_amdgpu_source_alloca_layout_segment_t){
        .low_storage_value_id = LOOM_VALUE_ID_INVALID,
    };
  }
  layout->flags = LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_INITIALIZED;
  return iree_ok_status();
}

const loom_amdgpu_source_alloca_layout_t*
loom_amdgpu_source_alloca_layout_empty(void) {
  return &kLoomAmdgpuSourceAllocaLayoutEmpty;
}

iree_status_t loom_amdgpu_source_alloca_layout_for_lower_context(
    loom_low_lower_context_t* context,
    const loom_amdgpu_source_alloca_layout_t** out_layout) {
  *out_layout = NULL;
  loom_amdgpu_source_alloca_layout_t* layout = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_target_state(
      context, &loom_amdgpu_source_alloca_layout_state_key, sizeof(*layout),
      (void**)&layout));
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  const loom_local_value_domain_t* value_domain =
      loom_low_lower_context_value_domain(context);
  const loom_func_like_t source_function =
      loom_low_lower_context_source_function(context);
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_amdgpu_source_alloca_layout_matches(
          layout, module, fact_table, value_domain, source_function)) {
    loom_storage_interference_t* interference = NULL;
    IREE_RETURN_IF_ERROR(
        loom_low_lower_context_storage_interference(context, &interference));
    IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_initialize(
        module, fact_table, value_domain,
        loom_low_lower_context_function_arena(context), source_function,
        loom_low_lower_context_target_facts(context), interference, layout));
  }
  *out_layout = layout;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_source_alloca_layout_record_lower_alloca(
    loom_low_lower_context_t* context, const loom_op_t* alloca_op,
    uint64_t byte_length) {
  const loom_amdgpu_source_alloca_layout_t* const_layout = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_for_lower_context(
      context, &const_layout));
  loom_amdgpu_source_alloca_layout_t* layout =
      (loom_amdgpu_source_alloca_layout_t*)const_layout;
  return loom_amdgpu_source_alloca_layout_record_allocation(layout, alloca_op,
                                                            byte_length);
}

static bool loom_amdgpu_source_alloca_layout_storage_space(
    loom_value_fact_memory_space_t memory_space,
    loom_storage_space_t* out_storage_space) {
  switch (memory_space) {
    case LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE:
      *out_storage_space = LOOM_STORAGE_SPACE_PRIVATE;
      return true;
    case LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP:
      *out_storage_space = LOOM_STORAGE_SPACE_WORKGROUP;
      return true;
    default:
      return false;
  }
}

iree_status_t loom_amdgpu_source_alloca_layout_emit_low_storage_roots(
    loom_low_lower_context_t* context) {
  loom_amdgpu_source_alloca_layout_t* layout =
      (loom_amdgpu_source_alloca_layout_t*)loom_low_lower_lookup_target_state(
          context, &loom_amdgpu_source_alloca_layout_state_key,
          sizeof(*layout));
  if (layout == NULL) {
    return iree_ok_status();
  }
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(layout->segments); ++i) {
    loom_amdgpu_source_alloca_layout_segment_t* segment = &layout->segments[i];
    loom_storage_space_t storage_space = LOOM_STORAGE_SPACE_STACK;
    if (!loom_amdgpu_source_alloca_layout_storage_space(
            (loom_value_fact_memory_space_t)i, &storage_space)) {
      continue;
    }
    if (!segment->packing) {
      continue;
    }
    loom_amdgpu_source_alloca_storage_requirement_t requirement = {0};
    const bool has_requirement =
        loom_amdgpu_source_alloca_layout_storage_requirement(
            layout, (loom_value_fact_memory_space_t)i, &requirement);
    IREE_ASSERT(has_requirement);
    IREE_ASSERT_EQ(segment->low_storage_value_id, LOOM_VALUE_ID_INVALID);
    loom_op_t* storage_op = NULL;
    IREE_RETURN_IF_ERROR(loom_low_storage_reserve_build(
        builder, (int64_t)requirement.byte_length,
        (int64_t)requirement.byte_alignment, loom_type_storage(storage_space),
        layout->source_function_op->location, &storage_op));
    segment->low_storage_value_id =
        loom_low_storage_reserve_storage(storage_op);
  }
  return iree_ok_status();
}

iree_status_t loom_amdgpu_source_alloca_layout_for_low_legality(
    loom_target_low_legality_context_t* context,
    const loom_amdgpu_source_alloca_layout_t** out_layout) {
  *out_layout = NULL;
  loom_amdgpu_source_alloca_layout_t* layout = NULL;
  IREE_RETURN_IF_ERROR(loom_target_low_legality_get_or_allocate_target_state(
      context, &loom_amdgpu_source_alloca_layout_state_key, sizeof(*layout),
      (void**)&layout));
  const loom_value_fact_table_t* fact_table =
      loom_target_low_legality_fact_table(context);
  const loom_func_like_t source_function =
      loom_target_low_legality_function(context);
  const loom_module_t* module = loom_target_low_legality_module(context);
  loom_local_value_domain_t* value_domain =
      loom_target_low_legality_value_domain(context);
  iree_arena_allocator_t* arena =
      loom_target_low_legality_scratch_arena(context);
  if (!loom_amdgpu_source_alloca_layout_matches(
          layout, module, fact_table, value_domain, source_function)) {
    loom_storage_interference_t* interference = NULL;
    if (value_domain != NULL &&
        loom_local_value_domain_is_acquired(value_domain)) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_analyze_function(
          module, fact_table, value_domain, source_function,
          loom_target_low_legality_storage_access(context),
          loom_target_low_legality_environment(context)->subgroup_participation,
          arena, &interference));
    }
    IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_initialize(
        module, fact_table, value_domain, arena, source_function,
        loom_target_low_legality_target_facts(context), interference, layout));
  }
  *out_layout = layout;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_source_alloca_layout_record_low_legality_alloca(
    loom_target_low_legality_context_t* context, const loom_op_t* alloca_op,
    uint64_t byte_length) {
  const loom_amdgpu_source_alloca_layout_t* const_layout = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_for_low_legality(
      context, &const_layout));
  loom_amdgpu_source_alloca_layout_t* layout =
      (loom_amdgpu_source_alloca_layout_t*)const_layout;
  return loom_amdgpu_source_alloca_layout_record_allocation(layout, alloca_op,
                                                            byte_length);
}

iree_status_t loom_amdgpu_source_alloca_layout_reserve_workgroup(
    loom_low_lower_context_t* context, const loom_op_t* owner_op,
    uint64_t byte_length, uint64_t byte_alignment) {
  IREE_ASSERT_ARGUMENT(owner_op);
  if (byte_alignment == 0 ||
      !iree_is_power_of_two_uint64(byte_alignment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "workgroup reservation alignment must be a "
                            "nonzero power of two");
  }
  const loom_amdgpu_source_alloca_layout_t* const_layout = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_source_alloca_layout_for_lower_context(
      context, &const_layout));
  loom_amdgpu_source_alloca_layout_t* layout =
      (loom_amdgpu_source_alloca_layout_t*)const_layout;
  for (iree_host_size_t i = 0; i < layout->reservation_count; ++i) {
    if (layout->reservations[i].owner_op == owner_op) {
      return iree_ok_status();
    }
  }
  loom_amdgpu_source_alloca_layout_segment_t* segment =
      &layout->segments[LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP];
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_source_alloca_layout_ensure_workgroup_packing(layout,
                                                                 segment));
  if (layout->reservation_count == layout->reservation_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        layout->arena, layout->reservation_count,
        layout->reservation_count + 1, sizeof(*layout->reservations),
        &layout->reservation_capacity, (void**)&layout->reservations));
  }
  const uint64_t effective_alignment =
      loom_amdgpu_source_alloca_layout_effective_alignment(
          layout, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, byte_alignment);
  uint64_t byte_offset = 0;
  IREE_RETURN_IF_ERROR(loom_source_storage_packing_reserve(
      segment->packing, byte_length, effective_alignment, NULL, 0,
      &byte_offset));
  layout->reservations[layout->reservation_count++] =
      (loom_amdgpu_source_alloca_layout_reservation_t){
          .owner_op = owner_op,
          .byte_offset = byte_offset,
          .byte_length = byte_length,
      };
  return iree_ok_status();
}

bool loom_amdgpu_source_alloca_layout_lookup_workgroup_reservation(
    const loom_low_lower_context_t* context, const loom_op_t* owner_op,
    loom_value_id_t* out_storage_value_id, int64_t* out_byte_offset) {
  IREE_ASSERT_ARGUMENT(out_storage_value_id);
  IREE_ASSERT_ARGUMENT(out_byte_offset);
  *out_storage_value_id = LOOM_VALUE_ID_INVALID;
  *out_byte_offset = 0;
  const loom_amdgpu_source_alloca_layout_t* layout =
      (const loom_amdgpu_source_alloca_layout_t*)
          loom_low_lower_lookup_target_state(
              context, &loom_amdgpu_source_alloca_layout_state_key,
              sizeof(*layout));
  if (layout == NULL) {
    return false;
  }
  const loom_amdgpu_source_alloca_layout_segment_t* segment =
      &layout->segments[LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP];
  if (segment->low_storage_value_id == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  for (iree_host_size_t i = 0; i < layout->reservation_count; ++i) {
    const loom_amdgpu_source_alloca_layout_reservation_t* reservation =
        &layout->reservations[i];
    if (reservation->owner_op != owner_op) {
      continue;
    }
    if (reservation->byte_offset > INT64_MAX) {
      return false;
    }
    *out_storage_value_id = segment->low_storage_value_id;
    *out_byte_offset = (int64_t)reservation->byte_offset;
    return true;
  }
  return false;
}

bool loom_amdgpu_source_alloca_layout_storage_requirement(
    const loom_amdgpu_source_alloca_layout_t* layout,
    loom_value_fact_memory_space_t memory_space,
    loom_amdgpu_source_alloca_storage_requirement_t* out_requirement) {
  IREE_ASSERT_ARGUMENT(layout);
  IREE_ASSERT_ARGUMENT(out_requirement);
  *out_requirement = (loom_amdgpu_source_alloca_storage_requirement_t){0};
  if ((uint32_t)memory_space >= IREE_ARRAYSIZE(layout->segments)) {
    return false;
  }
  const loom_amdgpu_source_alloca_layout_segment_t* segment =
      &layout->segments[memory_space];
  if (segment->packing == NULL) {
    return false;
  }
  const loom_source_storage_packing_requirement_t packing_requirement =
      loom_source_storage_packing_requirement(segment->packing);
  out_requirement->byte_length = packing_requirement.byte_length;
  out_requirement->byte_alignment = packing_requirement.byte_alignment;
  return true;
}

bool loom_amdgpu_source_alloca_layout_requires_private_root_address(
    const loom_amdgpu_source_alloca_layout_t* layout) {
  return layout->value_domain != NULL &&
         iree_any_bit_set(layout->value_domain->operation_traits,
                          LOOM_TRAIT_CALLABLE_BOUNDARY);
}

bool loom_amdgpu_source_alloca_layout_lookup_byte_offset(
    const loom_amdgpu_source_alloca_layout_t* layout,
    loom_value_fact_memory_space_t memory_space, loom_value_id_t root_value_id,
    uint64_t* out_byte_offset) {
  IREE_ASSERT_ARGUMENT(layout);
  IREE_ASSERT_ARGUMENT(out_byte_offset);
  *out_byte_offset = 0;
  if (layout->value_domain == NULL ||
      !loom_local_value_domain_is_acquired(layout->value_domain)) {
    return false;
  }
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_try_ordinal(layout->value_domain, root_value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      value_ordinal >= layout->entry_count) {
    return false;
  }
  const loom_amdgpu_source_alloca_layout_entry_t* entry =
      &layout->entries[value_ordinal];
  if (!iree_all_bits_set(entry->flags,
                         LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET) ||
      entry->memory_space != memory_space) {
    return false;
  }
  *out_byte_offset = entry->byte_offset;
  return true;
}

bool loom_amdgpu_source_alloca_layout_lookup_alignment(
    const loom_amdgpu_source_alloca_layout_t* layout,
    loom_value_fact_memory_space_t memory_space, loom_value_id_t root_value_id,
    uint64_t* out_byte_alignment) {
  IREE_ASSERT_ARGUMENT(layout);
  IREE_ASSERT_ARGUMENT(out_byte_alignment);
  *out_byte_alignment = 0;
  if (layout->value_domain == NULL ||
      !loom_local_value_domain_is_acquired(layout->value_domain)) {
    return false;
  }
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_try_ordinal(layout->value_domain, root_value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      value_ordinal >= layout->entry_count) {
    return false;
  }
  const loom_amdgpu_source_alloca_layout_entry_t* entry =
      &layout->entries[value_ordinal];
  if (!iree_all_bits_set(entry->flags,
                         LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET) ||
      entry->memory_space != memory_space) {
    return false;
  }
  *out_byte_alignment = entry->byte_alignment;
  return true;
}

void loom_amdgpu_source_alloca_layout_lookup_low_storage(
    const loom_low_lower_context_t* context,
    loom_value_fact_memory_space_t memory_space, loom_value_id_t root_value_id,
    loom_value_id_t* out_storage_value_id, int64_t* out_byte_offset) {
  IREE_ASSERT_ARGUMENT(out_storage_value_id);
  IREE_ASSERT_ARGUMENT(out_byte_offset);
  const loom_amdgpu_source_alloca_layout_t* layout =
      (const loom_amdgpu_source_alloca_layout_t*)
          loom_low_lower_lookup_target_state(
              context, &loom_amdgpu_source_alloca_layout_state_key,
              sizeof(*layout));
  IREE_ASSERT((uint32_t)memory_space < IREE_ARRAYSIZE(layout->segments));
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_ordinal(layout->value_domain, root_value_id);
  const loom_amdgpu_source_alloca_layout_entry_t* entry =
      &layout->entries[value_ordinal];
  IREE_ASSERT(
      iree_all_bits_set(entry->flags,
                        LOOM_AMDGPU_SOURCE_ALLOCA_LAYOUT_ENTRY_HAS_OFFSET) &&
      entry->memory_space == memory_space);
  const loom_amdgpu_source_alloca_layout_segment_t* segment =
      &layout->segments[memory_space];
  IREE_ASSERT_LE(entry->byte_offset, INT64_MAX);
  *out_storage_value_id = segment->low_storage_value_id;
  *out_byte_offset = (int64_t)entry->byte_offset;
  IREE_ASSERT_NE(*out_storage_value_id, LOOM_VALUE_ID_INVALID);
}
