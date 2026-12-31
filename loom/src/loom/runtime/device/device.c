// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/device/device.h"

#include <string.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/api.h"
#include "loom/runtime/device/collective_layout.h"
#include "loom/runtime/execution/queues.h"
#include "loom/runtime/program/jit_cache.h"
#include "loom/runtime/program/tokenizer_cache.h"
#include "loomc/iree.h"
#include "loomc/target/iree_hal.h"

// Coherent signal tail reserved after every shared collective arena. External
// collective kernels place persistent peer-visible signals here, at the
// requested extent rounded up to a 4 KiB page.
#define LOOM_RUNTIME_COLLECTIVE_SIGNAL_ALIGNMENT 4096u
#define LOOM_RUNTIME_COLLECTIVE_SIGNAL_BYTES 65536u

struct loom_runtime_device_t {
  // Borrowed enclosing application group, owning this record's storage.
  loom_runtime_device_group_t* owner;
  // Borrowed key in the enclosing group's single allocation.
  iree_string_view_t name;
  // Owned device providing memory and queue resources.
  iree_hal_device_t* handle;
  // Exact dispatch queue borrowed from the retained execution queue owner.
  iree_hal_queue_t* dispatch;
  // Exact transfer queue borrowed from the retained execution queue owner.
  iree_hal_queue_t* transfer;
  // Queue owner shared by independently retained model executions.
  loom_runtime_execution_queues_t* execution_queues;
  // Cached host storage for these queue families, initialized on first use.
  loom_runtime_allocation_source_t host_storage;
  // Exact immutable source products shared by independent model instances.
  loom_runtime_jit_cache_t* jit_cache;
  // Application-selected recording policy, fixed before any model is prepared.
  iree_hal_command_buffer_mode_t command_mode;
  // Owned standalone policy used to provision HAL and compile every catalog.
  // LOOMC_STRUCTURE_TYPE_NONE means no compiler override.
  loomc_sanitizer_options_t kernel_sanitizer;
  // Owned copy of the omitted-pass descriptor. LOOMC_STRUCTURE_TYPE_NONE
  // means no pass is omitted. Key storage stays borrowed from the caller.
  loomc_disabled_pass_options_t kernel_disabled_passes;
};

struct loom_runtime_shared_arena_t {
  // Pool zero owns control memory. Peer pools are in device-mask order.
  iree_host_size_t pool_count;
  loom_runtime_pool_t* pools[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1];
  iree_hal_buffer_t* backing[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1];
  // Direct coherent allocation or the mapped virtual range.
  iree_hal_buffer_t* buffer;
  // Common GPU device address resolved across every member dispatch family.
  uint64_t device_address;
  // Requested logical byte extent.
  iree_device_size_t byte_length;
  // Total allocated extent, including the coherent signal tail.
  iree_device_size_t allocation_bytes;
  // Group device membership bits served by this arena.
  uint64_t device_mask;
};

struct loom_runtime_device_group_t {
  // Allocation policy for the group and its per-device resources.
  iree_allocator_t host_allocator;
  // Retained workers and I/O services outliving every HAL device.
  loom_runtime_host_t* host;
  // Exact immutable tokenizers shared across model modalities and devices.
  loom_runtime_tokenizer_cache_t* tokenizer_cache;
  // Completion registry outliving the shared HAL group.
  iree_async_frontier_tracker_t* frontier_tracker;
  // Owned immutable topology and semaphore/memory namespace.
  iree_hal_device_group_t* handle;
  // Number of initialized records, including nullable partial resources.
  iree_host_size_t device_count;
  // Application key views into trailing string storage in this allocation.
  iree_string_view_t names[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  // Number of pool owners published during application construction.
  iree_host_size_t pool_count;
  // Owned pool inventory, independent of device membership and model bindings.
  loom_runtime_pool_t** pools;
  // Owned names and qualified consumer membership in pool inventory order.
  loom_runtime_pool_binding_t* pool_bindings;
  // Independent native sources charged against shared group resources.
  loom_runtime_allocation_group_t allocations;
  // Control prefix and optional per-device stripe for peer memory.
  uint32_t collective_control_bytes;
  uint32_t collective_stripe_bytes;
  uint32_t collective_slots;
  uint32_t collective_owner_ordinal;
  bool collective_phase_select;
  // Owned peer-visible collective arena, lazily created for the group.
  loom_runtime_shared_arena_t* shared_arena;
  // Optional coherent decode arena when phase selection is enabled.
  loom_runtime_shared_arena_t* shared_decode_arena;
  // Owned execution records, borrowed by model owners.
  loom_runtime_device_t devices[];
};

static const iree_hal_queue_family_t* loom_runtime_device_select_family(
    iree_hal_device_t* device, iree_hal_queue_family_role_flags_t role,
    iree_hal_queue_family_role_flags_t excluded_roles) {
  const iree_hal_device_queue_spec_t* queues =
      iree_hal_device_spec_queues(iree_hal_device_spec(device));
  for (iree_host_size_t i = 0; i < queues->family_count; ++i) {
    const iree_hal_queue_family_spec_t* family = &queues->families[i];
    if ((family->provisioned_queue_count ||
         iree_any_bit_set(
             family->flags,
             IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION)) &&
        iree_all_bits_set(family->role_flags, role) &&
        !iree_any_bit_set(family->role_flags, excluded_roles)) {
      return iree_hal_device_queue_family(device, i);
    }
  }
  return NULL;
}

static iree_status_t loom_runtime_device_open(
    loom_runtime_device_t* device,
    const loom_runtime_device_options_t* options) {
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  params.proactor_pool = loom_runtime_host_proactor_pool(device->owner->host);
  params.completion_wait_flags = options->completion_wait_flags;
  if (options->event_sink.fn) {
    params.event_sink = options->event_sink;
  }
  if (options->kernel_sanitizer) {
    IREE_RETURN_IF_ERROR(
        iree_status_from_loomc(loomc_iree_hal_sanitizer_query_runtime_features(
            options->kernel_sanitizer, &params.runtime_features)));
    if (options->kernel_sanitizer->next) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "serving kernel sanitizer options must be a standalone descriptor");
    }
    device->kernel_sanitizer = *options->kernel_sanitizer;
  }
  if (options->kernel_disabled_passes) {
    if (options->kernel_disabled_passes->next) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "serving disabled pass options must be a standalone descriptor");
    }
    device->kernel_disabled_passes = *options->kernel_disabled_passes;
  }
  return iree_hal_driver_create_device_by_uri(
      options->driver, options->uri, &params, device->owner->host_allocator,
      &device->handle);
}

static iree_status_t loom_runtime_device_group_initialize(
    loom_runtime_device_group_t* group,
    const loom_runtime_device_options_t* options) {
  if (options[0].collective_owner_ordinal >= group->device_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective owner ordinal exceeds device count");
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < group->device_count && iree_status_is_ok(status); ++i) {
    loom_runtime_device_t* device = &group->devices[i];
    if (options[i].collective_control_bytes !=
            options[0].collective_control_bytes ||
        options[i].collective_slots != options[0].collective_slots ||
        options[i].collective_stripe_bytes !=
            options[0].collective_stripe_bytes ||
        options[i].collective_owner_ordinal !=
            options[0].collective_owner_ordinal ||
        options[i].collective_phase_select !=
            options[0].collective_phase_select) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "device collective memory policies differ");
    }
    group->collective_control_bytes = options[0].collective_control_bytes;
    group->collective_stripe_bytes = options[0].collective_stripe_bytes;
    group->collective_slots = options[0].collective_slots;
    group->collective_owner_ordinal = options[0].collective_owner_ordinal;
    group->collective_phase_select = options[0].collective_phase_select;
    status = loom_runtime_device_open(device, &options[i]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status, "creating serving device %" PRIhsz " (%.*s) named '%.*s'%s",
          i, (int)options[i].uri.size, options[i].uri.data,
          (int)device->name.size, device->name.data,
          options[i].kernel_sanitizer ? " with kernel sanitizer policy" : "");
    }
  }
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), group->host_allocator,
      &group->frontier_tracker));
  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, group->frontier_tracker);
  for (iree_host_size_t i = 0;
       i < group->device_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_device_group_builder_add_device(&builder,
                                                      group->devices[i].handle);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_group_builder_finalize(
        &builder, group->host_allocator, &group->handle);
  }
  iree_hal_device_group_builder_deinitialize(&builder);
  return status;
}

static iree_status_t loom_runtime_device_initialize(
    loom_runtime_device_t* device,
    const loom_runtime_device_options_t* options) {
  loom_runtime_device_group_t* group = device->owner;
  const iree_hal_queue_family_t* dispatch_family =
      loom_runtime_device_select_family(
          device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH, 0);
  const iree_hal_queue_family_t* transfer_family =
      loom_runtime_device_select_family(
          device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER,
          IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH);
  if (!transfer_family) {
    transfer_family = loom_runtime_device_select_family(
        device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER, 0);
  }
  if (!dispatch_family || !transfer_family) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "device needs dispatch and transfer queues");
  }
  IREE_RETURN_IF_ERROR(loom_runtime_execution_queues_create(
      dispatch_family, transfer_family, group->host_allocator,
      &device->execution_queues));
  device->dispatch =
      loom_runtime_execution_queues_dispatch_queue(device->execution_queues);
  device->transfer =
      loom_runtime_execution_queues_transfer_queue(device->execution_queues);
  return loom_runtime_jit_cache_allocate(device->handle, device->dispatch,
                                         group->host_allocator,
                                         &device->jit_cache);
}

iree_status_t loom_runtime_device_group_allocate(
    loom_runtime_host_t* host, iree_host_size_t device_count,
    const loom_runtime_device_options_t* options,
    iree_allocator_t host_allocator, loom_runtime_device_group_t** out_group) {
  *out_group = NULL;
  if (!device_count || device_count > IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "serving group needs between 1 and %d devices",
                            IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT);
  }
  iree_string_view_t names[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_host_size_t name_bytes = 0;
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    names[i] = !options[i].name.size && device_count == 1 ? IREE_SV("device")
                                                          : options[i].name;
    if (!names[i].size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "each device in a multi-device group needs a name");
    }
    for (iree_host_size_t c = 0; c < names[i].size; ++c) {
      if ((uint8_t)names[i].data[c] < 0x21 ||
          (uint8_t)names[i].data[c] > 0x7e) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "device names must be visible ASCII");
      }
    }
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (iree_string_view_equal(names[j], names[i])) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate device name '%.*s'",
                                (int)names[i].size, names[i].data);
      }
    }
    if (!iree_host_size_checked_add(name_bytes, names[i].size, &name_bytes)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "device names exceed addressable storage");
    }
  }
  iree_host_size_t total_size = 0, names_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_runtime_device_group_t) +
          device_count * sizeof(loom_runtime_device_t),
      &total_size, IREE_STRUCT_FIELD(name_bytes, char, &names_offset)));
  loom_runtime_device_group_t* group = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&group));
  group->host_allocator = host_allocator;
  group->host = host;
  group->device_count = device_count;
  loom_runtime_host_retain(host);
  char* name_storage = (char*)group + names_offset;
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    group->devices[i].owner = group;
    group->devices[i].command_mode =
        options[i].retain_profile_metadata
            ? IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA
            : IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT;
    memcpy(name_storage, names[i].data, names[i].size);
    group->names[i] = iree_make_string_view(name_storage, names[i].size);
    group->devices[i].name = group->names[i];
    name_storage += names[i].size;
  }
  iree_status_t status = loom_runtime_tokenizer_cache_allocate(
      host_allocator, &group->tokenizer_cache);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_device_group_initialize(group, options);
  }
  for (iree_host_size_t i = 0; i < device_count && iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_device_initialize(&group->devices[i], &options[i]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status, "initializing serving device %" PRIhsz " (%.*s)", i,
          (int)options[i].uri.size, options[i].uri.data);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_group = group;
  } else {
    status = iree_status_join(status, loom_runtime_device_group_free(group));
  }
  return status;
}

static iree_status_t loom_runtime_shared_arena_free(
    loom_runtime_device_group_t* group, loom_runtime_shared_arena_t* arena) {
  if (arena->buffer) {
    if (arena->pool_count > 1) {
      IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_detach(
          arena->buffer, (iree_hal_memory_scope_t){
                             iree_hal_device_group_memory_domain(group->handle),
                             IREE_HAL_MEMORY_SCOPE_ANY}));
    }
    iree_hal_buffer_release(arena->buffer);
    arena->buffer = NULL;
  }
  while (arena->pool_count) {
    const iree_host_size_t i = arena->pool_count - 1;
    if (arena->backing[i]) {
      iree_hal_buffer_release(arena->backing[i]);
      arena->backing[i] = NULL;
    }
    IREE_RETURN_IF_ERROR(loom_runtime_pool_free(arena->pools[i]));
    --arena->pool_count;
  }
  iree_allocator_free(group->host_allocator, arena);
  return iree_ok_status();
}

iree_status_t loom_runtime_device_group_free(
    loom_runtime_device_group_t* group) {
  if (!group) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    if (!loom_runtime_pool_prepare_release(group->pools[i])) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "serving pool %" PRIhsz " still has live consumers", i);
    }
  }
  loom_runtime_shared_arena_t* arenas[] = {group->shared_arena,
                                           group->shared_decode_arena};
  for (iree_host_size_t a = 0; a < IREE_ARRAYSIZE(arenas); ++a) {
    if (!arenas[a]) {
      continue;
    }
    for (iree_host_size_t i = 0; i < arenas[a]->pool_count; ++i) {
      if (!loom_runtime_pool_prepare_release(arenas[a]->pools[i])) {
        return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "shared collective arena still has consumers");
      }
    }
  }
  loom_runtime_tokenizer_cache_free(group->tokenizer_cache);
  group->tokenizer_cache = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < group->pool_count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_pool_free(group->pools[i]);
    if (iree_status_is_ok(status)) {
      group->pools[i] = NULL;
    }
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  if (group->shared_decode_arena) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_shared_arena_free(group, group->shared_decode_arena));
    group->shared_decode_arena = NULL;
  }
  if (group->shared_arena) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_shared_arena_free(group, group->shared_arena));
    group->shared_arena = NULL;
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    iree_allocator_free(group->host_allocator,
                        (void*)group->pool_bindings[i].name.data);
  }
  iree_allocator_free(group->host_allocator, group->pool_bindings);
  iree_allocator_free(group->host_allocator, group->pools);
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    loom_runtime_device_t* device = &group->devices[i];
    loom_runtime_allocation_source_deinitialize(&device->host_storage);
    loom_runtime_jit_cache_free(device->jit_cache);
    loom_runtime_execution_queues_release(device->execution_queues);
  }
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    iree_hal_device_release(group->devices[i].handle);
  }
  iree_hal_device_group_release(group->handle);
  iree_async_frontier_tracker_release(group->frontier_tracker);
  loom_runtime_host_release(group->host);
  iree_allocator_free(group->host_allocator, group);
  return status;
}

void loom_runtime_device_group_set_observer(
    loom_runtime_device_group_t* group, loom_runtime_wake_callback_t observer) {
  if (!group) {
    return;
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    loom_runtime_residency_cache_set_observer(
        loom_runtime_pool_residency_cache(owner), observer);
    loom_runtime_workspace_set_observer(loom_runtime_pool_workspace(owner),
                                        observer);
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      loom_runtime_memory_pool_set_observer(pool, observer.wake,
                                            observer.user_data);
    }
  }
}

iree_status_t loom_runtime_device_group_advance(
    loom_runtime_device_group_t* group) {
  if (!group) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    status = iree_status_join(status, loom_runtime_workspace_advance(
                                          loom_runtime_pool_workspace(owner)));
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      status =
          iree_status_join(status, loom_runtime_memory_pool_query_status(pool));
      status = iree_status_join(status,
                                loom_runtime_residency_cache_query_status(
                                    loom_runtime_pool_residency_cache(owner)));
    }
    loom_runtime_pool_advance(owner);
  }
  return status;
}

bool loom_runtime_device_group_is_pending(loom_runtime_device_group_t* group) {
  if (!group) {
    return false;
  }
  bool pending = false;
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    pending |= loom_runtime_residency_cache_is_pending(
        loom_runtime_pool_residency_cache(owner));
    pending |=
        loom_runtime_workspace_is_pending(loom_runtime_pool_workspace(owner));
    pending |= loom_runtime_pool_is_pending(owner);
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      pending |= loom_runtime_memory_pool_is_pending(pool);
    }
  }
  return pending;
}

static iree_status_t loom_runtime_device_group_fill_arena_families(
    loom_runtime_device_group_t* group, uint64_t device_mask,
    iree_hal_pool_family_access_t* families, iree_host_size_t capacity,
    iree_hal_queue_t** out_allocation_queue, iree_host_size_t* out_count) {
  iree_host_size_t count = 0;
  iree_hal_queue_t* allocation_queue = NULL;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (!(device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    if (!allocation_queue) {
      allocation_queue = device->transfer;
    }
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(device->dispatch);
    const iree_hal_queue_family_t* transfer =
        iree_hal_queue_family(device->transfer);
    if (count >= capacity) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "shared arena family count exceeds capacity");
    }
    iree_hal_pool_family_access_t dispatch_access = {
        .family = dispatch,
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                 IREE_HAL_BUFFER_USAGE_TRANSFER,
        .requirements = IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED,
        .atomics = {.program = {.system_scope_32 =
                                    IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
                                    IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
                                    IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD}},
    };
    families[count++] = dispatch_access;
    if (dispatch != transfer) {
      if (count >= capacity) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "shared arena family count exceeds capacity");
      }
      families[count++] = (iree_hal_pool_family_access_t){
          .family = transfer,
          .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
          .requirements = IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED,
          .atomics = {.program = {.system_scope_32 =
                                      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
                                      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
                                      IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD}},
      };
    }
  }
  if (!allocation_queue || !count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shared arena requires nonempty device membership");
  }
  *out_allocation_queue = allocation_queue;
  *out_count = count;
  return iree_ok_status();
}

// Map disjoint control and payload intervals once, before any program can see
// the address. Physical control backing retains the stronger system atomic
// contract. The intersection on the virtual target only admits ordinary I/O.
static iree_status_t loom_runtime_shared_arena_map(
    loom_runtime_device_group_t* group, loom_runtime_shared_arena_t* arena,
    iree_hal_pool_family_access_t* families, iree_host_size_t family_count,
    iree_hal_queue_t* queue, loom_runtime_device_t* owner,
    uint32_t control_bytes, uint32_t stripe_bytes, uint32_t slots) {
  const iree_hal_pool_scope_t scope = {
      .families = families,
      .family_count = family_count,
  };
  iree_hal_pool_t* sources[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1] = {0};
  for (iree_host_size_t i = 0; i < family_count; ++i) {
    families[i].interfaces = UINT64_C(1)
                             << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE;
  }
  const loom_runtime_pool_options_t control_options = {
      .coherent_system_atomics = true,
  };
  IREE_RETURN_IF_ERROR(
      loom_runtime_pool_allocate(group->handle, scope, queue, &control_options,
                                 group->host_allocator, &arena->pools[0]));
  sources[0] = loom_runtime_pool_storage(arena->pools[0]);
  arena->pool_count = 1;
  // Verify the actual alias can support all requested system operations.
  // The payload only needs ordinary access and cannot qualify those words.
  for (iree_host_size_t i = 0; i < family_count; ++i) {
    families[i].interfaces = 0;
  }
  const iree_hal_virtual_buffer_sources_t control = {1, sources};
  iree_hal_virtual_buffer_capabilities_t control_caps;
  IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_query_capabilities(
      group->handle, scope, control, group->host_allocator, &control_caps));
  if (!control_caps.max_byte_length) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "collective control alias lacks system atomics");
  }
  for (iree_host_size_t i = 0; i < family_count; ++i) {
    families[i].interfaces = UINT64_C(1)
                             << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE;
    memset(&families[i].atomics, 0, sizeof(families[i].atomics));
  }
  for (iree_host_size_t offset = 0; offset < group->device_count; ++offset) {
    const iree_host_size_t ordinal =
        (group->collective_owner_ordinal + offset) % group->device_count;
    if (!(arena->device_mask & (UINT64_C(1) << ordinal))) {
      continue;
    }
    const loom_runtime_pool_options_t payload_options = {
        .placement = {.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE,
                      .ordinal = (uint32_t)ordinal},
    };
    const iree_host_size_t index = arena->pool_count;
    IREE_RETURN_IF_ERROR(loom_runtime_pool_allocate(
        group->handle, scope, queue, &payload_options, group->host_allocator,
        &arena->pools[index]));
    sources[index] = loom_runtime_pool_storage(arena->pools[index]);
    ++arena->pool_count;
    if (!stripe_bytes) {
      break;
    }
  }
  for (iree_host_size_t i = 0; i < family_count; ++i) {
    families[i].interfaces = 0;
  }
  const iree_hal_virtual_buffer_sources_t physical = {arena->pool_count,
                                                      sources};
  iree_hal_virtual_buffer_capabilities_t caps;
  IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_query_capabilities(
      group->handle, scope, physical, group->host_allocator, &caps));
  const iree_device_size_t unit =
      iree_max(caps.reservation_granularity, caps.mapping_granularity);
  if (!unit || arena->byte_length > caps.max_byte_length ||
      !(caps.supported_flags &
        IREE_HAL_VIRTUAL_BUFFER_FLAG_REQUIRE_COMMON_ADDRESS)) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no common peer address range for collective");
  }
  loom_runtime_collective_layout_t layout;
  IREE_RETURN_IF_ERROR(loom_runtime_collective_layout_plan(
      arena->byte_length, control_bytes, unit, arena->pool_count - 1,
      stripe_bytes, slots, &layout));
  // Append a coherent signal tail after the requested extent. External
  // collective kernels locate it at align_up(arena_bytes, 4096); keep the
  // tail at that exact offset and fail if the platform granularity makes it
  // unreachable.
  const iree_device_size_t signal_offset = layout.extent;
  const iree_device_size_t signal_bytes = iree_device_align(
      (iree_device_size_t)LOOM_RUNTIME_COLLECTIVE_SIGNAL_BYTES, unit);
  const iree_device_size_t aligned_length = iree_device_align(
      arena->byte_length,
      (iree_device_size_t)LOOM_RUNTIME_COLLECTIVE_SIGNAL_ALIGNMENT);
  if (signal_offset != aligned_length ||
      layout.count == LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS ||
      layout.extent > IREE_DEVICE_SIZE_MAX - signal_bytes) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported collective signal tail geometry");
  }
  layout.ranges[layout.count++] = (loom_runtime_collective_range_t){
      0, signal_offset, signal_bytes, layout.sizes[0]};
  layout.sizes[0] += signal_bytes;
  layout.extent += signal_bytes;
  arena->allocation_bytes = layout.extent;
  if (layout.extent > caps.max_byte_length) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "collective mapping exceeds the peer address limit");
  }
  const iree_hal_virtual_buffer_options_t options = {
      .byte_length = layout.extent,
      .flags = IREE_HAL_VIRTUAL_BUFFER_FLAG_REQUIRE_COMMON_ADDRESS,
  };
  IREE_RETURN_IF_ERROR(
      iree_hal_virtual_buffer_create(group->handle, scope, physical, &options,
                                     group->host_allocator, &arena->buffer));
  iree_hal_memory_mapping_t mappings[LOOM_RUNTIME_COLLECTIVE_MAX_MAPPINGS] = {
      0};
  for (iree_host_size_t i = 0; i < arena->pool_count; ++i) {
    if (!layout.sizes[i]) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_hal_pool_allocate_buffer(
        sources[i],
        iree_hal_make_pool_reservation_request(layout.sizes[i], unit),
        iree_infinite_timeout(), &arena->backing[i]));
  }
  for (iree_host_size_t i = 0; i < layout.count; ++i) {
    const loom_runtime_collective_range_t* range = &layout.ranges[i];
    mappings[i] = (iree_hal_memory_mapping_t){
        .target = arena->buffer,
        .scope = {iree_hal_device_group_memory_domain(group->handle),
                  IREE_HAL_MEMORY_SCOPE_ANY},
        .target_range = {range->offset, range->length},
        .source = arena->backing[range->pool],
        .source_offset = range->source_offset,
        .access = IREE_HAL_MEMORY_ACCESS_ALL,
        .operation = IREE_HAL_MEMORY_MAPPING_OPERATION_BIND,
    };
  }
  iree_hal_semaphore_t* mapped = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
      owner->handle, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &mapped));
  uint64_t signal = 1;
  iree_status_t status =
      iree_hal_queue_map(queue, iree_hal_semaphore_list_empty(),
                         (iree_hal_semaphore_list_t){1, &mapped, &signal},
                         layout.count, mappings, 0);
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_wait(mapped, signal, iree_infinite_timeout(),
                                     IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_semaphore_release(mapped);
  return status;
}

static iree_status_t loom_runtime_device_group_ensure_arena(
    loom_runtime_device_group_t* group,
    loom_runtime_shared_arena_t** slot, uint64_t device_mask,
    iree_device_size_t byte_length, uint32_t control_bytes,
    uint32_t stripe_bytes, uint32_t slots,
    loom_runtime_shared_arena_t** out_arena) {
  *out_arena = NULL;
  if (!group || !device_mask || (device_mask >> group->device_count) ||
      !byte_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shared arena requires group devices and bytes");
  }
  if (*slot) {
    if ((*slot)->device_mask != device_mask ||
        (*slot)->byte_length < byte_length) {
      return iree_make_status(
          IREE_STATUS_ALREADY_EXISTS,
          "group shared arena membership or extent cannot change");
    }
    *out_arena = *slot;
    return iree_ok_status();
  }
  iree_hal_pool_family_access_t
      families[2 * IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT] = {0};
  iree_hal_queue_t* allocation_queue = NULL;
  iree_host_size_t family_count = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_device_group_fill_arena_families(
      group, device_mask, families, IREE_ARRAYSIZE(families),
      &allocation_queue, &family_count));
  loom_runtime_device_t* owner = NULL;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (device_mask & (UINT64_C(1) << i)) {
      owner = &group->devices[i];
      break;
    }
  }
  loom_runtime_shared_arena_t* arena = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(group->host_allocator,
                                             sizeof(*arena), (void**)&arena));
  arena->byte_length = byte_length;
  arena->device_mask = device_mask;
  iree_status_t status = iree_ok_status();
  if (control_bytes && owner && control_bytes < byte_length &&
      (device_mask & (device_mask - 1))) {
    status = loom_runtime_shared_arena_map(
        group, arena, families, family_count, allocation_queue, owner,
        control_bytes, stripe_bytes, slots);
  } else {
    const iree_hal_pool_scope_t scope = {
        .families = families,
        .family_count = family_count,
    };
    const loom_runtime_pool_options_t pool_options = {
        .elastic = false,
        .coherent_system_atomics = true,
    };
    status = loom_runtime_pool_allocate(group->handle, scope, allocation_queue,
                                        &pool_options, group->host_allocator,
                                        &arena->pools[0]);
    if (iree_status_is_ok(status)) {
      arena->pool_count = 1;
      const iree_device_size_t signal_offset = iree_device_align(
          byte_length,
          (iree_device_size_t)LOOM_RUNTIME_COLLECTIVE_SIGNAL_ALIGNMENT);
      const iree_device_size_t signal_bytes =
          (iree_device_size_t)LOOM_RUNTIME_COLLECTIVE_SIGNAL_BYTES;
      status = iree_hal_pool_allocate_buffer(
          loom_runtime_pool_storage(arena->pools[0]),
          iree_hal_make_pool_reservation_request(signal_offset + signal_bytes,
                                                 256),
          iree_infinite_timeout(), &arena->buffer);
      if (iree_status_is_ok(status)) {
        arena->allocation_bytes = signal_offset + signal_bytes;
      }
    }
  }
  iree_hal_buffer_t* buffer = arena->buffer;
  uint64_t device_address = 0;
  for (iree_host_size_t i = 0; i < group->device_count &&
                               iree_status_is_ok(status); ++i) {
    if (!(device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    const iree_hal_queue_family_t* family =
        iree_hal_queue_family(device->dispatch);
    iree_hal_memory_scope_t memory_scope = {0};
    status = iree_hal_device_group_resolve_memory_scope(
        group->handle, (iree_hal_memory_site_t){IREE_HAL_MEMORY_SITE_QUEUE,
                                                family},
        &memory_scope);
    iree_hal_buffer_native_binding_slot_t binding_slot = {0};
    if (iree_status_is_ok(status)) {
      status = iree_hal_buffer_resolve_binding(
          buffer, memory_scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
          &binding_slot);
    }
    if (iree_status_is_ok(status)) {
      const uint64_t address =
          iree_hal_buffer_native_binding(buffer, binding_slot).device_address;
      if (!address || (device_address && address != device_address)) {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "shared arena has no common device address across group devices");
      } else {
        device_address = address;
      }
    }
  }
  // Establish a clean initial barrier generation and zero payload slots before
  // any model references the peer-visible arena. Fills run on one member's
  // transfer queue and join synchronously, so all members observe zero bytes.
  if (iree_status_is_ok(status)) {
    iree_hal_semaphore_t* ready = NULL;
    status = owner ? iree_hal_semaphore_create(
                         owner->handle, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                         IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &ready)
                   : iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                      "shared arena has no member device");
    if (iree_status_is_ok(status)) {
      const uint32_t zero = 0;
      uint64_t signal_value = 1;
      status = iree_hal_queue_fill_linear(
          owner->transfer, iree_hal_semaphore_list_empty(),
          (iree_hal_semaphore_list_t){1, &ready, &signal_value}, buffer, 0,
          arena->allocation_bytes, &zero, sizeof(zero), NULL,
          IREE_HAL_FILL_FLAG_NONE);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_semaphore_wait(ready, 1, iree_infinite_timeout(),
                                       IREE_ASYNC_WAIT_FLAG_NONE);
    }
    if (ready) {
      iree_hal_semaphore_release(ready);
    }
  }
  if (iree_status_is_ok(status)) {
    arena->device_address = device_address;
    *slot = arena;
    *out_arena = arena;
    return iree_ok_status();
  }
  return iree_status_join(status, loom_runtime_shared_arena_free(group, arena));
}

iree_status_t loom_runtime_device_group_ensure_shared_arena(
    loom_runtime_device_group_t* group, uint64_t device_mask,
    iree_device_size_t byte_length, loom_runtime_shared_arena_t** out_arena) {
  if (!group) {
    *out_arena = NULL;
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shared arena requires group devices and bytes");
  }
  return loom_runtime_device_group_ensure_arena(
      group, &group->shared_arena, device_mask, byte_length,
      group->collective_control_bytes, group->collective_stripe_bytes,
      group->collective_slots, out_arena);
}

bool loom_runtime_device_group_collective_phase_select(
    const loom_runtime_device_group_t* group) {
  return group && group->collective_phase_select;
}

iree_status_t loom_runtime_device_group_ensure_decode_arena(
    loom_runtime_device_group_t* group, uint64_t device_mask,
    iree_device_size_t byte_length, loom_runtime_shared_arena_t** out_arena) {
  *out_arena = NULL;
  if (!group || !group->collective_phase_select) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "collective decode arena requires phase selection");
  }
  return loom_runtime_device_group_ensure_arena(
      group, &group->shared_decode_arena, device_mask, byte_length, 0, 0, 0,
      out_arena);
}

uint64_t loom_runtime_shared_arena_device_address(
    const loom_runtime_shared_arena_t* arena) {
  return arena ? arena->device_address : 0;
}

iree_device_size_t loom_runtime_shared_arena_byte_length(
    const loom_runtime_shared_arena_t* arena) {
  return arena ? arena->byte_length : 0;
}

iree_status_t loom_runtime_device_group_create_pool(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_pool_options_t* options,
    loom_runtime_pool_t** out_pool) {
  *out_pool = NULL;
  if (!binding.name.size || !binding.device_mask ||
      binding.device_mask >> group->device_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pool needs a name and nonempty group membership");
  }
  for (iree_host_size_t i = 0; i < binding.name.size; ++i) {
    if ((uint8_t)binding.name.data[i] < 0x21 ||
        (uint8_t)binding.name.data[i] > 0x7e) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool names must be visible ASCII");
    }
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    if (iree_string_view_equal(group->pool_bindings[i].name, binding.name)) {
      return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                              "duplicate pool name '%.*s'",
                              (int)binding.name.size, binding.name.data);
    }
  }
  iree_hal_pool_family_access_t
      families[2 * IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_hal_pool_scope_t scope = {.families = families};
  iree_hal_queue_t* allocation_queue = NULL;
  loom_runtime_pool_options_t pool_options = *options;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (!(binding.device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    if (!allocation_queue) {
      allocation_queue = device->transfer;
    }
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(device->dispatch);
    const iree_hal_queue_family_t* transfer =
        iree_hal_queue_family(device->transfer);
    // Indirect launch counts can live in retained buffers or workspace.
    iree_hal_pool_family_access_t dispatch_access = {
        .family = dispatch,
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                 IREE_HAL_BUFFER_USAGE_TRANSFER |
                 IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
    };
    if (pool_options.coherent_system_atomics) {
      dispatch_access.requirements = IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      dispatch_access.atomics.program.system_scope_32 =
          IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
          IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
          IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD;
    }
    families[scope.family_count++] = dispatch_access;
    if (dispatch != transfer) {
      iree_hal_pool_family_access_t transfer_access = {
          .family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER};
      if (pool_options.coherent_system_atomics) {
        transfer_access.requirements =
            IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
        transfer_access.atomics.program.system_scope_32 =
            IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
            IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
            IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD;
      }
      families[scope.family_count++] = transfer_access;
    }
    const iree_hal_device_sanitizer_spec_t* sanitizer =
        iree_hal_device_spec_sanitizer(iree_hal_device_spec(device->handle));
    if (!iree_any_bit_set(sanitizer->flags,
                          IREE_HAL_DEVICE_SANITIZER_FLAG_ASAN)) {
      continue;
    }
    const iree_hal_asan_pool_options_t asan = sanitizer->asan.pool_options;
    if (pool_options.asan.mode &&
        (pool_options.asan.mode != asan.mode ||
         pool_options.asan.shadow_granule_size != asan.shadow_granule_size ||
         pool_options.asan.redzone_size != asan.redzone_size ||
         pool_options.asan.backing_alignment != asan.backing_alignment ||
         pool_options.asan.quarantine_size != asan.quarantine_size)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool '%.*s' has incompatible sanitizer policies",
                              (int)binding.name.size, binding.name.data);
    }
    pool_options.asan = asan;
  }
  IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
      group->host_allocator, group->pool_count + 1, sizeof(*group->pools),
      (void**)&group->pools));
  IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
      group->host_allocator, group->pool_count + 1,
      sizeof(*group->pool_bindings), (void**)&group->pool_bindings));
  char* name = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      group->host_allocator, binding.name.size, (void**)&name));
  memcpy(name, binding.name.data, binding.name.size);
  binding.name.data = name;
  loom_runtime_pool_t* pool = NULL;
  iree_status_t status =
      loom_runtime_pool_allocate(group->handle, scope, allocation_queue,
                                 &pool_options, group->host_allocator, &pool);
  if (!iree_status_is_ok(status)) {
    status = iree_status_annotate_f(status, "creating serving pool '%.*s'",
                                    (int)binding.name.size, binding.name.data);
    iree_allocator_free(group->host_allocator, name);
    return status;
  }
  group->pool_bindings[group->pool_count] = binding;
  group->pools[group->pool_count++] = pool;
  loom_runtime_pool_register_source(pool, &group->allocations);
  *out_pool = pool;
  return iree_ok_status();
}

iree_host_size_t loom_runtime_device_group_pool_count(
    const loom_runtime_device_group_t* group) {
  return group->pool_count;
}

loom_runtime_pool_t* loom_runtime_device_group_pool_at(
    const loom_runtime_device_group_t* group, iree_host_size_t pool_index) {
  return group->pools[pool_index];
}

const loom_runtime_pool_binding_t* loom_runtime_device_group_pool_bindings(
    const loom_runtime_device_group_t* group) {
  return group->pool_bindings;
}

iree_host_size_t loom_runtime_device_group_count(
    const loom_runtime_device_group_t* group) {
  return group->device_count;
}

iree_string_view_list_t loom_runtime_device_group_names(
    const loom_runtime_device_group_t* group) {
  return (iree_string_view_list_t){group->device_count, group->names};
}

iree_hal_device_group_t* loom_runtime_device_group_handle(
    const loom_runtime_device_group_t* group) {
  return group->handle;
}

iree_string_view_t loom_runtime_device_name(
    const loom_runtime_device_t* device) {
  return device->name;
}

loom_runtime_device_t* loom_runtime_device_group_at(
    loom_runtime_device_group_t* group, iree_host_size_t device_index) {
  return &group->devices[device_index];
}

void loom_runtime_device_trim_programs(loom_runtime_device_t* device) {
  loom_runtime_tokenizer_cache_trim(device->owner->tokenizer_cache);
  loom_runtime_jit_cache_trim(device->jit_cache);
}

iree_hal_device_t* loom_runtime_device_handle(
    const loom_runtime_device_t* device) {
  return device->handle;
}

iree_hal_command_buffer_mode_t loom_runtime_device_command_mode(
    const loom_runtime_device_t* device) {
  return device->command_mode;
}

loom_runtime_host_t* loom_runtime_device_host(
    const loom_runtime_device_t* device) {
  return device->owner->host;
}

loom_runtime_tokenizer_cache_t* loom_runtime_device_tokenizer_cache(
    const loom_runtime_device_t* device) {
  return device->owner->tokenizer_cache;
}

iree_hal_device_group_t* loom_runtime_device_group(
    const loom_runtime_device_t* device) {
  return device->owner->handle;
}

const loom_runtime_allocation_group_t* loom_runtime_device_allocation_group(
    const loom_runtime_device_t* device) {
  return &device->owner->allocations;
}

iree_status_t loom_runtime_device_host_storage(
    loom_runtime_device_t* device,
    const loom_runtime_allocation_source_t** out_source) {
  loom_runtime_allocation_source_t* source = &device->host_storage;
  if (source->pool) {
    *out_source = source;
    return iree_ok_status();
  }
  *out_source = NULL;
  const iree_hal_queue_family_t* dispatch =
      iree_hal_queue_family(device->dispatch);
  const iree_hal_queue_family_t* transfer =
      iree_hal_queue_family(device->transfer);
  const iree_hal_pool_family_access_t families[] = {
      {.family = dispatch,
       .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER},
      {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = dispatch == transfer ? 1 : 2,
      .families = families,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED,
               .properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED},
  };
  loom_runtime_device_group_t* group = device->owner;
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("source host storage");
  iree_hal_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(group->handle, scope, &options,
                                                 group->host_allocator, &pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(pool, &capabilities);
  iree_status_t status;
  if (iree_all_bits_set(capabilities.memory_type,
                        IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    status = loom_runtime_allocation_source_initialize(
        pool, &capabilities, loom_runtime_allocation_limit(&capabilities),
        group->host_allocator, source);
  } else {
    status = iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "model host storage requires cached host backing accessible by the "
        "execution device");
  }
  iree_hal_pool_release(pool);
  if (iree_status_is_ok(status)) {
    loom_runtime_allocation_group_add(&group->allocations, source);
    *out_source = source;
  }
  return status;
}

iree_hal_queue_t* loom_runtime_device_dispatch_queue(
    const loom_runtime_device_t* device) {
  return device->dispatch;
}

iree_hal_queue_t* loom_runtime_device_transfer_queue(
    const loom_runtime_device_t* device) {
  return device->transfer;
}

iree_status_t loom_runtime_device_create_execution(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    loom_runtime_execution_t** out_execution) {
  return loom_runtime_execution_create(
      device->execution_queues, loom_runtime_pool_workspace(pool),
      device->owner->host_allocator, out_execution);
}

iree_status_t loom_runtime_device_create_jit(
    loom_runtime_device_t* device, const loom_runtime_sources_t* sources,
    loom_runtime_compilation_report_t* report, loom_runtime_jit_t** out_jit) {
  const loomc_sanitizer_options_t* sanitizer =
      device->kernel_sanitizer.type == LOOMC_STRUCTURE_TYPE_NONE
          ? NULL
          : &device->kernel_sanitizer;
  const loomc_disabled_pass_options_t* disabled_passes =
      device->kernel_disabled_passes.type == LOOMC_STRUCTURE_TYPE_NONE
          ? NULL
          : &device->kernel_disabled_passes;
  return loom_runtime_jit_create_cached(device->jit_cache, device->owner->host,
                                        sources, sanitizer, disabled_passes,
                                        report, out_jit);
}
