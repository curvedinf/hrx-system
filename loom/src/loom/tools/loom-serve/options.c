// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-serve/options.h"

#include "iree/base/internal/json.h"
#include "iree/base/internal/path.h"
#include "iree/base/tooling/flags.h"
#include "iree/io/file_contents.h"
#include "iree/tooling/device_flags.h"
#include "loom/tooling/cli/loomc_options.h"
#include "loom/tooling/cli/sanitizer_flags.h"

IREE_FLAG(string, launch_fusion, "both",
          "Command compiler launch fusion: off, analyze, horizontal, vertical, "
          "both, overlap (without fusion), both-overlap.");
IREE_FLAG_LIST(string, disable_pass,
               "Pass key omitted from every kernel pipeline. Repeat for "
               "multiple passes. A key no pipeline runs fails the request." " A combine.<provider> key leaves that source-combine provider out of every combine pass instead of removing a pass.");
IREE_FLAG(int32_t, collective_control_bytes, 2097152,
          "Size of the collective arena prefix requiring system atomic access. "
          "A positive value enables device-local peer placement for the "
          "remaining ordinary payload; the default reserves a 2 MiB control "
          "prefix. Zero keeps the entire arena coherent.");
IREE_FLAG(int32_t, collective_slots, 0,
          "Repeat the coherent prefix in each equally sized slot of a "
          "collective ring. Zero selects a single slot.");
IREE_FLAG(int32_t, collective_stripe_bytes, 2097152,
          "Stripe ordinary peer payloads across rank devices at this page "
          "multiple in bytes; the default stripes at 2 MiB. Zero selects a "
          "single owner.");
IREE_FLAG(bool, collective_phase_select, false,
          "Keep a separate coherent collective arena for decode while the "
          "configured placement policy serves prefill.");
IREE_FLAG(int32_t, collective_owner_ordinal, 0,
          "Device ordinal that owns the collective payload when peer placement "
          "is enabled. Zero keeps the first member device.");
IREE_FLAG(int32_t, workers, 8,
          "Shared CPU workers for compilation, scheduling and media jobs.");
IREE_FLAG(bool, reuse_stage_workspace, false,
          "Reuse one persistent command workspace across serialized text "
          "stages instead of allocating transient workspace per execution.");
IREE_FLAG(int32_t, decode_batch_size, 0,
          "Maximum row-1 decode tokens chained on device per host invocation. "
          "Zero or one disables; values 2..15 require a package built with "
          "the decode batch update stage.");
IREE_FLAG(int32_t, persistent_decode_batch_size, 0,
          "Maximum steps in one reusable resident persistent decode dispatch "
          "batch. Zero or one disables; values 2..15 require a package built "
          "with the four-binding schedule advance stage.");
IREE_FLAG(string, devices, "",
          "Machine JSON with named devices and explicit storage pools. "
          "Mutually exclusive "
          "with --device and single-device queue/memory/idle options.");
IREE_FLAG(string, wait_mode, "",
          "Device completion policy for all devices: active favors latency; "
          "blocking disables optional polling. Requests remain asynchronous. "
          "Overrides wait_mode in --devices; default active.");
IREE_FLAG(string, pool_backing, "",
          "Elastic backing shares demand-committed parameter, state, and "
          "workspace slabs. Fixed backing commits retained storage eagerly. "
          "This single-device option defaults to elastic.");
IREE_FLAG(string, weight_slab_bytes, "",
          "Reusable physical slab size for elastic parameters and shared "
          "workspace (default 1 GiB). Coarse slabs reduce native allocation "
          "and mapping work; loading streams through independent bounded "
          "read windows. Zero selects "
          "the allocator recommendation. Accepts byte counts or size strings "
          "such as 1gib. Ignored for fixed backing.");
IREE_FLAG(string, state_slab_bytes, "",
          "Physical commitment/reclamation granularity for elastic mutable "
          "state (default 64 MiB). Logical tensor and KV block sizes are "
          "unchanged. Zero selects the allocator recommendation. Ignored "
          "for fixed backing. Accepts byte counts or size strings such as "
          "64mib.");
IREE_FLAG(string, memory_bytes, "",
          "Elastic pool budget in bytes. Zero uses the smallest reported "
          "physical capacity or native allocation limit. A nonzero budget "
          "requires elastic backing and can tighten that limit. Ordinary "
          "native buffers, host snapshots, and driver overhead are outside "
          "this budget. Accepts byte counts or size strings such as 64gib. "
          "Use --devices for named pools.");
IREE_FLAG(string, memory_prewarm_bytes, "",
          "Acquire reusable elastic state-page backing before serving, e.g. "
          "1gib. Rounded up to whole physical slabs within --memory_bytes. "
          "Pressure or explicit trim can release idle slabs. Default zero.");
IREE_FLAG(string, workspace_idle_ms, "",
          "Single-device workspace idle expiry in milliseconds; default zero "
          "disables automatic release.");
IREE_FLAG(string, parameter_idle_ms, "",
          "Single-device unpinned parameter idle expiry in milliseconds; "
          "default zero disables automatic deactivation. Sessions and history "
          "remain resident.");

iree_status_t loom_serve_host_create_from_flags(
    const loom_runtime_compiler_options_t* compiler_options,
    iree_allocator_t host_allocator, loom_runtime_host_t** out_host) {
  loom_runtime_compiler_options_t local = {0};
  if (compiler_options) {
    local = *compiler_options;
  }
  const iree_string_view_t mode = iree_make_cstring_view(FLAG_launch_fusion);
  const bool overlap_only = iree_string_view_equal(mode, IREE_SV("overlap"));
  const bool both_overlap =
      iree_string_view_equal(mode, IREE_SV("both-overlap"));
  const bool region = iree_string_view_equal(mode, IREE_SV("region"));
  if (overlap_only || both_overlap) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_OVERLAP_INDEPENDENT;
  }
  if (region) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_REGION_SCHEDULE;
  }
  if (overlap_only || iree_string_view_equal(mode, IREE_SV("off"))) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_DISABLE_HORIZONTAL |
                          LOOM_RUNTIME_FUSION_DISABLE_VERTICAL;
  } else if (iree_string_view_equal(mode, IREE_SV("analyze"))) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_ANALYZE_ONLY;
  } else if (iree_string_view_equal(mode, IREE_SV("horizontal"))) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_DISABLE_VERTICAL;
  } else if (iree_string_view_equal(mode, IREE_SV("vertical"))) {
    local.fusion_flags |= LOOM_RUNTIME_FUSION_DISABLE_HORIZONTAL;
  } else if (!both_overlap && !region &&
             !iree_string_view_equal(mode, IREE_SV("both"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid --launch_fusion=%s", FLAG_launch_fusion);
  }
  return loom_runtime_host_create((iree_host_size_t)FLAG_workers, NULL,
                                  compiler_options ? &local : NULL,
                                  host_allocator, out_host);
}

bool loom_serve_reusable_stage_workspace_from_flags(void) {
  return FLAG_reuse_stage_workspace;
}

int32_t loom_serve_decode_batch_size_from_flags(void) {
  return FLAG_decode_batch_size;
}

int32_t loom_serve_persistent_decode_batch_size_from_flags(void) {
  return FLAG_persistent_decode_batch_size;
}

static iree_status_t loom_serve_device_configuration_initialize_options_impl(
    const loom_serve_device_configuration_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_device_configuration_t* out_configuration) {
  if (options->configuration_path.size) {
    if (options->device_uris.count || options->pool_backing.size ||
        options->weight_slab_bytes.size || options->state_slab_bytes.size ||
        options->memory_bytes.size || options->memory_prewarm_bytes.size ||
        options->workspace_idle_ms.size || options->parameter_idle_ms.size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--devices cannot be combined with --device or "
          "single-device backing, slab, memory, or idle flags");
    }
    iree_io_file_contents_t* contents = NULL;
    IREE_RETURN_IF_ERROR(iree_io_file_contents_read(options->configuration_path,
                                                    host_allocator, &contents));
    iree_status_t status = loom_serve_device_configuration_initialize(
        iree_make_string_view((const char*)contents->const_buffer.data,
                              contents->const_buffer.data_length),
        host_allocator, out_configuration);
    iree_io_file_contents_free(contents);
    IREE_RETURN_IF_ERROR(status);
  } else {
    if (!options->device_uris.count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--device is required, or provide --devices=path.json");
    }
    if (options->device_uris.count != 1) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "multiple devices require named entries in --devices=path.json");
    }
    IREE_RETURN_IF_ERROR(loom_serve_device_configuration_initialize_uri(
        options->device_uris.values[0], host_allocator, out_configuration));
    loom_runtime_pool_options_t* pool_options =
        &out_configuration->pools[0].options;
    if (iree_string_view_equal(options->pool_backing, IREE_SV("fixed"))) {
      pool_options->elastic = false;
    } else if (options->pool_backing.size &&
               !iree_string_view_equal(options->pool_backing,
                                       IREE_SV("elastic"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool_backing must be elastic or fixed");
    }
    const iree_string_view_t values[] = {
        options->weight_slab_bytes, options->state_slab_bytes,
        options->memory_bytes,      options->memory_prewarm_bytes,
        options->workspace_idle_ms, options->parameter_idle_ms};
    const char* names[] = {"weight_slab_bytes", "state_slab_bytes",
                           "memory_bytes",      "memory_prewarm_bytes",
                           "workspace_idle_ms", "parameter_idle_ms"};
    uint64_t numbers[] = {pool_options->weight_slab_size,
                          pool_options->state_slab_size,
                          0,
                          0,
                          0,
                          0};
    iree_status_t status = iree_ok_status();
    for (iree_host_size_t i = 0;
         i < IREE_ARRAYSIZE(values) && iree_status_is_ok(status); ++i) {
      if (values[i].size) {
        if (i < 4) {
          iree_device_size_t size = 0;
          status = iree_string_view_parse_device_size(values[i], &size);
          numbers[i] = size;
        } else {
          status = iree_json_parse_uint64(values[i], &numbers[i]);
        }
        if (!iree_status_is_ok(status)) {
          status = iree_status_annotate_f(status, "--%s", names[i]);
        }
      }
    }
    IREE_RETURN_IF_ERROR(status);
    if (numbers[4] > INT64_MAX / 1000000 || numbers[5] > INT64_MAX / 1000000) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "pool idle interval is out of range");
    }
    pool_options->weight_slab_size = (iree_device_size_t)numbers[0];
    pool_options->state_slab_size = (iree_device_size_t)numbers[1];
    pool_options->memory_limit = numbers[2];
    pool_options->memory_prewarm_bytes = numbers[3];
    IREE_RETURN_IF_ERROR(loom_runtime_pool_options_validate(pool_options));
    out_configuration->idle[0] = (loom_runtime_pool_idle_policy_t){
        .workspace_timeout = (iree_duration_t)numbers[4] * 1000000,
        .parameter_timeout = (iree_duration_t)numbers[5] * 1000000};
  }
  if (options->wait_mode.size) {
    IREE_RETURN_IF_ERROR(loom_serve_device_configuration_set_wait_mode(
                             out_configuration, options->wait_mode),
                         "--wait_mode");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_device_configuration_initialize_from_options(
    const loom_serve_device_configuration_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_device_configuration_t* out_configuration) {
  *out_configuration = (loom_serve_device_configuration_t){0};
  iree_status_t status =
      loom_serve_device_configuration_initialize_options_impl(
          options, host_allocator, out_configuration);
  if (!iree_status_is_ok(status)) {
    loom_serve_device_configuration_deinitialize(out_configuration);
  }
  return status;
}

iree_status_t loom_serve_device_configuration_initialize_from_flags(
    iree_allocator_t host_allocator,
    loom_serve_device_configuration_t* out_configuration) {
  const loom_serve_device_configuration_options_t configuration_options = {
      .configuration_path = iree_make_cstring_view(FLAG_devices),
      .device_uris = iree_hal_device_flag_list(),
      .wait_mode = iree_make_cstring_view(FLAG_wait_mode),
      .pool_backing = iree_make_cstring_view(FLAG_pool_backing),
      .weight_slab_bytes = iree_make_cstring_view(FLAG_weight_slab_bytes),
      .state_slab_bytes = iree_make_cstring_view(FLAG_state_slab_bytes),
      .memory_bytes = iree_make_cstring_view(FLAG_memory_bytes),
      .memory_prewarm_bytes = iree_make_cstring_view(FLAG_memory_prewarm_bytes),
      .workspace_idle_ms = iree_make_cstring_view(FLAG_workspace_idle_ms),
      .parameter_idle_ms = iree_make_cstring_view(FLAG_parameter_idle_ms),
  };
  return loom_serve_device_configuration_initialize_from_options(
      &configuration_options, host_allocator, out_configuration);
}

iree_status_t loom_serve_device_group_allocate(
    loom_runtime_host_t* host, iree_hal_driver_registry_t* driver_registry,
    loom_serve_device_configuration_t* configuration,
    iree_allocator_t host_allocator, loom_runtime_device_group_t** out_group,
    iree_hal_profiling_from_flags_t** out_profiling) {
  *out_group = NULL;
  *out_profiling = NULL;
  loomc_sanitizer_options_t sanitizer_storage;
  const loomc_sanitizer_options_t* sanitizer = NULL;
  IREE_RETURN_IF_ERROR(loom_tooling_cli_loomc_sanitizer_options_from_flags(
      &sanitizer_storage, &sanitizer));
  // The descriptor stands alone; the device links it ahead of the sanitizer.
  loomc_disabled_pass_options_t disabled_pass_storage;
  const iree_flag_string_list_t disabled_passes = FLAG_disable_pass_list();
  const loomc_disabled_pass_options_t* disabled_passes_options =
      loom_tooling_cli_make_loomc_disabled_pass_options(
          disabled_passes.count, disabled_passes.values, /*next=*/NULL,
          &disabled_pass_storage);
  bool retain_profile_metadata = false;
  IREE_RETURN_IF_ERROR(
      iree_hal_profiling_from_flags_requires_retained_command_buffer_metadata(
          &retain_profile_metadata));
  iree_status_t status = iree_ok_status();
  struct {
    // URI scheme borrowed from decoded configuration through this function.
    iree_string_view_t name;
    // Retained configured driver released after group creation.
    iree_hal_driver_t* handle;
  } drivers[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT] = {0};
  iree_host_size_t driver_count = 0;
  if (FLAG_collective_slots < 0 ||
      (FLAG_collective_slots && !FLAG_collective_control_bytes)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "collective slots require a control prefix and a nonnegative count");
  }
  if (FLAG_collective_stripe_bytes < 0 ||
      (FLAG_collective_stripe_bytes && !FLAG_collective_control_bytes)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "collective stripe requires a control prefix and a nonnegative size");
  }
  if (FLAG_collective_control_bytes < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective_control_bytes must be nonnegative");
  }
  if (FLAG_collective_owner_ordinal < 0 ||
      (FLAG_collective_owner_ordinal && !FLAG_collective_control_bytes)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "collective owner requires a control prefix and a nonnegative ordinal");
  }
  loom_runtime_device_options_t* options = configuration->options;
  for (iree_host_size_t i = 0;
       i < configuration->count && iree_status_is_ok(status); ++i) {
    const iree_string_view_t name = iree_uri_schema(options[i].uri);
    iree_host_size_t driver_index = 0;
    while (driver_index < driver_count &&
           !iree_string_view_equal(name, drivers[driver_index].name)) {
      ++driver_index;
    }
    if (driver_index == driver_count) {
      drivers[driver_index].name = name;
      if (iree_string_view_equal(name, IREE_SV("task"))) {
        drivers[driver_index].handle = loom_runtime_host_task_driver(host);
        iree_hal_driver_retain(drivers[driver_index].handle);
      } else if (!driver_registry) {
        status = iree_make_status(IREE_STATUS_NOT_FOUND,
                                  "no linked HAL driver for URI scheme '%.*s'",
                                  (int)name.size, name.data);
      } else {
        status = iree_hal_driver_registry_acquire_driver(
            driver_registry, name, &drivers[driver_index].handle);
      }
      if (iree_status_is_ok(status)) {
        ++driver_count;
      }
    }
    options[i].driver = drivers[driver_index].handle;
    options[i].retain_profile_metadata = retain_profile_metadata;
    options[i].kernel_sanitizer = sanitizer;
    options[i].kernel_disabled_passes = disabled_passes_options;
    options[i].collective_control_bytes =
        (uint32_t)FLAG_collective_control_bytes;
    options[i].collective_slots = (uint32_t)FLAG_collective_slots;
    options[i].collective_stripe_bytes = (uint32_t)FLAG_collective_stripe_bytes;
    options[i].collective_owner_ordinal = (uint32_t)FLAG_collective_owner_ordinal;
    options[i].collective_phase_select = FLAG_collective_phase_select;
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_device_group_allocate(
        host, configuration->count, options, host_allocator, out_group);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_begin_device_group_profiling_from_flags(
        loom_runtime_device_group_handle(*out_group), host_allocator,
        out_profiling);
  }
  for (iree_host_size_t i = 0;
       i < configuration->pool_count && iree_status_is_ok(status); ++i) {
    const loom_serve_pool_configuration_t* declaration =
        &configuration->pools[i];
    loom_runtime_pool_t* pool = NULL;
    status = loom_runtime_device_group_create_pool(
        *out_group, declaration->binding, &declaration->options, &pool);
  }
  for (iree_host_size_t i = 0; i < driver_count; ++i) {
    iree_hal_driver_release(drivers[i].handle);
  }
  for (iree_host_size_t i = 0; i < configuration->count; ++i) {
    options[i].driver = NULL;
    options[i].kernel_sanitizer = NULL;
    options[i].kernel_disabled_passes = NULL;
  }
  return status;
}
