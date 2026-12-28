// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Measures ordered direct-dispatch submission amortization: one runtime launch
// per dispatch versus one recorded command-buffer batch submission.

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/dispatch.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"

namespace {

struct CompilationWait {
  std::mutex mutex;
  std::condition_variable condition;
  bool done = false;
  iree_status_t status = iree_ok_status();
  loom_runtime_jit_stage_t* stage = nullptr;
};

void CompilationComplete(void* user_data, iree_status_t status,
                         loom_runtime_jit_stage_t* stage) {
  auto* wait = static_cast<CompilationWait*>(user_data);
  std::lock_guard<std::mutex> lock(wait->mutex);
  wait->status = status;
  wait->stage = stage;
  wait->done = true;
  wait->condition.notify_one();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s BASE_DIRECTORY CONFIG_SOURCE STAGE_SOURCE\n",
                 argv[0]);
    return 2;
  }
  const iree_allocator_t host_allocator = iree_allocator_system();
  loom_runtime_host_t* host = nullptr;
  IREE_CHECK_OK(loom_runtime_test_host_create(4, host_allocator, &host));
  iree_hal_driver_t* driver = nullptr;
  IREE_CHECK_OK(loom_runtime_test_driver_acquire(host, &driver));
  const loom_runtime_test_device_t* test_device = loom_runtime_test_device();
  const loom_runtime_device_options_t device_options = {
      .driver = driver,
      .uri = test_device->device_uri,
      .name = IREE_SV("device"),
  };
  loom_runtime_device_group_t* group = nullptr;
  IREE_CHECK_OK(loom_runtime_device_group_allocate(
      host, 1, &device_options, host_allocator, &group));
  iree_hal_driver_release(driver);
  const loom_runtime_pool_options_t pool_options = {};
  loom_runtime_pool_t* pool = nullptr;
  IREE_CHECK_OK(loom_runtime_device_group_create_pool(
      group, {IREE_SV("pool"), 1}, &pool_options, &pool));
  loom_runtime_device_t* device = loom_runtime_device_group_at(group, 0);
  const iree_string_view_t source_names[] = {
      iree_make_cstring_view(argv[2]),
      iree_make_cstring_view(argv[3]),
  };
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(argv[1]),
      .count = IREE_ARRAYSIZE(source_names),
      .values = source_names,
  };
  loom_runtime_compilation_report_t report = {};
  loom_runtime_jit_t* jit = nullptr;
  IREE_CHECK_OK(loom_runtime_jit_create(
      loom_runtime_device_handle(device),
      loom_runtime_device_dispatch_queue(device), host, &sources, nullptr,
      /*disabled_passes=*/nullptr, &report, host_allocator, &jit));
  const loomc_config_binding_t config_bindings[] = {
      {loomc_make_cstring_view("increment.groups"),
       loomc_make_cstring_view("2")},
  };
  const loomc_config_options_t config = {
      config_bindings, 1, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  CompilationWait compilation;
  IREE_CHECK_OK(loom_runtime_jit_compile_dispatch_async(
      jit, loom_runtime_jit_task_sink(jit), IREE_SV("increment_groups"), &config,
      CompilationComplete, &compilation));
  {
    std::unique_lock<std::mutex> lock(compilation.mutex);
    compilation.condition.wait(lock, [&] { return compilation.done; });
  }
  IREE_CHECK_OK(compilation.status);
  loom_runtime_dispatch_t* dispatch =
      loom_runtime_jit_stage_dispatch(compilation.stage);
  loom_runtime_dispatch_retain(dispatch);
  loom_runtime_jit_stage_free(compilation.stage);

  loom_runtime_execution_t* execution = nullptr;
  IREE_CHECK_OK(
      loom_runtime_device_create_execution(device, pool, &execution));
  int32_t input[8] = {100, 100, 100, 100, 100, 100, 100, 100};
  iree_hal_buffer_t* buffer = nullptr;
  IREE_CHECK_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(pool),
      iree_hal_make_pool_reservation_request(sizeof(input), 0),
      iree_infinite_timeout(), &buffer));
  const iree_hal_transfer_region_t upload_region = {sizeof(input), 1, 1};
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {input, buffer, 0, &upload_region},
  };
  uint64_t completion = 0;
  IREE_CHECK_OK(
      loom_runtime_execution_transfer(execution, 1, &upload, &completion));
  const iree_hal_buffer_binding_t binding = {buffer, 0, sizeof(input)};
  // Verify ordered visibility through the feedback branch before measuring.
  std::vector<loom_runtime_dispatch_batch_entry_t> check_entries(
      2, {dispatch, {1, &binding}});
  int32_t output[8] = {};
  IREE_CHECK_OK(loom_runtime_dispatch_batch_issue(
      check_entries.data(), check_entries.size(), execution, host_allocator,
      &completion));
  const iree_hal_transfer_region_t download_region = {sizeof(output), 1, 1};
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer, 0, output, &download_region},
  };
  IREE_CHECK_OK(loom_runtime_execution_feedback(execution, 1, &download,
                                                &completion));
  IREE_CHECK_OK(
      loom_runtime_execution_feedback_wait(execution, completion));
  for (size_t i = 0; i < IREE_ARRAYSIZE(output); ++i) {
    if (output[i] != (i < 2 ? 114 : 100)) {
      std::fprintf(stderr, "dispatch batch correctness failed at %zu: %d\n", i,
                   output[i]);
      return 1;
    }
  }
  std::printf("correctness=passed expected=114/114 rest=100\n");

  constexpr size_t kDispatchesPerBatch = 8;
  std::vector<loom_runtime_dispatch_batch_entry_t> entries(kDispatchesPerBatch,
                                                            {dispatch, {1, &binding}});
  iree_hal_buffer_ref_t scratch = {};
  constexpr size_t kWarmupRounds = 8;
  constexpr size_t kMeasuredRounds = 32;
  for (size_t i = 0; i < kWarmupRounds; ++i) {
    IREE_CHECK_OK(loom_runtime_dispatch_batch_issue(
        entries.data(), entries.size(), execution, host_allocator,
        &completion));
    IREE_CHECK_OK(loom_runtime_execution_wait(execution, completion));
    for (size_t j = 0; j < kDispatchesPerBatch; ++j) {
      IREE_CHECK_OK(loom_runtime_dispatch_issue(
          dispatch, execution, {1, &binding}, &scratch, &completion));
    }
    IREE_CHECK_OK(loom_runtime_execution_wait(execution, completion));
  }
  struct Timing {
    uint64_t host_submit_ns;
    uint64_t completion_ns;
  };
  std::vector<Timing> direct_samples;
  std::vector<Timing> batch_samples;
  direct_samples.reserve(kMeasuredRounds);
  batch_samples.reserve(kMeasuredRounds);
  for (size_t round = 0; round < kMeasuredRounds; ++round) {
    bool batched_first = (round & 1) != 0;
    for (int pass = 0; pass < 2; ++pass) {
      const bool batched = (pass == 0) == batched_first;
      auto start = std::chrono::steady_clock::now();
      if (batched) {
        IREE_CHECK_OK(loom_runtime_dispatch_batch_issue(
            entries.data(), entries.size(), execution, host_allocator,
            &completion));
      } else {
        for (size_t i = 0; i < kDispatchesPerBatch; ++i) {
          IREE_CHECK_OK(loom_runtime_dispatch_issue(
              dispatch, execution, {1, &binding}, &scratch, &completion));
        }
      }
      auto submitted = std::chrono::steady_clock::now();
      IREE_CHECK_OK(loom_runtime_execution_wait(execution, completion));
      auto completed = std::chrono::steady_clock::now();
      const Timing timing = {
          .host_submit_ns =
              (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                  submitted - start)
                  .count(),
          .completion_ns =
              (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                  completed - start)
                  .count(),
      };
      (batched ? batch_samples : direct_samples).push_back(timing);
    }
  }
  auto median = [](std::vector<Timing> samples, uint64_t Timing::*field) {
    std::sort(samples.begin(), samples.end(),
              [field](const Timing& lhs, const Timing& rhs) {
                return lhs.*field < rhs.*field;
              });
    return samples[samples.size() / 2].*field;
  };
  const uint64_t direct_submit = median(direct_samples, &Timing::host_submit_ns);
  const uint64_t batch_submit = median(batch_samples, &Timing::host_submit_ns);
  const uint64_t direct_complete =
      median(direct_samples, &Timing::completion_ns);
  const uint64_t batch_complete = median(batch_samples, &Timing::completion_ns);
  std::printf(
      "dispatches_per_batch=%zu\n"
      "direct_submit_p50_ns=%" PRIu64
      " batch_submit_p50_ns=%" PRIu64
      " direct_submit_per_dispatch_ns=%" PRIu64
      " batch_submit_per_dispatch_ns=%" PRIu64 "\n"
      "direct_complete_p50_ns=%" PRIu64
      " batch_complete_p50_ns=%" PRIu64
      " direct_complete_per_dispatch_ns=%" PRIu64
      " batch_complete_per_dispatch_ns=%" PRIu64 "\n",
      kDispatchesPerBatch, direct_submit, batch_submit,
      direct_submit / kDispatchesPerBatch,
      batch_submit / kDispatchesPerBatch, direct_complete, batch_complete,
      direct_complete / kDispatchesPerBatch,
      batch_complete / kDispatchesPerBatch);
  IREE_CHECK_OK(loom_runtime_execution_drain(execution));
  iree_hal_buffer_release(buffer);
  loom_runtime_dispatch_release(dispatch);
  loom_runtime_jit_release(jit);
  loom_runtime_execution_release(execution);
  IREE_CHECK_OK(loom_runtime_device_group_free(group));
  loom_runtime_host_release(host);
  return 0;
}
