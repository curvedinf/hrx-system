// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/jit.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/program/jit_cache.h"
#include "loom/runtime/testing/device.h"
#include "loom/runtime/testing/jit.h"
#if defined(__linux__)
#include "loom/runtime/testing/stalled_stderr.h"
#endif
#include "loomc/iree.h"
#include "loomc/workspace.h"

IREE_FLAG(string, invalid_sources, "", "Malformed source catalog.");

namespace {

using loom_runtime::testing::JitTest;
using loom_runtime::testing::loom_runtime_test_compilation_t;

// A real compiler allocation boundary, not a mocked compiler or task sink.
// Holding the first allocations proves distinct parents have entered compiler
// work concurrently before either can publish a native request.
class JitConcurrentTest : public JitTest {
 protected:
  void SetUp() override {
    JitTest::SetUp();
    if (HasFatalFailure()) {
      return;
    }
    loom_runtime_jit_release(jit_);
    jit_ = nullptr;
    const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                            IREE_SV("stage.loom")};
    const loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(directory_.c_str()),
        .count = IREE_ARRAYSIZE(providers),
        .values = providers,
    };
    IREE_ASSERT_OK(loom_runtime_jit_create(
        device_, dispatch_, loom_runtime_device_host(device_owner_), &sources,
        nullptr, /*disabled_passes=*/nullptr, &compilation_, {this, Allocate}, &jit_));
  }

  void HoldParents() {
    std::lock_guard<std::mutex> lock(mutex_);
    holding_ = GetParam() > 1;
  }

  void JoinParentEntries() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (holding_) {
      condition_.wait(lock, [&] { return entered_ >= 2; });
      holding_ = false;
      condition_.notify_all();
    }
  }

  void CheckConcurrent(bool direct_dispatch);

 private:
  static iree_status_t Allocate(void* self, iree_allocator_command_t command,
                                const void* params, void** inout_ptr) {
    auto* test = static_cast<JitConcurrentTest*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        std::this_thread::get_id() != test->owner_) {
      std::unique_lock<std::mutex> lock(test->mutex_);
      if (test->holding_) {
        ++test->entered_;
        test->condition_.notify_all();
        test->condition_.wait(lock, [&] { return !test->holding_; });
      }
    }
    const auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, params, inout_ptr);
  }

  // Outer test thread is not a compiler participant in the gate.
  std::thread::id owner_ = std::this_thread::get_id();
  // Joins the gate state and final release notification.
  std::mutex mutex_;
  // Compiler allocations wait only while the outer test holds their dependency.
  std::condition_variable condition_;
  // Number of blocked worker entries; a worker cannot enter twice while held.
  size_t entered_ = 0;
  // Armed only on multiworker runs; one-worker coverage exercises join
  // progress.
  bool holding_ = false;
};

void JitConcurrentTest::CheckConcurrent(bool direct_dispatch) {
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  struct Submissions {
    // Independent scheduling domain over the catalog's same worker pool.
    loomc_task_sink_t target;
    // Includes parents, native compilation, and device-load continuations.
    std::atomic<size_t> count = 0;
  } submissions{loom_runtime_host_preparation_sink(
      loom_runtime_device_host(device_owner_))};
  const loomc_task_sink_t sink = {
      .submit =
          [](void* payload, loomc_task_t* task) {
            auto* submissions = static_cast<Submissions*>(payload);
            ++submissions->count;
            return loomc_task_sink_submit(submissions->target, task);
          },
      .user_data = &submissions,
  };
  struct loom_runtime_test_jit_result_t {
    // Joins callback publication before the outer test consumes its output.
    std::mutex mutex;
    // Outer-thread completion notification.
    std::condition_variable condition;
    // Final callback has finished using this record.
    bool complete = false;
    // Owned callback status, consumed after the join.
    iree_status_t status = iree_ok_status();
    // Owned output independent of the source catalog.
    loom_runtime_jit_stage_t* stage = nullptr;
  } results[3];
  const iree_string_view_t roots[] = {
      direct_dispatch ? IREE_SV("increment_0") : IREE_SV("advance"),
      direct_dispatch ? IREE_SV("increment_0") : IREE_SV("selected_pair"),
      direct_dispatch ? IREE_SV("absent") : IREE_SV("invalid_argument"),
  };
  HoldParents();
  auto status = iree_ok_status();
  for (size_t i = 0; i < IREE_ARRAYSIZE(results); ++i) {
    const auto completion = [](void* payload, iree_status_t outcome,
                               loom_runtime_jit_stage_t* stage) {
      auto* result = static_cast<loom_runtime_test_jit_result_t*>(payload);
      std::lock_guard<std::mutex> lock(result->mutex);
      result->status = outcome;
      result->stage = stage;
      result->complete = true;
      result->condition.notify_one();
    };
    auto submitted =
        direct_dispatch
            ? loom_runtime_jit_compile_dispatch_async(
                  jit_, sink, roots[i], &config, completion, &results[i])
            : loom_runtime_jit_compile_async(jit_, sink, roots[i], &config,
                                             nullptr, completion, &results[i]);
    if (!iree_status_is_ok(submitted)) {
      results[i].complete = true;
    }
    status = iree_status_join(status, submitted);
  }
  JoinParentEntries();
  // Accepted jobs retain the catalog. Its final release cannot discard pending
  // native results, even when one parent fails after publishing a request.
  loom_runtime_jit_release(jit_);
  jit_ = nullptr;
  for (size_t i = 0; i < IREE_ARRAYSIZE(results); ++i) {
    auto& result = results[i];
    std::unique_lock<std::mutex> lock(result.mutex);
    result.condition.wait(lock, [&] { return result.complete; });
    if (i == 2) {
      IREE_EXPECT_STATUS_IS(direct_dispatch ? IREE_STATUS_NOT_FOUND
                                            : IREE_STATUS_INVALID_ARGUMENT,
                            result.status);
      EXPECT_EQ(result.stage, nullptr);
    } else {
      status = iree_status_join(status, result.status);
      if (result.stage && direct_dispatch) {
        dispatches_[i] = loom_runtime_jit_stage_dispatch(result.stage);
        loom_runtime_dispatch_retain(dispatches_[i]);
      } else if (result.stage) {
        status = iree_status_join(
            status, loom_runtime_jit_stage_record(
                        result.stage, iree_hal_queue_family(dispatch_),
                        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, nullptr, nullptr,
                        &commands_[i]));
      }
    }
    loom_runtime_jit_stage_free(result.stage);
  }
  IREE_ASSERT_OK(status);
  EXPECT_EQ(compilation_.commands, direct_dispatch ? 0u : 3u);
  EXPECT_EQ(compilation_.kernels, direct_dispatch ? 1u : 8u);
  // Direct roots compile in the parent; command roots publish native tasks.
  // Every new native also schedules one independent device load. Both child
  // task kinds inherit the caller's scheduling domain.
  EXPECT_EQ(submissions.count,
            IREE_ARRAYSIZE(results) +
                compilation_.kernels * (direct_dispatch ? 1 : 2));
  EXPECT_EQ(compilation_.reused_kernels, direct_dispatch ? 1u : 3u);
  EXPECT_EQ(compilation_.entries, direct_dispatch ? 2u : 10u);
  if (direct_dispatch) {
    EXPECT_EQ(dispatches_[0], dispatches_[1]);
  }
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(storage_owner_),
      iree_hal_make_pool_reservation_request(sizeof(input_), 0),
      iree_infinite_timeout(), &buffer_));
  const iree_hal_transfer_region_t upload_region_0 = {sizeof(input_), 1, 1};
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {input_.data(), buffer_, 0, &upload_region_0},
  };
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(execution_, 1, &upload, &completion));
  const iree_hal_buffer_binding_t binding = {buffer_, 0, sizeof(input_)};
  for (size_t i = 0; i < commands_.size(); ++i) {
    if (direct_dispatch) {
      iree_hal_buffer_ref_t scratch;
      IREE_ASSERT_OK(loom_runtime_dispatch_issue(
          dispatches_[i], execution_, {1, &binding}, &scratch, &completion));
    } else {
      IREE_ASSERT_OK(loom_runtime_execution_execute(
          execution_, commands_[i], {1, &binding}, &completion));
    }
  }
  const iree_hal_transfer_region_t download_region_0 = {sizeof(output_), 1, 1};
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer_, 0, output_.data(), &download_region_0},
  };
  IREE_ASSERT_OK(
      loom_runtime_execution_feedback(execution_, 1, &download, &completion));
  IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution_, completion));
  for (size_t i = 0; i < output_.size(); ++i) {
    EXPECT_EQ(output_[i], direct_dispatch
                              ? (i == 0 ? 110 : 100)
                              : 105 + i + (i == 7 ? 24 : (i == 2 ? 7 : 0)));
  }
}

TEST_P(JitConcurrentTest, SharedParentsJoinNativesAndRetainExecutableOutput) {
  CheckConcurrent(false);
}

TEST_P(JitConcurrentTest, DirectStagesJoinNativesAndRetainExecutableOutput) {
  CheckConcurrent(true);
}

INSTANTIATE_TEST_SUITE_P(SharedWorkers, JitConcurrentTest,
                         ::testing::Values(1, 4));

TEST_P(JitTest, MixedArgumentsSurviveRecordingScratchReuseAndTrim) {
  IREE_ASSERT_OK(Compile("3", 0, IREE_SV("mixed_arguments")));
  auto* host = loom_runtime_device_host(device_owner_);
  EXPECT_NE(loom_runtime_host_compiler_idle_deadline(host, 0),
            IREE_TIME_INFINITE_FUTURE);
  IREE_ASSERT_OK(
      loom_runtime_host_trim_compiler_idle(host, 0, iree_time_now()));
  EXPECT_EQ(loom_runtime_host_compiler_idle_deadline(host, 0),
            IREE_TIME_INFINITE_FUTURE);
  IREE_ASSERT_OK(Compile("5", 1, IREE_SV("mixed_arguments")));
  // Recordings retain their own arguments. Reuse the last returned arena block
  // for different host work, then release its backing before either executes.
  auto* block_pool =
      loom_runtime_host_block_pool(loom_runtime_device_host(device_owner_));
  iree_arena_allocator_t arena;
  iree_arena_initialize(block_pool, &arena);
  void* scratch = nullptr;
  const auto scratch_size =
      iree_arena_block_pool_max_allocation_size(block_pool);
  auto status = iree_arena_allocate(&arena, scratch_size, &scratch);
  if (iree_status_is_ok(status)) {
    memset(scratch, 0xA5, scratch_size);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_trim(block_pool);
  IREE_ASSERT_OK(status);
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(storage_owner_),
      iree_hal_make_pool_reservation_request(sizeof(input_), 0),
      iree_infinite_timeout(), &buffer_));
  const iree_hal_transfer_region_t upload_region_0 = {sizeof(input_), 1, 1};
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {input_.data(), buffer_, 0, &upload_region_0},
  };
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(execution_, 1, &upload, &completion));
  const iree_hal_buffer_binding_t binding = {buffer_, 0, sizeof(input_)};
  for (auto* command : commands_) {
    IREE_ASSERT_OK(loom_runtime_execution_execute(execution_, command,
                                                  {1, &binding}, &completion));
  }
  const iree_hal_transfer_region_t download_region_0 = {sizeof(output_), 1, 1};
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer_, 0, output_.data(), &download_region_0},
  };
  IREE_ASSERT_OK(
      loom_runtime_execution_feedback(execution_, 1, &download, &completion));
  IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution_, completion));
  EXPECT_EQ(output_[0], 17);
  EXPECT_EQ(output_[1], -23);
  EXPECT_EQ(output_[2], input_[2] + 5 + 7);
  for (size_t i = 3; i < output_.size(); ++i) {
    EXPECT_EQ(output_[i], input_[i]);
  }
}

std::string StatusToStringAndFree(iree_status_t status) {
  iree_allocator_t allocator = iree_allocator_system();
  char* buffer = nullptr;
  iree_host_size_t buffer_length = 0;
  std::string result = iree_status_code_string(iree_status_code(status));
  if (iree_status_to_string(status, &allocator, &buffer, &buffer_length)) {
    result.assign(buffer, buffer_length);
    iree_allocator_free(allocator, buffer);
  }
  iree_status_free(status);
  return result;
}

// An external kernel in the package of testdata/jit/extern.loom: a site of a
// region family and the int8-aiter kernel registered as one of its providers,
// with the code object the package carries beside it. The kernel is the
// fork's rms_norm_g128 as Triton compiled it for gfx908.
class JitExternTest : public JitTest {
 protected:
  // The fixture declares a gfx908 target and its code object is gfx908 code;
  // off AMDGPU it does not parse.
  static bool SkipUnlessAmdgpu() {
    return iree_string_view_equal(loom_runtime_test_device()->driver_name,
                                  IREE_SV("amdgpu"));
  }

  // Replaces the fixture's catalog with one over that package, declaring
  // |code_objects|. The module is the package's one provider.
  iree_status_t OpenPackage(
      std::initializer_list<iree_string_view_t> code_objects) {
    loom_runtime_jit_release(jit_);
    jit_ = nullptr;
    const iree_string_view_t providers[] = {IREE_SV("extern.loom")};
    const loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(directory_.c_str()),
        .count = IREE_ARRAYSIZE(providers),
        .values = providers,
        .code_object_count = code_objects.size(),
        .code_objects = code_objects.begin(),
    };
    return loom_runtime_jit_create(
        device_, dispatch_, loom_runtime_device_host(device_owner_),
        &sources, nullptr, /*disabled_passes=*/nullptr, &compilation_,
        host_allocator_, &jit_);
  }

  // Compiles the command of the module without recording it; the caller
  // reads the outcome of the binding.
  iree_status_t CompileCommand() {
    const loomc_config_options_t config = {
        nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    loom_runtime_test_compilation_t job;
    job.jit = jit_;
    job.root = IREE_SV("rms_norm_command");
    job.config = &config;
    job.Start(
        loom_runtime_host_executor(loom_runtime_device_host(device_owner_)));
    loom_runtime_jit_stage_t* stage = nullptr;
    const iree_status_t status = job.Await(&stage);
    loom_runtime_jit_stage_free(stage);
    return status;
  }
};

// A site of a region family names no kernel. Compiling its command, the
// catalog proves the site's width and target against the int8-aiter provider,
// inlines the provider, and binds the selected launch to the code object the
// package declares instead of compiling. The command's five bindings follow
// its launch signature; the provider's allocations are its transient root.
TEST_P(JitExternTest, DeclaredCodeObjectBindsAndRuns) {
  if (!SkipUnlessAmdgpu()) {
    GTEST_SKIP() << "the fixture is a gfx908 package";
  }
  IREE_ASSERT_OK(OpenPackage({IREE_SV("rms_norm_g128_fp32.co")}));
  IREE_ASSERT_OK(Compile(nullptr, 0, IREE_SV("rms_norm_command")));

  // Eight rows of 4,096 in one buffer, each role at its own 4 KiB-aligned
  // range and in binding order, the provider's transient storage after them.
  constexpr int32_t kRows = 8;
  constexpr int32_t kColumns = 4096;
  constexpr uint32_t kAlign = 4096;
  const auto aligned = [](uint32_t bytes) {
    return (bytes + kAlign - 1) / kAlign * kAlign;
  };
  constexpr uint32_t kRowBytes = kColumns * 4;
  const uint32_t kInput = 0;
  const uint32_t kOutput = kInput + aligned(kRows * kRowBytes);
  const uint32_t kWeight = kOutput + aligned(kRows * kRowBytes);
  const uint32_t kQ = kWeight + aligned(kRowBytes);
  const uint32_t kScales = kQ + aligned(kRows * kColumns);
  const uint32_t kTransient = kScales + aligned(kRows * 32 * 4);
  const uint32_t kBytes = kTransient + kAlign;
  std::vector<uint8_t> host(kBytes, 0);
  auto* input = reinterpret_cast<float*>(host.data() + kInput);
  auto* weight = reinterpret_cast<float*>(host.data() + kWeight);
  for (int32_t i = 0; i < kRows * kColumns; ++i) {
    input[i] = 0.25f * static_cast<float>(i % 997) - 124.0f;
  }
  for (int32_t i = 0; i < kColumns; ++i) {
    weight[i] = 0.5f + 0.01f * static_cast<float>(i % 257);
  }
  // The reference in double precision from the fork's definition: the
  // reciprocal square root of the mean square, the weighted row, and for
  // each group of 128 the largest magnitude over 127 and rounded quotients.
  constexpr double kEpsilon = 9.9999999999999995e-07;
  std::vector<double> reference(kRows * kColumns);
  std::vector<double> factors(kRows);
  std::vector<double> scales(kRows * (kColumns / 128));
  std::vector<double> codes(kRows * kColumns);
  for (int32_t row = 0; row < kRows; ++row) {
    double sum = 0.0;
    for (int32_t col = 0; col < kColumns; ++col) {
      sum += input[row * kColumns + col] * input[row * kColumns + col];
    }
    factors[row] = 1.0 / std::sqrt(sum / kColumns + kEpsilon);
    for (int32_t col = 0; col < kColumns; ++col) {
      reference[row * kColumns + col] = input[row * kColumns + col] *
                                        factors[row] * weight[col];
    }
    for (int32_t group = 0; group < kColumns / 128; ++group) {
      double largest = 0.0;
      for (int32_t k = 0; k < 128; ++k) {
        largest = std::max(
            largest, std::abs(reference[row * kColumns + group * 128 + k]));
      }
      const double scale = std::max(largest / 127.0, 1e-30);
      scales[row * (kColumns / 128) + group] = scale;
      for (int32_t k = 0; k < 128; ++k) {
        codes[row * kColumns + group * 128 + k] =
            std::nearbyint(reference[row * kColumns + group * 128 + k] /
                           scale);
      }
    }
  }

  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(storage_owner_),
      iree_hal_make_pool_reservation_request(kBytes, 0),
      iree_infinite_timeout(), &buffer_));
  const iree_hal_transfer_region_t whole = {kBytes, 1, 1};
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {host.data(), buffer_, 0, &whole}};
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(execution_, 1, &upload, &completion));
  const uint32_t ranges[5][2] = {
      {kInput, uint32_t(kRows * kRowBytes)},
      {kOutput, uint32_t(kRows * kRowBytes)},
      {kWeight, kRowBytes},
      {kQ, uint32_t(kRows * kColumns)},
      {kScales, uint32_t(kRows * 32 * 4)},
  };
  // The provider's side output and scratch: 4 bytes a row at 256-byte
  // alignment, then two 16-byte scratches.
  const loom_cmd_program_transient_requirement_t transient = transients_[0];
  ASSERT_EQ(transient.required_byte_length, 528u);
  ASSERT_EQ(transient.minimum_alignment, 256u);
  ASSERT_EQ(transient.binding_index, IREE_ARRAYSIZE(ranges));
  iree_hal_buffer_binding_t bindings[IREE_ARRAYSIZE(ranges) + 1] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(ranges); ++i) {
    bindings[i] = {buffer_, ranges[i][0], ranges[i][1]};
  }
  bindings[transient.binding_index] = {
      buffer_, kTransient, (uint32_t)transient.required_byte_length};
  const iree_hal_buffer_binding_table_t table = {IREE_ARRAYSIZE(bindings),
                                                bindings};
  IREE_ASSERT_OK(loom_runtime_execution_execute(execution_, commands_[0],
                                                table, &completion));
  // Transfers are accepted, not completed: the upload's source stays intact
  // and the download lands in memory of its own.
  std::vector<uint8_t> result(kBytes, 0xA5);
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer_, 0, result.data(), &whole}};
  IREE_ASSERT_OK(
      loom_runtime_execution_feedback(execution_, 1, &download, &completion));
  IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution_, completion));

  // A code can differ by one where a quotient lies within the reduction's
  // rounding of a boundary; each float output by a relative 2^-16.
  constexpr double kRelative = 1.52587890625e-05;
  auto close = [&](double actual, double expected) {
    return std::abs(actual - expected) <= kRelative * std::abs(expected);
  };
  const auto* output = reinterpret_cast<const float*>(result.data() + kOutput);
  const auto* quantized = reinterpret_cast<const int8_t*>(result.data() + kQ);
  const auto* scale = reinterpret_cast<const float*>(result.data() + kScales);
  for (int32_t i = 0; i < kRows * kColumns; ++i) {
    ASSERT_TRUE(close(output[i], reference[i]))
        << "output " << i << ": " << output[i] << " against " << reference[i];
    ASSERT_LE(std::abs(quantized[i] - codes[i]), 1.0)
        << "code " << i << ": " << (int)quantized[i] << " against " << codes[i];
  }
  for (int32_t i = 0; i < kRows * (kColumns / 128); ++i) {
    ASSERT_TRUE(close(scale[i], scales[i]))
        << "scale " << i << ": " << scale[i] << " against " << scales[i];
  }
}

// The module names a code object the package does not declare: the catalog
// builds, and the request is refused at its binding, naming the kernel.
TEST_P(JitExternTest, AnUndeclaredCodeObjectIsNotBound) {
  if (!SkipUnlessAmdgpu()) {
    GTEST_SKIP() << "the fixture is a gfx908 package";
  }
  IREE_ASSERT_OK(OpenPackage({}));
  EXPECT_THAT(StatusToStringAndFree(CompileCommand()),
              testing::HasSubstr(
                  "kernel '@rms_norm_g128' names code object "
                  "'rms_norm_g128_fp32.co', which the package does not "
                  "declare"));
}

// A declared code object that the package does not carry fails the catalog
// as it is built, before any request.
TEST_P(JitExternTest, AMissingDeclaredCodeObjectFailsTheCatalog) {
  if (!SkipUnlessAmdgpu()) {
    GTEST_SKIP() << "the fixture is a gfx908 package";
  }
  EXPECT_THAT(StatusToStringAndFree(OpenPackage({IREE_SV("absent.co")})),
              testing::HasSubstr("declared code object 'absent.co'"));
  EXPECT_EQ(jit_, nullptr);
}

class JitCacheTest : public JitTest {
 protected:
  void ReleaseProgram() override {
    for (auto* stage : stages_) {
      loom_runtime_jit_stage_free(stage);
    }
  }

  void CheckPruning(bool direct_dispatch) {
    const loomc_config_options_t config = {
        nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    auto compile = [&](iree_string_view_t root, size_t index) {
      loom_runtime_test_compilation_t job;
      job.jit = jit_;
      job.direct_dispatch = direct_dispatch;
      job.root = root;
      job.config = &config;
      job.Start(
          loom_runtime_host_executor(loom_runtime_device_host(device_owner_)));
      return job.Await(&stages_[index]);
    };
    const auto first_root =
        direct_dispatch ? IREE_SV("increment_0") : IREE_SV("advance");
    const auto second_root =
        direct_dispatch ? IREE_SV("increment_0") : IREE_SV("selected_pair");
    IREE_ASSERT_OK(compile(first_root, 0));
    const auto initial = loom_runtime_jit_cache_storage(jit_);
    EXPECT_EQ(initial.count, direct_dispatch ? 1u : 8u);
    EXPECT_GT(initial.host_bytes, 0u);
    // These clean, small programs retain source keys and native ownership,
    // not a full empty diagnostic report for every cached kernel.
    EXPECT_LT(initial.host_bytes - initial.code_bytes,
              initial.count * sizeof(loom_runtime_compilation_report_t));
    if (direct_dispatch) {
      // One small linked kernel, including its key and ownership records,
      // fits in 3 KiB without doubling the key for a trailing root name.
      EXPECT_LT(initial.host_bytes - initial.code_bytes, 3u * 1024u);
    }
    EXPECT_GT(initial.code_bytes, 0u);
    EXPECT_GT(loom_runtime_jit_stage_storage_size(stages_[0]), 0u);
    loom_runtime_jit_trim(jit_);
    const auto retained = loom_runtime_jit_cache_storage(jit_);
    EXPECT_EQ(retained.count, initial.count);
    EXPECT_EQ(retained.host_bytes, initial.host_bytes);
    EXPECT_EQ(retained.code_bytes, initial.code_bytes);

    IREE_ASSERT_OK(compile(second_root, 1));
    EXPECT_EQ(compilation_.kernels, initial.count);
    EXPECT_EQ(compilation_.reused_kernels, direct_dispatch ? 1u : 2u);
    for (size_t i = 0; i < stages_.size(); ++i) {
      if (direct_dispatch) {
        dispatches_[i] = loom_runtime_jit_stage_dispatch(stages_[i]);
        loom_runtime_dispatch_retain(dispatches_[i]);
      } else {
        IREE_ASSERT_OK(loom_runtime_jit_stage_record(
            stages_[i], iree_hal_queue_family(dispatch_),
            IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, nullptr, nullptr,
            &commands_[i]));
      }
    }
    loom_runtime_jit_stage_free(stages_[0]);
    stages_[0] = nullptr;
    loom_runtime_jit_trim(jit_);
    EXPECT_EQ(loom_runtime_jit_cache_storage(jit_).count, initial.count);
    loom_runtime_jit_stage_free(stages_[1]);
    stages_[1] = nullptr;
    loom_runtime_jit_trim(jit_);
    EXPECT_EQ(loom_runtime_jit_cache_storage(jit_).count, initial.count);

    // Weight preparation retains recordings, not compiler stages. Another
    // checkpoint with the same preparation code must reuse those live natives.
    IREE_ASSERT_OK(compile(first_root, 0));
    EXPECT_EQ(compilation_.kernels, initial.count);
    EXPECT_EQ(compilation_.reused_kernels,
              initial.count + (direct_dispatch ? 1u : 2u));
    loom_runtime_jit_stage_free(stages_[0]);
    stages_[0] = nullptr;

    // The independently retained consumers still execute after every compiled
    // stage has retired.
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(storage_owner_),
        iree_hal_make_pool_reservation_request(sizeof(input_), 0),
        iree_infinite_timeout(), &buffer_));
    const iree_hal_transfer_region_t upload_region_0 = {sizeof(input_), 1, 1};
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {input_.data(), buffer_, 0, &upload_region_0},
    };
    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(execution_, 1, &upload, &completion));
    const iree_hal_buffer_binding_t binding = {buffer_, 0, sizeof(input_)};
    for (size_t i = 0; i < stages_.size(); ++i) {
      if (direct_dispatch) {
        iree_hal_buffer_ref_t scratch;
        IREE_ASSERT_OK(loom_runtime_dispatch_issue(
            dispatches_[i], execution_, {1, &binding}, &scratch, &completion));
      } else {
        IREE_ASSERT_OK(loom_runtime_execution_execute(
            execution_, commands_[i], {1, &binding}, &completion));
      }
    }
    const iree_hal_transfer_region_t download_region_0 = {sizeof(output_), 1,
                                                          1};
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {buffer_, 0, output_.data(), &download_region_0},
    };
    IREE_ASSERT_OK(
        loom_runtime_execution_feedback(execution_, 1, &download, &completion));
    IREE_ASSERT_OK(
        loom_runtime_execution_feedback_wait(execution_, completion));
    for (size_t i = 0; i < output_.size(); ++i) {
      EXPECT_EQ(output_[i], direct_dispatch
                                ? (i == 0 ? 110 : 100)
                                : 105 + i + (i == 7 ? 24 : (i == 2 ? 7 : 0)));
    }

    for (size_t i = 0; i < stages_.size(); ++i) {
      iree_hal_command_buffer_release(commands_[i]);
      commands_[i] = nullptr;
      loom_runtime_dispatch_release(dispatches_[i]);
      dispatches_[i] = nullptr;
      loom_runtime_jit_trim(jit_);
      const auto remaining = loom_runtime_jit_cache_storage(jit_);
      if (i == 0) {
        EXPECT_EQ(remaining.count, direct_dispatch ? 1u : 2u);
        if (!direct_dispatch) {
          EXPECT_LT(remaining.host_bytes, initial.host_bytes);
          EXPECT_LT(remaining.code_bytes, initial.code_bytes);
        }
      } else {
        EXPECT_EQ(remaining.count, 0u);
        EXPECT_EQ(remaining.code_bytes, 0u);
        EXPECT_LT(remaining.host_bytes, initial.host_bytes);
      }
    }

    // Eviction preserves the immutable source index, so a later miss can
    // reconstruct the same native inputs without reopening provider files.
    IREE_ASSERT_OK(compile(first_root, 0));
    EXPECT_EQ(compilation_.kernels, initial.count * 2);
    EXPECT_EQ(loom_runtime_jit_cache_storage(jit_).count, initial.count);
  }

  void CheckFailedDiagnostics(bool direct_dispatch) {
    const loomc_config_options_t config = {
        nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    for (size_t attempt = 0; attempt < 2; ++attempt) {
      SCOPED_TRACE(attempt);
      compilation_ = {};
      loom_runtime_test_compilation_t job;
      job.jit = jit_;
      job.direct_dispatch = direct_dispatch;
      job.root = direct_dispatch ? IREE_SV("requires_host")
                                 : IREE_SV("invalid_native");
      job.config = &config;
      job.Start(
          loom_runtime_host_executor(loom_runtime_device_host(device_owner_)));
      IREE_ASSERT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            job.Await(&stages_[0]));
      if (direct_dispatch) {
        EXPECT_EQ(stages_[0], nullptr);
        EXPECT_EQ(job.layout, nullptr);
      } else {
        ASSERT_NE(stages_[0], nullptr);
        ASSERT_NE(job.layout, nullptr);
        EXPECT_EQ(job.layout, loom_runtime_jit_stage_program(stages_[0]));
        EXPECT_EQ(job.layout->requirements.rebindable_binding_count, 1u);
      }
      EXPECT_GT(compilation_.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 0u);
      ASSERT_GT(compilation_.diagnostic_count, 0u);
      EXPECT_GT(compilation_.diagnostics[0].message_length, 0u);
      // Failed native evidence survives task retirement, but failed inputs
      // are not cached. Successful siblings remain available to the retry.
      EXPECT_EQ(compilation_.kernels, direct_dispatch || attempt ? 1u : 9u);
      EXPECT_EQ(compilation_.reused_kernels,
                !direct_dispatch && attempt ? 8u : 0u);
      EXPECT_EQ(loom_runtime_jit_cache_storage(jit_).count,
                direct_dispatch ? 0u : 8u);
      loom_runtime_jit_stage_free(stages_[0]);
      stages_[0] = nullptr;
    }
    const auto diagnostic = compilation_.diagnostics[0];
    loom_runtime_jit_release(jit_);
    jit_ = nullptr;
    EXPECT_EQ(compilation_.diagnostics[0].message_length,
              diagnostic.message_length);
    EXPECT_EQ(std::string(compilation_.diagnostics[0].message,
                          sizeof(diagnostic.message)),
              std::string(diagnostic.message, sizeof(diagnostic.message)));
  }

 private:
  // Compiled-stage borrows are separate from recorded command consumers.
  std::array<loom_runtime_jit_stage_t*, 2> stages_ = {};
};

TEST_P(JitCacheTest, CommandStagesPreserveSharedNativeReuseDuringEviction) {
  CheckPruning(false);
}

TEST_P(JitCacheTest, DirectStagesPreserveSharedNativeReuseDuringEviction) {
  CheckPruning(true);
}

TEST_P(JitCacheTest, FailedCommandNativesRetainDiagnosticsWithoutCaching) {
  CheckFailedDiagnostics(false);
}

TEST_P(JitCacheTest, FailedDirectNativesRetainDiagnosticsWithoutCaching) {
  CheckFailedDiagnostics(true);
}

INSTANTIATE_TEST_SUITE_P(SharedWorkers, JitCacheTest, ::testing::Values(1, 4));

TEST_P(JitTest, StageCacheSeparatesChecksAndReportingMode) {
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("stage.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory_.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  const loomc_sanitizer_options_t trap = {
      .type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
      .structure_size = sizeof(trap),
      .reporting_mode = LOOMC_SANITIZER_REPORTING_MODE_TRAP,
  };
  auto checked = trap;
  checked.checks = LOOMC_SANITIZER_CHECK_VALUE;
  const loomc_sanitizer_options_t* policies[] = {nullptr, &trap, &checked,
                                                 &trap};
  const loomc_disabled_pass_options_t* disabled[IREE_ARRAYSIZE(policies)] = {};
  loom_runtime_jit_cache_t* cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_jit_cache_allocate(
      loom_runtime_device_handle(device_owner_),
      loom_runtime_device_dispatch_queue(device_owner_), host_allocator_,
      &cache));
  loom_runtime_jit_stage_t* stages[IREE_ARRAYSIZE(policies)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(policies); ++i) {
    SCOPED_TRACE(i);
    loom_runtime_compilation_report_t report = {};
    loom_runtime_jit_t* catalog = nullptr;
    iree_status_t status = loom_runtime_jit_create_cached(
        cache, loom_runtime_device_host(device_owner_), &sources, policies[i],
        disabled[i], &report, &catalog);
    if (iree_status_is_ok(status)) {
      status = loom_runtime_jit_compile(catalog, IREE_SV("advance_groups"),
                                        &config, &stages[i]);
    }
    IREE_EXPECT_OK(status);
    loom_runtime_jit_release(catalog);
  }
  EXPECT_NE(stages[0], stages[1]);
  EXPECT_NE(stages[1], stages[2]);
  EXPECT_NE(stages[0], stages[2]);
  EXPECT_EQ(stages[1], stages[3]);
  for (auto* stage : stages) {
    loom_runtime_jit_stage_free(stage);
  }
  loom_runtime_jit_cache_free(cache);
}

// Distinct omitted-pass sets name distinct compilation generations even
// with identical sources and sanitizer policy, while key order does not.
TEST_P(JitTest, StageCacheSeparatesDisabledPasses) {
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("stage.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory_.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  const loomc_string_view_t cse_only[] = {loomc_make_cstring_view("cse")};
  const loomc_string_view_t both[] = {loomc_make_cstring_view("cse"),
                                      loomc_make_cstring_view("canonicalize")};
  const loomc_string_view_t both_reordered[] = {
      loomc_make_cstring_view("canonicalize"), loomc_make_cstring_view("cse")};
  const loomc_disabled_pass_options_t first = {
      .type = LOOMC_STRUCTURE_TYPE_DISABLED_PASS_OPTIONS,
      .structure_size = sizeof(first),
      .keys = cse_only,
      .count = IREE_ARRAYSIZE(cse_only),
  };
  const loomc_disabled_pass_options_t second = {
      .type = LOOMC_STRUCTURE_TYPE_DISABLED_PASS_OPTIONS,
      .structure_size = sizeof(second),
      .keys = both,
      .count = IREE_ARRAYSIZE(both),
  };
  const loomc_disabled_pass_options_t reordered = {
      .type = LOOMC_STRUCTURE_TYPE_DISABLED_PASS_OPTIONS,
      .structure_size = sizeof(reordered),
      .keys = both_reordered,
      .count = IREE_ARRAYSIZE(both_reordered),
  };
  const loomc_disabled_pass_options_t* policies[] = {nullptr, &first, &second,
                                                     &reordered, &first};
  loom_runtime_jit_cache_t* cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_jit_cache_allocate(
      loom_runtime_device_handle(device_owner_),
      loom_runtime_device_dispatch_queue(device_owner_), host_allocator_,
      &cache));
  loom_runtime_jit_stage_t* stages[IREE_ARRAYSIZE(policies)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(policies); ++i) {
    SCOPED_TRACE(i);
    loom_runtime_compilation_report_t report = {};
    loom_runtime_jit_t* catalog = nullptr;
    iree_status_t status = loom_runtime_jit_create_cached(
        cache, loom_runtime_device_host(device_owner_), &sources, nullptr,
        policies[i], &report, &catalog);
    if (iree_status_is_ok(status)) {
      status = loom_runtime_jit_compile(catalog, IREE_SV("advance_groups"),
                                        &config, &stages[i]);
    }
    IREE_EXPECT_OK(status);
    loom_runtime_jit_release(catalog);
  }
  EXPECT_NE(stages[0], stages[1]);
  EXPECT_NE(stages[1], stages[2]);
  EXPECT_NE(stages[0], stages[2]);
  EXPECT_EQ(stages[2], stages[3]);
  EXPECT_EQ(stages[1], stages[4]);
  for (auto* stage : stages) {
    loom_runtime_jit_stage_free(stage);
  }
  loom_runtime_jit_cache_free(cache);
}

// A descriptor that chains another option cannot take part in the identity
// of a serving generation, so it is rejected before any compilation.
TEST_P(JitTest, DisabledPassesMustBeStandalone) {
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("stage.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory_.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  const loomc_sanitizer_options_t chained = {
      .type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
      .structure_size = sizeof(chained),
  };
  const loomc_string_view_t keys[] = {loomc_make_cstring_view("cse")};
  const loomc_disabled_pass_options_t descriptor = {
      .type = LOOMC_STRUCTURE_TYPE_DISABLED_PASS_OPTIONS,
      .structure_size = sizeof(descriptor),
      .next = &chained,
      .keys = keys,
      .count = IREE_ARRAYSIZE(keys),
  };
  loom_runtime_jit_cache_t* cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_jit_cache_allocate(
      loom_runtime_device_handle(device_owner_),
      loom_runtime_device_dispatch_queue(device_owner_), host_allocator_,
      &cache));
  loom_runtime_compilation_report_t report = {};
  loom_runtime_jit_t* catalog = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_jit_create_cached(
          cache, loom_runtime_device_host(device_owner_), &sources, nullptr,
          &descriptor, &report, &catalog));
  EXPECT_EQ(catalog, nullptr);
  loom_runtime_jit_cache_free(cache);
}

TEST_P(JitTest, DeviceCacheSharesCompleteStagesAcrossModelCatalogs) {
  loom_runtime_jit_release(jit_);
  jit_ = nullptr;
  loom_runtime_device_trim_programs(device_owner_);
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("stage.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory_.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  auto compile_direct = [&](loom_runtime_jit_stage_t** out_stage) {
    loom_runtime_test_compilation_t job;
    job.jit = jit_;
    job.direct_dispatch = true;
    job.root = IREE_SV("increment_0");
    job.config = &config;
    job.Start(
        loom_runtime_host_executor(loom_runtime_device_host(device_owner_)));
    return job.Await(out_stage);
  };
  loom_runtime_compilation_report_t first_report = {};
  IREE_ASSERT_OK(loom_runtime_device_create_jit(device_owner_, &sources,
                                                &first_report, &jit_));
  loom_runtime_jit_stage_t* first = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_jit_compile(jit_, IREE_SV("advance"), &config, &first));
  ASSERT_NE(first, nullptr);
  EXPECT_GT(first_report.kernels, 0u);
  EXPECT_EQ(first_report.reused_kernels, 0u);
  loom_runtime_jit_stage_t* first_direct = nullptr;
  IREE_ASSERT_OK(compile_direct(&first_direct));
  ASSERT_NE(first_direct, nullptr);
  loom_runtime_jit_release(jit_);
  jit_ = nullptr;

  // Reclaiming storage must not discard device-owned compiled generations.
  IREE_ASSERT_OK(loom_runtime_pool_trim(storage_owner_, 0));

  loom_runtime_compilation_report_t second_report = {};
  IREE_ASSERT_OK(loom_runtime_device_create_jit(device_owner_, &sources,
                                                &second_report, &jit_));
  // A live catalog also protects its generation against device program trim.
  loom_runtime_device_trim_programs(device_owner_);
  loom_runtime_jit_stage_t* second = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_jit_compile(jit_, IREE_SV("advance"), &config, &second));
  EXPECT_EQ(second, first);
  loom_runtime_jit_stage_t* second_direct = nullptr;
  IREE_ASSERT_OK(compile_direct(&second_direct));
  EXPECT_EQ(second_direct, first_direct);
  EXPECT_EQ(second_report.commands, 1u);
  EXPECT_EQ(second_report.kernels, 0u);
  EXPECT_GT(second_report.reused_kernels, 0u);
  EXPECT_EQ(second_report.entries, first_report.entries);

  const loomc_config_binding_t binding = {
      loomc_make_cstring_view("increment.delta"), loomc_make_cstring_view("3")};
  const loomc_config_options_t changed_config = {
      &binding, 1, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  loom_runtime_jit_stage_t* changed = nullptr;
  IREE_ASSERT_OK(loom_runtime_jit_compile(jit_, IREE_SV("advance"),
                                          &changed_config, &changed));
  EXPECT_NE(changed, first);
  EXPECT_GT(second_report.kernels, 0u);

  loom_runtime_jit_stage_free(changed);
  loom_runtime_jit_stage_free(second_direct);
  loom_runtime_jit_stage_free(first_direct);
  loom_runtime_jit_stage_free(second);
  loom_runtime_jit_stage_free(first);
  loom_runtime_jit_release(jit_);
  jit_ = nullptr;
  loom_runtime_device_trim_programs(device_owner_);

  // With all catalogs retired, explicit device trim drops cached products.
  loom_runtime_compilation_report_t rebuilt_report = {};
  IREE_ASSERT_OK(loom_runtime_device_create_jit(device_owner_, &sources,
                                                &rebuilt_report, &jit_));
  loom_runtime_jit_stage_t* rebuilt = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_jit_compile(jit_, IREE_SV("advance"), &config, &rebuilt));
  EXPECT_GT(rebuilt_report.kernels, 0u);
  loom_runtime_jit_stage_free(rebuilt);
}

TEST_P(JitTest, SourceFailureOutlivesUnconstructedCatalogAndVm) {
#if defined(__linux__)
  loom_runtime::testing::StalledStderr blocked;
  ASSERT_NO_FATAL_FAILURE(blocked.Begin());
#endif
  const std::string directory =
      std::filesystem::path(FLAG_invalid_sources).parent_path().string();
  loom_runtime_jit_t* invalid = nullptr;
  loom_runtime_compilation_report_t report = {};
  const iree_string_view_t providers[] = {IREE_SV("invalid.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  auto status = loom_runtime_jit_create(
      device_, dispatch_, loom_runtime_device_host(device_owner_), &sources,
      nullptr, /*disabled_passes=*/nullptr, &report, host_allocator_, &invalid);
  EXPECT_NE(iree_status_code(status), IREE_STATUS_OK);
  EXPECT_EQ(invalid, nullptr);
  EXPECT_GT(report.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 0u);
  ASSERT_GT(report.diagnostic_count, 0u);
  EXPECT_GT(report.diagnostics[0].line, 0u);
  EXPECT_GT(report.diagnostics[0].source_length, 0u);
  const auto message = iree_status_message(status);
  EXPECT_NE(std::string(message.data, message.size).find("invalid.loom"),
            std::string::npos);
  iree_status_free(status);
  loom_runtime_jit_release(invalid);

  const iree_string_view_t root = IREE_SVL("broken");
  // Both compiler entry paths publish owned diagnostics without writing to a
  // potentially blocked stderr sink.
  iree_const_byte_span_t image = iree_const_byte_span_empty();
  status =
      loom_runtime_jit_compile_vm(loom_runtime_host_target_environment(
                                      loom_runtime_device_host(device_owner_)),
                                  &sources, IREE_SV("invalid.loom"), 1, &root,
                                  &report, host_allocator_, &image);
  IREE_EXPECT_NOT_OK(status);
  EXPECT_EQ(image.data, nullptr);
  iree_allocator_free(host_allocator_, const_cast<uint8_t*>(image.data));
  EXPECT_GE(report.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 2u);
  EXPECT_EQ(report.commands, 0u);
}

TEST_P(JitTest, CompletedCatalogsRetireWithoutClosingSharedCompilerQueue) {
  // The first catalog is warm. Its callback may retire it before the peer
  // subscribes, so sharing lasts only as long as a live owner retains an input.
  IREE_ASSERT_OK(Compile(nullptr, 0));
  iree_hal_command_buffer_release(commands_[0]);
  commands_[0] = nullptr;
  loom_runtime_compilation_report_t peer_report = {};
  loom_runtime_jit_t* peer = nullptr;
  auto* host = loom_runtime_device_host(device_owner_);
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("stage.loom")};
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory_.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  IREE_ASSERT_OK(loom_runtime_jit_create(device_, dispatch_, host, &sources,
                                         nullptr, /*disabled_passes=*/nullptr, &peer_report, host_allocator_,
                                         &peer));
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  loom_runtime_test_compilation_t jobs[2];
  jobs[0].jit = jit_;
  jobs[0].root = IREE_SV("selected_pair");
  jobs[1].jit = peer;
  jobs[1].root = IREE_SV("advance");
  // Both catalogs are now owned through their worker completion callbacks.
  jit_ = nullptr;
  for (auto& job : jobs) {
    job.retire_catalog = true;
    job.config = &config;
    job.Start(loom_runtime_host_executor(host));
  }
  auto status = iree_ok_status();
  for (size_t i = 0; i < IREE_ARRAYSIZE(jobs); ++i) {
    loom_runtime_jit_stage_t* stage = nullptr;
    auto outcome = jobs[i].Await(&stage);
    EXPECT_EQ(jobs[i].jit, nullptr);
    if (iree_status_is_ok(outcome)) {
      outcome =
          loom_runtime_jit_stage_record(stage, iree_hal_queue_family(dispatch_),
                                        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
                                        nullptr, nullptr, &commands_[i]);
    }
    status = iree_status_join(status, outcome);
    loom_runtime_jit_stage_free(stage);
  }
  IREE_ASSERT_OK(status);
  // Catalog teardown returns scratch to the host. Inspect it after both
  // completions, when no compiler task can still mutate the sampled pools.
  uint64_t scratch_bytes = 0;
  const auto worker_count =
      iree_task_executor_worker_count(loom_runtime_host_executor(host));
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    loomc_workspace_statistics_t statistics;
    loomc_workspace_query_statistics(
        loom_runtime_host_compiler_workspace(host, i), &statistics);
    scratch_bytes += statistics.block_system_allocation_bytes;
  }
  EXPECT_GT(scratch_bytes, 0u);
  EXPECT_EQ(compilation_.entries, 10u);
  EXPECT_EQ(compilation_.kernels, 8u);
  EXPECT_EQ(compilation_.reused_kernels, 2u);
  EXPECT_EQ(peer_report.entries, 8u);
  EXPECT_EQ(peer_report.kernels + peer_report.reused_kernels, 8u);
  // Loaded executable ownership is independent of idle compiler scratch.
  IREE_ASSERT_OK(loom_runtime_host_trim_compiler(host));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(storage_owner_),
      iree_hal_make_pool_reservation_request(sizeof(input_), 0),
      iree_infinite_timeout(), &buffer_));
  const iree_hal_transfer_region_t upload_region_0 = {sizeof(input_), 1, 1};
  iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {input_.data(), buffer_, 0, &upload_region_0},
  };
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(execution_, 1, &upload, &completion));
  const iree_hal_buffer_binding_t binding = {buffer_, 0, sizeof(input_)};
  for (auto* command : commands_) {
    IREE_ASSERT_OK(loom_runtime_execution_execute(execution_, command,
                                                  {1, &binding}, &completion));
  }
  const iree_hal_transfer_region_t download_region_0 = {sizeof(output_), 1, 1};
  iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer_, 0, output_.data(), &download_region_0},
  };
  IREE_ASSERT_OK(
      loom_runtime_execution_feedback(execution_, 1, &download, &completion));
  IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution_, completion));
  for (size_t i = 0; i < output_.size(); ++i) {
    EXPECT_EQ(output_[i], 105 + i + (i == 7 ? 24 : (i == 2 ? 7 : 0)));
  }
}

TEST_P(JitTest, InvalidConfigurationLeavesCompilerReusable) {
  IREE_ASSERT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Compile("99", 0));
  ASSERT_EQ(commands_[0], nullptr);
  IREE_ASSERT_OK(Compile("3", 0));
}

TEST_P(JitTest, FailedParentRetiresCatalogAfterAcceptedNativeTasks) {
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  loom_runtime_test_compilation_t job;
  job.jit = jit_;
  job.root = IREE_SV("invalid_argument");
  job.config = &config;
  job.retire_catalog = true;
  jit_ = nullptr;
  job.Start(
      loom_runtime_host_executor(loom_runtime_device_host(device_owner_)));
  loom_runtime_jit_stage_t* stage = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, job.Await(&stage));
  EXPECT_EQ(stage, nullptr);
  EXPECT_EQ(job.jit, nullptr);
  EXPECT_EQ(compilation_.commands, 1u);
  EXPECT_EQ(compilation_.kernels, 1u);
  EXPECT_EQ(compilation_.entries, 0u);
  EXPECT_GT(compilation_.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 0u);
  loom_runtime_jit_stage_free(stage);
}

TEST_P(JitTest, InvalidRootLeavesCompilerReusable) {
  IREE_ASSERT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        Compile("3", 0, IREE_SV("absent")));
  IREE_ASSERT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        Compile("3", 0, IREE_SV("missing")));
  IREE_ASSERT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                        Compile("3", 0, IREE_SV("ambiguous")));
  IREE_ASSERT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Compile("3", 0, IREE_SV("not_command")));
  ASSERT_EQ(commands_[0], nullptr);
  IREE_ASSERT_OK(Compile("3", 0));
}

TEST_P(JitTest, CommandWithoutNativeRequests) {
  IREE_ASSERT_OK(Compile("3", 0, IREE_SV("idle")));
}

class JitReadinessTest : public JitTest {};

TEST_P(JitReadinessTest, IndependentCompletionDoesNotWaitForEarlierProduct) {
  struct DeferredNatives {
    // Shared executor preserving the catalog's worker ordinals.
    loomc_task_sink_t target;
    // Protects pending tasks while the outer observer releases the gate.
    std::mutex mutex;
    // The outer caller submits one parent before it can publish natives.
    bool parent_submitted = false;
    // After release, child continuations pass directly to the real executor.
    bool released = false;
    // Native tasks appended by that parent before its layout callback.
    loomc_task_t* head = nullptr;
    // Final queued task; ownership transfers after layout publication.
    loomc_task_t* tail = nullptr;
  } deferred{.target = loom_runtime_jit_task_sink(jit_)};
  const loomc_task_sink_t sink = {
      .submit =
          [](void* payload, loomc_task_t* task) {
            auto* deferred = static_cast<DeferredNatives*>(payload);
            std::unique_lock<std::mutex> lock(deferred->mutex);
            if (!deferred->parent_submitted || deferred->released) {
              deferred->parent_submitted = true;
              lock.unlock();
              return loomc_task_sink_submit(deferred->target, task);
            }
            if (deferred->tail) {
              deferred->tail->next = task;
            } else {
              deferred->head = task;
            }
            deferred->tail = task;
            return loomc_ok_status();
          },
      .user_data = &deferred,
  };
  struct Completion {
    // Serializes the outer observer with both producer callbacks.
    std::mutex mutex;
    // Explicit dependency events; no timing-based readiness assumptions.
    std::condition_variable condition;
    // Borrowed immutable bytes owned by the eventual stage.
    const loom_cmd_program_t* program = nullptr;
    // Terminal publication relinquished this record.
    bool complete = false;
    // Owned terminal status, consumed by the outer observer.
    iree_status_t status = iree_ok_status();
    // Owned partial or final result, independent of catalog lifetime.
    loom_runtime_jit_stage_t* stage = nullptr;
  } first, second;
  const auto completed = [](void* payload, iree_status_t status,
                            loom_runtime_jit_stage_t* stage) {
    auto* result = static_cast<Completion*>(payload);
    std::lock_guard<std::mutex> lock(result->mutex);
    result->status = status;
    result->stage = stage;
    result->complete = true;
    result->condition.notify_one();
  };
  const loomc_config_options_t config = {
      nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  // Publish the real command layout while its native tasks remain queued.
  // Neither the compiler nor its layout callback occupies a waiting worker.
  IREE_ASSERT_OK(loom_runtime_jit_compile_async(
      jit_, sink, IREE_SV("advance"), &config,
      [](void* payload, const loom_cmd_program_t* program) {
        auto* result = static_cast<Completion*>(payload);
        std::lock_guard<std::mutex> lock(result->mutex);
        result->program = program;
        result->condition.notify_one();
      },
      completed, &first));
  {
    std::unique_lock<std::mutex> lock(first.mutex);
    first.condition.wait(lock, [&] { return first.program != nullptr; });
  }
  auto status = loom_runtime_jit_compile_async(
      jit_, loom_runtime_jit_task_sink(jit_), IREE_SV("idle"), &config, nullptr,
      completed, &second);
  if (iree_status_is_ok(status)) {
    std::unique_lock<std::mutex> lock(second.mutex);
    second.condition.wait(lock, [&] { return second.complete; });
    status = second.status;
  }
  // Snapshot while the first compilation is still outstanding. Reentrant
  // publication and report access must not require a whole-catalog join.
  loom_runtime_compilation_report_t snapshot = {};
  loom_runtime_jit_report_snapshot(jit_, &snapshot);
  EXPECT_EQ(snapshot.commands, 1u);
  auto* host = loom_runtime_device_host(device_owner_);
  EXPECT_EQ(loom_runtime_host_compiler_idle_deadline(host, 0),
            IREE_TIME_INFINITE_FUTURE);
  IREE_EXPECT_OK(
      loom_runtime_host_trim_compiler_idle(host, 0, iree_time_now()));
  {
    std::lock_guard<std::mutex> lock(first.mutex);
    EXPECT_FALSE(first.complete);
  }
  loomc_task_t* pending = nullptr;
  {
    std::lock_guard<std::mutex> lock(deferred.mutex);
    EXPECT_NE(deferred.head, nullptr);
    pending = deferred.head;
    deferred.head = deferred.tail = nullptr;
    deferred.released = true;
  }
  while (pending) {
    auto* task = pending;
    pending = task->next;
    task->next = nullptr;
    IREE_ASSERT_OK(
        iree_status_from_loomc(loomc_task_sink_submit(deferred.target, task)));
  }
  {
    std::unique_lock<std::mutex> lock(first.mutex);
    first.condition.wait(lock, [&] { return first.complete; });
  }
  EXPECT_EQ(first.program, loom_runtime_jit_stage_program(first.stage));
  loom_runtime_jit_stage_free(first.stage);
  loom_runtime_jit_stage_free(second.stage);
  IREE_ASSERT_OK(iree_status_join(status, first.status));
  EXPECT_EQ(compilation_.commands, 2u);
  EXPECT_NE(loom_runtime_host_compiler_idle_deadline(host, 0),
            IREE_TIME_INFINITE_FUTURE);
}

INSTANTIATE_TEST_SUITE_P(SharedWorkers, JitReadinessTest, ::testing::Values(1));

INSTANTIATE_TEST_SUITE_P(SharedWorkers, JitTest, ::testing::Values(1, 4));
INSTANTIATE_TEST_SUITE_P(SharedWorkers, JitExternTest, ::testing::Values(1, 4));

}  // namespace
