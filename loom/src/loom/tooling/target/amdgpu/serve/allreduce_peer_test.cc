// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/dispatch.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/jit.h"
#include "loomc/config.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"

namespace {

class AllReducePeerTest : public ::testing::Test {
 protected:
  static constexpr iree_host_size_t kElements = 64;
  static constexpr iree_device_size_t kArenaBytes = 262144 * sizeof(float);

  void SetUp() override {
    IREE_ASSERT_OK(
        loom_runtime_test_host_create(1, iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
  }

  void TearDown() override {
    for (auto* execution : executions_) {
      if (execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
      }
      loom_runtime_execution_release(execution);
    }
    for (auto* command : commands_) {
      if (command) iree_hal_command_buffer_release(command);
    }
    if (arena_) iree_hal_buffer_release(arena_);
    for (auto* buffer : buffers_) {
      if (buffer) iree_hal_buffer_release(buffer);
    }
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
    if (driver_) iree_hal_driver_release(driver_);
    if (host_) loom_runtime_host_release(host_);
  }

  iree_status_t ExecuteTransfer(loom_runtime_execution_t* execution,
                                const iree_hal_transfer_operation_t& operation) {
    uint64_t value = 0;
    return loom_runtime_execution_transfer(execution, 1, &operation, &value);
  }

  loom_runtime_host_t* host_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
  iree_hal_buffer_t* arena_ = nullptr;
  std::array<iree_hal_buffer_t*, 8> buffers_ = {};
  std::array<iree_hal_command_buffer_t*, 4> commands_ = {};
  std::array<loom_runtime_execution_t*, 4> executions_ = {};
  iree_host_size_t count_ = 0;
};

TEST_F(AllReducePeerTest, PeerArenaSumsRanksAndStaysReusable) {
  iree_host_size_t device_count = 0;
  iree_hal_device_info_t* infos = nullptr;
  IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
      driver_, IREE_SV("amdgpu"), iree_allocator_system(), &device_count,
      &infos));
  if (device_count < 2) {
    iree_allocator_free(iree_allocator_system(), infos);
    GTEST_SKIP() << "requires at least two AMD GPU devices";
  }
  count_ = std::min<iree_host_size_t>(device_count, 4);
  std::vector<std::string> uris(count_), names(count_);
  std::vector<loom_runtime_device_options_t> options(count_);
  for (iree_host_size_t i = 0; i < count_; ++i) {
    uris[i] = "amdgpu://" + std::string(infos[i].path.data, infos[i].path.size);
    names[i] = "gpu" + std::to_string(i);
    options[i] = {
        .driver = driver_,
        .uri = iree_make_cstring_view(uris[i].c_str()),
        .name = iree_make_cstring_view(names[i].c_str()),
    };
  }
  iree_allocator_free(iree_allocator_system(), infos);
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, count_, options.data(), iree_allocator_system(), &group_));

  const uint64_t mask = (UINT64_C(1) << count_) - 1;
  const loom_runtime_pool_options_t pool_options = {
      .elastic = false,
      .weight_slab_size = 2 * 1024 * 1024,
      .state_slab_size = 2 * 1024 * 1024,
      .coherent_system_atomics = true,
  };
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("shared"), mask}, &pool_options, &pool));
  // The group-owned shared arena resolves one common peer address over the
  // complete device mask and reuses that allocation for later requests.
  loom_runtime_shared_arena_t* shared_arena = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_ensure_shared_arena(
      group_, mask, kArenaBytes, &shared_arena));
  ASSERT_NE(shared_arena, nullptr);
  EXPECT_GE(loom_runtime_shared_arena_byte_length(shared_arena), kArenaBytes);
  EXPECT_NE(loom_runtime_shared_arena_device_address(shared_arena), 0u);
  loom_runtime_shared_arena_t* reused_arena = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_ensure_shared_arena(
      group_, mask, kArenaBytes / 2, &reused_arena));
  EXPECT_EQ(reused_arena, shared_arena);
  EXPECT_EQ(loom_runtime_shared_arena_device_address(reused_arena),
            loom_runtime_shared_arena_device_address(shared_arena));
  EXPECT_FALSE(iree_status_is_ok(
      loom_runtime_device_group_ensure_shared_arena(group_, mask,
                                                    kArenaBytes * 2,
                                                    &reused_arena)));
  // A different membership cannot silently reuse the same arena contract.
  if (count_ > 1) {
    loom_runtime_shared_arena_t* mismatched = nullptr;
    EXPECT_FALSE(iree_status_is_ok(
        loom_runtime_device_group_ensure_shared_arena(
            group_, mask & ~(UINT64_C(1) << 1), kArenaBytes, &mismatched)));
  }
  iree_hal_pool_t* storage = loom_runtime_pool_storage(pool);
  ASSERT_NE(storage, nullptr);
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      storage, iree_hal_make_pool_reservation_request(kArenaBytes, 256),
      iree_infinite_timeout(), &arena_));
  for (iree_host_size_t i = 0; i < count_; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), pool, &executions_[i]));
  }
  // Zero the shared arena control words and slots.
  {
    const uint32_t zero = 0;
    const iree_hal_fill_region_t region = {
        .row_length = (iree_device_size_t)kArenaBytes,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = arena_,
                .region = &region,
                .pattern = &zero,
                .pattern_length = sizeof(zero),
            },
    };
    IREE_ASSERT_OK(ExecuteTransfer(executions_[0], fill));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[0]));
  }
  for (iree_host_size_t i = 0; i < count_; ++i) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        storage,
        iree_hal_make_pool_reservation_request(kElements * sizeof(float), 256),
        iree_infinite_timeout(), &buffers_[i * 2]));
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        storage,
        iree_hal_make_pool_reservation_request(kElements * sizeof(float), 256),
        iree_infinite_timeout(), &buffers_[i * 2 + 1]));
  }

  const char* srcdir = std::getenv("TEST_SRCDIR");
  const char* workspace = std::getenv("TEST_WORKSPACE");
  ASSERT_NE(srcdir, nullptr);
  ASSERT_NE(workspace, nullptr);
  const std::string base = std::string(srcdir) + "/" + workspace +
                           "/loom/src/loom/tooling/target/amdgpu/serve/testdata";
  const std::string source_path = base + "/allreduce.loom";
  const iree_string_view_t providers[] = {
      iree_make_cstring_view(source_path.c_str()),
  };
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(base.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
  };
  // Compile a rank-specific command on each device execution.
  std::array<std::string, 4> rank_values;
  std::array<std::string, 4> world_values;
  for (iree_host_size_t i = 0; i < count_; ++i) {
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, i);
    loom_runtime_compilation_report_t report = {};
    loom_runtime_jit_t* jit = nullptr;
    IREE_ASSERT_OK(loom_runtime_device_create_jit(
        device, &sources, &report, &jit));
    rank_values[i] = std::to_string(i);
    world_values[i] = std::to_string(count_);
    loomc_config_binding_t bindings[] = {
        {.key = loomc_make_cstring_view("allreduce.rank"),
         .value = loomc_make_cstring_view(rank_values[i].c_str())},
        {.key = loomc_make_cstring_view("allreduce.world"),
         .value = loomc_make_cstring_view(world_values[i].c_str())},
    };
    const loomc_config_options_t config = {
        bindings, IREE_ARRAYSIZE(bindings), {},
        LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    loom_runtime_jit_stage_t* stage = nullptr;
    IREE_ASSERT_OK(
        loom_runtime_jit_compile(jit, IREE_SV("allreduce"), &config, &stage));
    IREE_ASSERT_OK(loom_runtime_jit_stage_record(
        stage,
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, nullptr, nullptr,
        &commands_[i]));
    loom_runtime_jit_stage_free(stage);
    loom_runtime_jit_release(jit);
  }

  for (int iteration = 0; iteration < 3; ++iteration) {
    std::vector<std::vector<float>> inputs(count_);
    for (iree_host_size_t i = 0; i < count_; ++i) {
      inputs[i].resize(kElements);
      for (iree_host_size_t e = 0; e < kElements; ++e) {
        inputs[i][e] = float(iteration * 1000 + i * 64 + e + 1);
      }
      const iree_hal_transfer_region_t region = {
          .row_length = kElements * sizeof(float),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t upload = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload =
              {
                  .source = inputs[i].data(),
                  .target_buffer = buffers_[i * 2],
                  .target_offset = 0,
                  .region = &region,
              },
      };
      IREE_ASSERT_OK(ExecuteTransfer(executions_[i], upload));
      IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[i]));
    }
    // Queue all ranks asynchronously; kernels synchronize through the shared
    // arena and must not require one device to run ahead of another.
    for (iree_host_size_t i = 0; i < count_; ++i) {
      iree_hal_buffer_binding_t bindings[] = {
          {buffers_[i * 2], 0, kElements * sizeof(float)},
          {buffers_[i * 2 + 1], 0, kElements * sizeof(float)},
          {arena_, 0, kArenaBytes},
      };
      uint64_t value = 0;
      IREE_ASSERT_OK(loom_runtime_execution_execute(
          executions_[i], commands_[i],
          {IREE_ARRAYSIZE(bindings), bindings}, &value));
    }
    for (iree_host_size_t i = 0; i < count_; ++i) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[i]));
    }
    for (iree_host_size_t i = 0; i < count_; ++i) {
      std::vector<float> output(kElements, 0.0f);
      const iree_hal_transfer_region_t region = {
          .row_length = kElements * sizeof(float),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t download = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = buffers_[i * 2 + 1],
                  .source_offset = 0,
                  .target = output.data(),
                  .region = &region,
              },
      };
      IREE_ASSERT_OK(ExecuteTransfer(executions_[i], download));
      IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[i]));
      for (iree_host_size_t e = 0; e < kElements; ++e) {
        float expected = 0.0f;
        for (iree_host_size_t r = 0; r < count_; ++r) {
          expected += float(iteration * 1000 + r * 64 + e + 1);
        }
        ASSERT_FLOAT_EQ(output[e], expected)
            << "iteration " << iteration << " rank " << i << " element " << e;
      }
    }
  }
}

}  // namespace
