// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/testing/device.h"

namespace {

class DevicePeerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
  }

  void TearDown() override {
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
    if (driver_) {
      iree_hal_driver_release(driver_);
    }
    if (host_) {
      loom_runtime_host_release(host_);
    }
  }

  loom_runtime_host_t* host_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
};

TEST_F(DevicePeerTest, MultiDevicePoolSharesDeviceAddress) {
  iree_host_size_t device_count = 0;
  iree_hal_device_info_t* infos = nullptr;
  IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
      driver_, IREE_SV("amdgpu"), iree_allocator_system(), &device_count,
      &infos));
  if (device_count < 2) {
    iree_allocator_free(iree_allocator_system(), infos);
    GTEST_SKIP() << "requires at least two AMD GPU devices";
  }
  const iree_host_size_t count = std::min<iree_host_size_t>(device_count, 4);
  std::vector<std::string> uris(count), names(count);
  std::vector<loom_runtime_device_options_t> options(count);
  for (iree_host_size_t i = 0; i < count; ++i) {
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
      host_, count, options.data(), iree_allocator_system(), &group_));

  const uint64_t mask = (UINT64_C(1) << count) - 1;
  const loom_runtime_pool_options_t pool_options = {
      .elastic = false,
      .weight_slab_size = 2 * 1024 * 1024,
      .state_slab_size = 2 * 1024 * 1024,
  };
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("shared"), mask}, &pool_options, &pool));
  iree_hal_pool_t* storage = loom_runtime_pool_storage(pool);
  ASSERT_NE(storage, nullptr);

  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      storage, iree_hal_make_pool_reservation_request(4096, 256),
      iree_infinite_timeout(), &buffer));
  ASSERT_NE(buffer, nullptr);

  const iree_hal_device_group_t* hal_group =
      loom_runtime_device_group(loom_runtime_device_group_at(group_, 0));
  uint64_t common_address = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, i);
    const iree_hal_queue_family_t* family =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
    iree_hal_memory_scope_t scope = {};
    IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
        hal_group, {IREE_HAL_MEMORY_SITE_QUEUE, family}, &scope));
    iree_hal_buffer_native_binding_slot_t slot = {};
    IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
        storage, scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
    const uint64_t address =
        iree_hal_buffer_native_binding(buffer, slot).device_address;
    EXPECT_NE(address, 0u);
    if (!i) {
      common_address = address;
    } else {
      EXPECT_EQ(address, common_address)
          << "device " << i << " resolved a different shared address";
    }
  }
  // Every device can fill and read the common backing through its own queue.
  std::vector<loom_runtime_execution_t*> executions(count, nullptr);
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, i);
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device, pool,
                                                        &executions[i]));
  }
  std::vector<uint32_t> outputs(count, 0);
  for (iree_host_size_t writer = 0; writer < count; ++writer) {
    const uint32_t pattern = 0x51A70000u + (uint32_t)writer;
    const iree_hal_fill_region_t fill_region = {
        .row_length = sizeof(pattern),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = buffer,
                .region = &fill_region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t value = 0;
    IREE_ASSERT_OK(loom_runtime_execution_transfer(executions[writer], 1,
                                                   &fill, &value));
    auto source_frontier =
        loom_runtime_execution_frontier(executions[writer]);
    for (iree_host_size_t reader = 0; reader < count; ++reader) {
      if (reader == writer) {
        continue;
      }
      const iree_hal_transfer_region_t download_region = {
          .row_length = sizeof(outputs[reader]),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t download = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = buffer,
                  .target = &outputs[reader],
                  .region = &download_region,
              },
      };
      // Cross-device timeline dependency: the reader waits on the writer's
      // published frontier before reading the shared backing.
      const iree_hal_semaphore_list_t waits = {
          1, &source_frontier.semaphores[0], &source_frontier.values[0]};
      IREE_ASSERT_OK(loom_runtime_execution_barrier(executions[reader], waits));
      IREE_ASSERT_OK(loom_runtime_execution_transfer(executions[reader], 1,
                                                     &download, &value));
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(executions[i]));
      if (i != writer) {
        EXPECT_EQ(outputs[i], pattern)
            << "device " << i << " missed peer write from " << writer;
      }
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_execution_release(executions[i]);
  }
  iree_hal_buffer_release(buffer);
  EXPECT_TRUE(loom_runtime_pool_prepare_release(pool));
}


TEST_F(DevicePeerTest, SmallUpdateTransferCompletes) {
  iree_host_size_t device_count = 0;
  iree_hal_device_info_t* infos = nullptr;
  IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
      driver_, IREE_SV("amdgpu"), iree_allocator_system(), &device_count,
      &infos));
  if (!device_count) {
    iree_allocator_free(iree_allocator_system(), infos);
    GTEST_SKIP() << "requires an AMD GPU device";
  }
  std::string uri =
      "amdgpu://" + std::string(infos[0].path.data, infos[0].path.size);
  iree_allocator_free(iree_allocator_system(), infos);
  loom_runtime_device_options_t options = {
      .driver = driver_,
      .uri = iree_make_cstring_view(uri.c_str()),
      .name = IREE_SV("gpu0"),
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &options, iree_allocator_system(), &group_));
  const loom_runtime_pool_options_t pool_options = {
      .elastic = false,
      .weight_slab_size = 2 * 1024 * 1024,
      .state_slab_size = 2 * 1024 * 1024,
  };
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("shared"), 1}, &pool_options, &pool));
  loom_runtime_execution_t* execution = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_create_execution(
      loom_runtime_device_group_at(group_, 0), pool, &execution));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(pool),
      iree_hal_make_pool_reservation_request(256, 256),
      iree_infinite_timeout(), &buffer));
  uint32_t source[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  uint32_t output[4] = {};
  const iree_hal_transfer_region_t region = {
      .row_length = sizeof(source),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t update = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
      .update =
          {
              .source_buffer = source,
              .target_buffer = buffer,
              .region = &region,
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(loom_runtime_execution_transfer(execution, 1, &update, &value));
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = buffer,
              .target = output,
              .region = &region,
          },
  };
  IREE_ASSERT_OK(loom_runtime_execution_transfer(execution, 1, &download, &value));
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  EXPECT_EQ(output[0], source[0]);
  EXPECT_EQ(output[1], source[1]);
  EXPECT_EQ(output[2], source[2]);
  EXPECT_EQ(output[3], source[3]);
  iree_hal_buffer_release(buffer);
  loom_runtime_execution_release(execution);
  EXPECT_TRUE(loom_runtime_pool_prepare_release(pool));
}

}  // namespace
