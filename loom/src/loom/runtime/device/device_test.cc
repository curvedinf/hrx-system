// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/device/device.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/collective_layout.h"

namespace {

TEST(CollectiveLayoutTest, PreservesByteOrderAndControlPageForEveryStripe) {
  for (auto members : {2u, 3u, 4u, 8u}) {
    for (auto stripe : {0u, 4096u, 16384u, 131072u}) {
      loom_runtime_collective_layout_t layout;
      IREE_ASSERT_OK(loom_runtime_collective_layout_plan(
          33 * 4096 + 77, 4352, 4096, members, stripe, 0, &layout));
      ASSERT_EQ(layout.extent, 34 * 4096);
      ASSERT_EQ(layout.sizes[0], 8192u);
      iree_device_size_t offsets[9] = {};
      iree_device_size_t cursor = 0;
      for (size_t i = 0; i < layout.count; ++i) {
        const auto range = layout.ranges[i];
        ASSERT_LE(range.pool, members);
        EXPECT_EQ(range.pool, i ? 1 + (i - 1) % members : 0);
        EXPECT_EQ(range.offset, cursor);
        EXPECT_NE(range.length, 0u);
        EXPECT_EQ(range.length % 4096, 0u);
        EXPECT_EQ(range.source_offset, offsets[range.pool]);
        cursor += range.length;
        offsets[range.pool] += range.length;
      }
      EXPECT_EQ(cursor, layout.extent);
      for (size_t i = 0; i <= members; ++i) {
        EXPECT_EQ(offsets[i], layout.sizes[i]);
      }
    }
  }
}

TEST(CollectiveLayoutTest, SlotBoundariesAndPartialPages) {
  loom_runtime_collective_layout_t layout;
  const uint32_t stride = 16 * 4096 + 128;
  IREE_ASSERT_OK(loom_runtime_collective_layout_plan(2 * stride, 4096, 4096, 4,
                                                     0, 2, &layout));
  ASSERT_EQ(layout.count, 4u);
  EXPECT_EQ(layout.ranges[2].pool, 0u);
  EXPECT_EQ(layout.ranges[2].offset, 16 * 4096);
  EXPECT_EQ(layout.ranges[2].source_offset, 4096u);
  EXPECT_EQ(layout.ranges[2].length, 8192u);
  EXPECT_EQ(layout.sizes[0] + layout.sizes[1], layout.extent);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_collective_layout_plan(20480, 8192, 4096, 4, 0, 2, &layout));
}

TEST(CollectiveLayoutTest, RejectsUnsafeOrExcessiveGeometry) {
  loom_runtime_collective_layout_t layout;
  for (auto invalid : {0u, 8192u, 9000u}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_runtime_collective_layout_plan(
                              8192, invalid, 4096, 4, 0, 0, &layout));
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_collective_layout_plan(
                            IREE_DEVICE_SIZE_MAX, 256, 4096, 4, 0, 0, &layout));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_collective_layout_plan(8192, 256, 4096, 4,
                                                            1000, 0, &layout));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        loom_runtime_collective_layout_plan(
                            1u << 20, 256, 4096, 4, 4096, 0, &layout));
}

TEST(CollectiveLayoutTest, ChoosesAlgorithmAndCoversPayload) {
  loom_runtime_collective_plan_t plan;
  IREE_ASSERT_OK(loom_runtime_collective_plan(4096, 4096, 4, &plan));
  EXPECT_EQ(plan.algorithm, LOOM_RUNTIME_COLLECTIVE_ONE_STAGE);
  EXPECT_EQ(plan.chunk_count, 1u);
  EXPECT_EQ(plan.stage_count, 1u);

  IREE_ASSERT_OK(loom_runtime_collective_plan(4 * 4096, 4096, 4, &plan));
  EXPECT_EQ(plan.algorithm, LOOM_RUNTIME_COLLECTIVE_TWO_STAGE);
  EXPECT_EQ(plan.chunk_count, 4u);
  EXPECT_EQ(plan.stage_count, 2u);
  EXPECT_EQ(plan.traffic_bytes, 2 * 4 * 4096 * 3 / 4);

  IREE_ASSERT_OK(loom_runtime_collective_plan(16 * 4096, 4096, 4, &plan));
  EXPECT_EQ(plan.algorithm, LOOM_RUNTIME_COLLECTIVE_RING);
  EXPECT_EQ(plan.chunk_count, 16u);
  EXPECT_EQ(plan.peer_count, 3u);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_collective_plan(0, 0, 1, &plan));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_collective_plan(
          4096, 4096, IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1, &plan));
}

TEST(DeviceGroupTest, ExternallyOwnedResourcesHaveNoProgressObligations) {
  loom_runtime_device_group_set_observer(nullptr, {});
  IREE_ASSERT_OK(loom_runtime_device_group_advance(nullptr));
  EXPECT_FALSE(loom_runtime_device_group_is_pending(nullptr));
}

class DeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host));
  }
  void TearDown() override { loom_runtime_host_release(host); }

  // Application host shared by device creation and failure cleanup.
  loom_runtime_host_t* host = nullptr;
};

TEST_F(DeviceTest, AllocationFailureReturnsNoOwner) {
  loom_runtime_device_group_t* group = nullptr;
  const loom_runtime_device_options_t options = {
      .driver = loom_runtime_host_task_driver(host),
      .uri = IREE_SV("task"),
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_device_group_allocate(
                            host, 1, &options, iree_allocator_null(), &group));
  EXPECT_EQ(group, nullptr);
  IREE_EXPECT_OK(loom_runtime_device_group_free(group));
}

TEST_F(DeviceTest, InvalidCountRejectsBeforeReadingOptions) {
  loom_runtime_device_group_t* group = nullptr;
  const iree_host_size_t counts[] = {0, IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT + 1};
  for (iree_host_size_t count : counts) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_runtime_device_group_allocate(host, count, nullptr,
                                           iree_allocator_system(), &group));
    EXPECT_EQ(group, nullptr);
  }
}

TEST_F(DeviceTest, InvalidNamesRejectBeforeNativeCreation) {
  const iree_string_view_t invalid[] = {
      IREE_SV(""), IREE_SV("first"), IREE_SV("bad name"), IREE_SV("bad\nname")};
  for (const auto name : invalid) {
    // No driver is present: invalid names must reject before native creation.
    const loom_runtime_device_options_t options[] = {
        {.uri = IREE_SV("task"), .name = IREE_SV("first")},
        {.uri = IREE_SV("task"), .name = name}};
    loom_runtime_device_group_t* group = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_runtime_device_group_allocate(
                              host, IREE_ARRAYSIZE(options), options,
                              iree_allocator_system(), &group));
    EXPECT_EQ(group, nullptr);
  }
}

}  // namespace
