// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/execution_plan.h"

#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

class ExecutionPlanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }
  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  loom_execution_region_t Region() {
    tasks_ = {
        {.id = 0, .kind = LOOM_EXECUTION_TASK_COMPUTE, .cost_ns = 10,
         .execution_frequency = 1, .workgroups = 1, .threads = 64,
         .registers = 8, .storage_bytes = 16},
        {.id = 1, .kind = LOOM_EXECUTION_TASK_COMPUTE, .cost_ns = 20,
         .execution_frequency = 2, .workgroups = 1, .threads = 64,
         .registers = 8, .storage_bytes = 32},
        {.id = 2, .kind = LOOM_EXECUTION_TASK_COMPUTE, .cost_ns = 5,
         .execution_frequency = 1, .workgroups = 1, .threads = 64,
         .registers = 4},
        {.id = 3, .kind = LOOM_EXECUTION_TASK_COLLECTIVE,
         .communication_bytes = 128, .rank_mask = 0xF},
        {.id = 4, .kind = LOOM_EXECUTION_TASK_COMPUTE, .cost_ns = 7,
         .execution_frequency = 1, .workgroups = 1, .threads = 64,
         .registers = 4, .storage_bytes = 64},
        {.id = 5, .kind = LOOM_EXECUTION_TASK_BARRIER},
    };
    deps_ = {
        {0, 3, LOOM_EXECUTION_DEPENDENCY_DATA, 16},
        {1, 3, LOOM_EXECUTION_DEPENDENCY_DATA, 32},
        {2, 4, LOOM_EXECUTION_DEPENDENCY_ORDER, 0},
        {3, 4, LOOM_EXECUTION_DEPENDENCY_ORDER, 0},
        {4, 5, LOOM_EXECUTION_DEPENDENCY_ORDER, 0},
    };
    return (loom_execution_region_t){
        .tasks = tasks_.data(),
        .task_count = tasks_.size(),
        .dependencies = deps_.data(),
        .dependency_count = deps_.size(),
        .rank_count = 4,
    };
  }

  iree_arena_block_pool_t pool_ = {};
  iree_arena_allocator_t arena_ = {};
  std::vector<loom_execution_task_t> tasks_;
  std::vector<loom_execution_dependency_t> deps_;
};

TEST_F(ExecutionPlanTest, ValidatesAndOrdersRegion) {
  const loom_execution_region_t region = Region();
  EXPECT_TRUE(loom_execution_region_validate(&region));
  loom_execution_order_t order = {};
  IREE_ASSERT_OK(loom_execution_region_topological_order(
      &region, &arena_, &order));
  ASSERT_EQ(order.task_count, 6u);
  EXPECT_EQ(order.task_ids[0], 0u);
  EXPECT_EQ(order.task_ids[1], 1u);
  EXPECT_EQ(order.task_ids[2], 2u);
  EXPECT_EQ(order.task_ids[3], 3u);
  EXPECT_EQ(order.task_ids[4], 4u);
  EXPECT_EQ(order.task_ids[5], 5u);
}

TEST_F(ExecutionPlanTest, RejectsCyclesAndBadIds) {
  loom_execution_region_t region = Region();
  deps_.push_back({3, 0, LOOM_EXECUTION_DEPENDENCY_ORDER, 0});
  region.dependencies = deps_.data();
  region.dependency_count = deps_.size();
  EXPECT_FALSE(loom_execution_region_validate(&region));
  loom_execution_order_t order = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_execution_region_topological_order(
                            &region, &arena_, &order));
  tasks_[0].id = 7;
  region.dependencies = deps_.data();
  region.dependency_count = 0;
  EXPECT_FALSE(loom_execution_region_validate(&region));
}

TEST_F(ExecutionPlanTest, LifetimesComputePeakAndPlacement) {
  const loom_execution_region_t region = Region();
  loom_execution_lifetime_plan_t plan = {};
  IREE_ASSERT_OK(loom_execution_region_lifetimes(&region, &arena_, &plan));
  ASSERT_EQ(plan.task_count, 6u);
  EXPECT_EQ(plan.peak_storage_bytes, 64u);
  EXPECT_EQ(plan.tasks[0].storage_offset, 0u);
  EXPECT_EQ(plan.tasks[1].storage_offset, 16u);
  EXPECT_EQ(plan.tasks[4].storage_offset, 0u);
  EXPECT_EQ(plan.placement_extent_bytes, 64u);
}

TEST_F(ExecutionPlanTest, ParallelismAndFusionGroups) {
  const loom_execution_region_t region = Region();
  loom_execution_parallelism_t parallelism = {};
  IREE_ASSERT_OK(
      loom_execution_region_parallelism(&region, &arena_, &parallelism));
  ASSERT_EQ(parallelism.level_count, 4u);
  EXPECT_EQ(parallelism.maximum_width, 3u);
  ASSERT_EQ(parallelism.levels[0].task_count, 3u);
  ASSERT_EQ(parallelism.levels[1].task_count, 1u);

  loom_execution_fusion_plan_t fusion = {};
  IREE_ASSERT_OK(loom_execution_region_select_fusion(&region, 20, 64, &arena_,
                                                     &fusion));
  ASSERT_EQ(fusion.group_count, 1u);
  ASSERT_EQ(fusion.groups[0].task_count, 3u);
  EXPECT_EQ(fusion.groups[0].task_ids[0], 0u);
  EXPECT_EQ(fusion.groups[0].task_ids[1], 1u);
  EXPECT_EQ(fusion.groups[0].task_ids[2], 2u);
  EXPECT_EQ(fusion.groups[0].registers, 20u);

  fusion = {};
  IREE_ASSERT_OK(loom_execution_region_select_fusion(&region, 8, 64, &arena_,
                                                     &fusion));
  EXPECT_EQ(fusion.group_count, 0u);
}

TEST_F(ExecutionPlanTest, MaterializationAndOverlap) {
  const loom_execution_region_t region = Region();
  loom_execution_materialization_decision_t* decisions = NULL;
  iree_host_size_t decision_count = 0;
  IREE_ASSERT_OK(loom_execution_region_materialization(
      &region, 5, 10, &arena_, &decisions, &decision_count));
  ASSERT_EQ(decision_count, 5u);
  EXPECT_EQ(decisions[0].decision, LOOM_EXECUTION_MATERIALIZATION_RECOMPUTE);
  EXPECT_EQ(decisions[2].decision, LOOM_EXECUTION_MATERIALIZATION_RECOMPUTE);
  EXPECT_EQ(decisions[3].decision, LOOM_EXECUTION_MATERIALIZATION_MATERIALIZE);

  loom_execution_overlap_plan_t overlap = {};
  IREE_ASSERT_OK(
      loom_execution_region_overlap(&region, 2, &arena_, &overlap));
  ASSERT_EQ(overlap.wave_count, 5u);
  EXPECT_EQ(overlap.waves[0].task_count, 2u);
  EXPECT_EQ(overlap.waves[1].task_count, 1u);
  EXPECT_EQ(overlap.waves[1].task_ids[0], 2u);
}

TEST_F(ExecutionPlanTest, WorkgroupsAndBoundaries) {
  const loom_execution_region_t region = Region();
  loom_execution_workgroup_mapping_t map = {};
  IREE_ASSERT_OK(
      loom_execution_region_workgroup_map(&region, 4, &arena_, &map));
  EXPECT_EQ(map.task_count, 6u);
  EXPECT_EQ(map.workgroups[0], 1u);
  EXPECT_EQ(map.workgroups[1], 2u);
  EXPECT_EQ(map.workgroups[2], 1u);
  EXPECT_EQ(map.workgroups[3], 0u);
  EXPECT_EQ(map.total_workgroups, 5u);

  loom_execution_comm_plan_t comm = {};
  IREE_ASSERT_OK(loom_execution_region_communication_boundaries(
      &region, &arena_, &comm));
  ASSERT_EQ(comm.boundary_count, 2u);
  EXPECT_TRUE(comm.boundaries[0].collective);
  EXPECT_EQ(comm.boundaries[0].task_id, 3u);
  EXPECT_FALSE(comm.boundaries[1].collective);
  EXPECT_EQ(comm.boundaries[1].task_id, 4u);
}

TEST_F(ExecutionPlanTest, ImplementationSelectionAndSynchronization) {
  const loom_execution_region_t region = Region();
  const loom_execution_implementation_t implementations[] = {
      {0, 0, 100, 8, 16}, {0, 1, 50, 16, 16}, {1, 0, 30, 8, 32},
  };
  uint32_t* selection = NULL;
  IREE_ASSERT_OK(loom_execution_region_select_implementations(
      &region, implementations, IREE_ARRAYSIZE(implementations), 8,
      UINT64_MAX, &arena_, &selection));
  EXPECT_EQ(selection[0], 0u);
  EXPECT_EQ(selection[1], 0u);
  EXPECT_EQ(selection[2], 0u);
  selection = NULL;
  IREE_ASSERT_OK(loom_execution_region_select_implementations(
      &region, implementations, IREE_ARRAYSIZE(implementations), 16,
      UINT64_MAX, &arena_, &selection));
  EXPECT_EQ(selection[0], 1u);

  loom_execution_sync_plan_t sync = {};
  IREE_ASSERT_OK(
      loom_execution_region_synchronization(&region, &arena_, &sync));
  ASSERT_EQ(sync.sync_count, 2u);
  EXPECT_EQ(sync.syncs[0].scope, LOOM_EXECUTION_SYNC_RANK);
  EXPECT_EQ(sync.syncs[1].scope, LOOM_EXECUTION_SYNC_SUBGROUP);
  EXPECT_EQ(sync.redundant_count, 0u);
}

TEST_F(ExecutionPlanTest, ScheduleSummaryAndReuseKey) {
  const loom_execution_region_t region = Region();
  loom_execution_schedule_t schedule = {};
  IREE_ASSERT_OK(
      loom_execution_region_schedule(&region, 2, &arena_, &schedule));
  EXPECT_EQ(schedule.batches.wave_count, 5u);
  EXPECT_EQ(schedule.eliminated_dispatches, 1u);
  EXPECT_EQ(schedule.concurrent_groups, 1u);
  EXPECT_FALSE(schedule.persistent_eligible);
  EXPECT_EQ(schedule.device_resident_intermediates, 2u);
  EXPECT_EQ(schedule.cross_rank_points, 1u);
  EXPECT_EQ(schedule.host_submissions, 5u);
  const uint64_t key = schedule.reuse_key;
  loom_execution_schedule_t again = {};
  IREE_ASSERT_OK(
      loom_execution_region_schedule(&region, 2, &arena_, &again));
  EXPECT_EQ(again.reuse_key, key);
}

}  // namespace
}  // namespace loom
