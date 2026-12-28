// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/distributed_plan.h"

#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

class DistributedPlanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }
  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  loom_distributed_tensor_t Tensor() {
    loom_distributed_tensor_t tensor = {
        .dims = {8, 12, 4, 1},
        .rank = 3,
        .element_bytes = 4,
    };
    return tensor;
  }

  iree_arena_block_pool_t pool_ = {};
  iree_arena_allocator_t arena_ = {};
};

TEST_F(DistributedPlanTest, ShardsAndSelectsTensorParallelAxis) {
  const loom_distributed_tensor_t tensor = Tensor();
  loom_distributed_shard_plan_t shards = {};
  IREE_ASSERT_OK(loom_distributed_plan_shard(
      &tensor, 4, /*split_axis=*/1, &arena_, &shards));
  ASSERT_EQ(shards.shard_count, 4u);
  EXPECT_TRUE(shards.balanced);
  EXPECT_EQ(shards.shards[0].element_offset, 0u);
  EXPECT_EQ(shards.shards[0].element_extent, 3u);
  EXPECT_EQ(shards.shards[1].element_offset, 3u);
  EXPECT_EQ(shards.shards[3].element_extent, 3u);
  EXPECT_EQ(shards.shards[1].byte_offset, 3u * 4u * 4u);

  loom_distributed_shard_plan_t tp = {};
  loom_distributed_collective_kind_t collective =
      LOOM_DISTRIBUTED_COLLECTIVE_NONE;
  IREE_ASSERT_OK(loom_distributed_plan_tensor_parallel(
      &tensor, 4, &arena_, &tp, &collective));
  EXPECT_EQ(tp.split_axis, 1u);
  EXPECT_EQ(tp.shards[0].element_extent, 3u);
  EXPECT_EQ(collective, LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_distributed_plan_shard(&tensor, 0, 0, &arena_,
                                                    &shards));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_distributed_plan_shard(&tensor, 4, 3, &arena_,
                                                    &shards));
}

TEST_F(DistributedPlanTest, RecognizesAndFusesCollectives) {
  std::vector<loom_execution_task_t> tasks = {
      {.id = 0, .kind = LOOM_EXECUTION_TASK_COMPUTE},
      {.id = 1, .kind = LOOM_EXECUTION_TASK_COMPUTE},
      {.id = 2, .kind = LOOM_EXECUTION_TASK_COLLECTIVE,
       .communication_bytes = 100, .rank_mask = 0xF},
      {.id = 3, .kind = LOOM_EXECUTION_TASK_COLLECTIVE,
       .communication_bytes = 200, .rank_mask = 0xF},
      {.id = 4, .kind = LOOM_EXECUTION_TASK_COMPUTE},
      {.id = 5, .kind = LOOM_EXECUTION_TASK_COMPUTE},
  };
  std::vector<loom_execution_dependency_t> deps = {
      {0, 2, LOOM_EXECUTION_DEPENDENCY_COLLECTIVE, 100},
      {1, 2, LOOM_EXECUTION_DEPENDENCY_COLLECTIVE, 100},
      {2, 3, LOOM_EXECUTION_DEPENDENCY_COLLECTIVE, 100},
      {3, 4, LOOM_EXECUTION_DEPENDENCY_COLLECTIVE, 200},
      {3, 5, LOOM_EXECUTION_DEPENDENCY_COLLECTIVE, 200},
  };
  const loom_execution_region_t region = {
      .tasks = tasks.data(),
      .task_count = tasks.size(),
      .dependencies = deps.data(),
      .dependency_count = deps.size(),
      .rank_count = 4,
  };
  loom_distributed_collective_plan_t recognized = {};
  IREE_ASSERT_OK(loom_distributed_plan_recognize_collectives(
      &region, &arena_, &recognized));
  ASSERT_EQ(recognized.collective_count, 2u);
  EXPECT_EQ(recognized.collectives[0].kind,
            LOOM_DISTRIBUTED_COLLECTIVE_REDUCE_SCATTER);
  EXPECT_EQ(recognized.collectives[1].kind,
            LOOM_DISTRIBUTED_COLLECTIVE_ALLGATHER);

  loom_distributed_collective_plan_t fused = {};
  IREE_ASSERT_OK(loom_distributed_plan_fuse_collectives(
      recognized.collectives, recognized.collective_count, &arena_, &fused));
  EXPECT_EQ(fused.collective_count, 2u);

  const loom_distributed_collective_t same[] = {
      {0, 1, LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE, 0xF, 10},
      {1, 2, LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE, 0xF, 20},
      {2, 3, LOOM_DISTRIBUTED_COLLECTIVE_ALLGATHER, 0xF, 30},
  };
  fused = {};
  IREE_ASSERT_OK(loom_distributed_plan_fuse_collectives(
      same, IREE_ARRAYSIZE(same), &arena_, &fused));
  ASSERT_EQ(fused.collective_count, 2u);
  EXPECT_EQ(fused.collectives[0].bytes, 30u);
  EXPECT_EQ(fused.collectives[1].bytes, 30u);
}

TEST_F(DistributedPlanTest, SchedulesAndOverlaps) {
  const loom_distributed_collective_t collectives[] = {
      {2, 3, LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE, 0xF, 10},
      {0, 1, LOOM_DISTRIBUTED_COLLECTIVE_ALLREDUCE, 0xF, 20},
      {2, 4, LOOM_DISTRIBUTED_COLLECTIVE_ALLGATHER, 0xF, 30},
  };
  loom_distributed_schedule_t schedule = {};
  IREE_ASSERT_OK(loom_distributed_plan_schedule(
      collectives, IREE_ARRAYSIZE(collectives), &arena_, &schedule));
  ASSERT_EQ(schedule.phase_count, 2u);
  EXPECT_EQ(schedule.phases[0].collective_count, 1u);
  EXPECT_EQ(schedule.phases[0].collective_indices[0], 1u);
  EXPECT_EQ(schedule.phases[1].collective_count, 2u);

  const uint8_t independent[2 * 3] = {
      1, 0, 1,  // compute 0 can overlap collectives 0 and 2
      0, 1, 0,  // compute 1 can overlap collective 1
  };
  loom_distributed_overlap_plan_t overlap = {};
  IREE_ASSERT_OK(loom_distributed_plan_overlap(
      2, 3, independent, &arena_, &overlap));
  ASSERT_EQ(overlap.pair_count, 2u);
  EXPECT_EQ(overlap.pairs[0].compute_index, 0);
  EXPECT_EQ(overlap.pairs[0].collective_index, 0);
  EXPECT_EQ(overlap.pairs[1].compute_index, 1);
  EXPECT_EQ(overlap.pairs[1].collective_index, 1);
}

TEST_F(DistributedPlanTest, SyncPlacementAndPipeline) {
  const loom_distributed_sync_t syncs[] = {
      {0xF, 0}, {0xF, 1}, {0x3, 2}, {0x3, 3}, {0xF, 4},
  };
  uint32_t* retained = NULL;
  iree_host_size_t retained_count = 0;
  IREE_ASSERT_OK(loom_distributed_plan_eliminate_sync(
      syncs, IREE_ARRAYSIZE(syncs), &arena_, &retained, &retained_count));
  ASSERT_EQ(retained_count, 3u);
  EXPECT_EQ(retained[0], 0u);
  EXPECT_EQ(retained[1], 2u);
  EXPECT_EQ(retained[2], 4u);

  const uint64_t local_bytes[] = {100, 400, 200, 300};
  EXPECT_EQ(loom_distributed_plan_reduction_placement(
                local_bytes, IREE_ARRAYSIZE(local_bytes)),
            1u);
  EXPECT_EQ(loom_distributed_plan_reduction_placement(nullptr, 0), UINT32_MAX);

  const uint64_t links[4 * 4] = {
      0, 10, 1, 1,  //
      10, 0, 1, 1,  //
      1, 1, 0, 20,  //
      1, 1, 20, 0,  //
  };
  loom_distributed_placement_plan_t placement = {};
  IREE_ASSERT_OK(loom_distributed_plan_topology_placement(
      4, links, &arena_, &placement));
  EXPECT_EQ(placement.placement, LOOM_DISTRIBUTED_PLACEMENT_PEER);
  EXPECT_EQ(placement.device_for_rank[2], 0u);
  EXPECT_EQ(placement.device_for_rank[3], 1u);
  EXPECT_EQ(placement.device_for_rank[0], 2u);
  EXPECT_EQ(placement.device_for_rank[1], 3u);

  uint32_t* stages = NULL;
  IREE_ASSERT_OK(
      loom_distributed_plan_pipeline(5, 2, &arena_, &stages));
  EXPECT_EQ(stages[0], 0u);
  EXPECT_EQ(stages[1], 1u);
  EXPECT_EQ(stages[4], 0u);

  const uint64_t work[] = {10, 20, 15, 25};
  uint64_t skew = 0;
  uint64_t mean = 0;
  loom_distributed_plan_rank_skew(work, 4, &skew, &mean);
  EXPECT_EQ(skew, 15u);
  EXPECT_EQ(mean, 17u);
}

TEST_F(DistributedPlanTest, SafePeerAdoption) {
  EXPECT_TRUE(loom_distributed_plan_safe_peer_adoption(100.0, 102.0, 0.005, 0,
                                                       true));
  EXPECT_FALSE(loom_distributed_plan_safe_peer_adoption(
      100.0, 100.4, 0.005, 0, true));
  EXPECT_FALSE(loom_distributed_plan_safe_peer_adoption(
      100.0, 102.0, 0.005, 1, true));
  EXPECT_FALSE(loom_distributed_plan_safe_peer_adoption(
      100.0, 102.0, 0.005, 0, false));
  EXPECT_FALSE(loom_distributed_plan_safe_peer_adoption(
      0.0, 102.0, 0.005, 0, true));
}

}  // namespace
}  // namespace loom
