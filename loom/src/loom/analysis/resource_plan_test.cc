// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM-exception.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/resource_plan.h"

#include <string>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

class ResourcePlanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }
  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  iree_arena_block_pool_t pool_ = {};
  iree_arena_allocator_t arena_ = {};
};

TEST_F(ResourcePlanTest, LiveRangeSplitsAndRegisterBudget) {
  const loom_resource_live_interval_t intervals[] = {
      {1, 0, 10, 8, 5}, {2, 0, 3, 8, 20}, {3, 0, 1, 8, 5},
  };
  loom_resource_split_plan_t plan = {};
  IREE_ASSERT_OK(loom_resource_plan_live_range_splits(
      intervals, IREE_ARRAYSIZE(intervals), 4, 10, &arena_, &plan));
  ASSERT_EQ(plan.split_count, 1u);
  EXPECT_EQ(plan.splits[0].value_id, 1u);
  EXPECT_EQ(plan.splits[0].split_at, 5u);
  EXPECT_EQ(plan.peak_registers, 4u);

  uint32_t vgpr = 0, sgpr = 0, agpr = 0;
  EXPECT_TRUE(loom_resource_plan_register_budget(128, 64, 16, 50, &vgpr,
                                                 &sgpr, &agpr));
  EXPECT_EQ(vgpr, 64u);
  EXPECT_EQ(sgpr, 32u);
  EXPECT_EQ(agpr, 8u);
  EXPECT_FALSE(loom_resource_plan_register_budget(128, 64, 16, 0, &vgpr,
                                                  &sgpr, &agpr));
}

TEST_F(ResourcePlanTest, PressureScheduleAndRematerialization) {
  const loom_resource_pressure_task_t tasks[] = {
      {0, 8, 5}, {1, 4, 10}, {2, 4, 1},
  };
  uint32_t* order = NULL;
  IREE_ASSERT_OK(loom_resource_plan_pressure_schedule(
      tasks, IREE_ARRAYSIZE(tasks), &arena_, &order));
  // Ascending pressure groups the low-pressure tasks first so the
  // high-pressure task runs alone; ties break by latency then ID.
  EXPECT_EQ(order[0], 2u);
  EXPECT_EQ(order[1], 1u);
  EXPECT_EQ(order[2], 0u);

  const loom_resource_value_cost_t values[] = {
      {1, 10, 20}, {2, 30, 20},
  };
  loom_resource_rematerialization_t* choices = NULL;
  IREE_ASSERT_OK(loom_resource_plan_rematerialization(
      values, IREE_ARRAYSIZE(values), &arena_, &choices));
  EXPECT_EQ(choices[0], LOOM_RESOURCE_REMATERIALIZATION_REMATERIALIZE);
  EXPECT_EQ(choices[1], LOOM_RESOURCE_REMATERIALIZATION_SPILL);
}

TEST_F(ResourcePlanTest, TransformationAndOccupancy) {
  const loom_resource_candidate_t candidates[] = {
      {1, 2, 10}, {2, 1, 20}, {3, 1, 5},
  };
  uint32_t selected = 0;
  EXPECT_TRUE(loom_resource_plan_transformation(
      candidates, IREE_ARRAYSIZE(candidates), 1, &selected));
  EXPECT_EQ(selected, 3u);
  EXPECT_FALSE(loom_resource_plan_transformation(
      candidates, IREE_ARRAYSIZE(candidates), 0, &selected));
  EXPECT_EQ(loom_resource_plan_occupancy_target(50.0, 100.0, 10), 50u);
  EXPECT_EQ(loom_resource_plan_occupancy_target(200.0, 100.0, 10), 100u);
  EXPECT_EQ(loom_resource_plan_occupancy_target(5.0, 100.0, 10), 10u);
}

TEST_F(ResourcePlanTest, SchedulingPrimitives) {
  const loom_resource_schedule_node_t nodes[] = {
      {0, 10, 0}, {1, 20, 1}, {2, 20, 2}, {3, 5, 3},
  };
  uint32_t* stages = NULL;
  IREE_ASSERT_OK(loom_resource_plan_pipeline_stages(
      nodes, IREE_ARRAYSIZE(nodes), 2, &arena_, &stages));
  EXPECT_EQ(stages[0], 0u);
  EXPECT_EQ(stages[1], 1u);
  EXPECT_EQ(stages[2], 0u);
  EXPECT_EQ(stages[3], 1u);
  EXPECT_EQ(loom_resource_plan_prefetch_distance(10, 100, 10), 10u);
  uint32_t* chains = NULL;
  IREE_ASSERT_OK(loom_resource_plan_accumulator_chains(10, 3, &arena_, &chains));
  EXPECT_EQ(chains[0], 4u);
  EXPECT_EQ(chains[1], 3u);
  EXPECT_EQ(chains[2], 3u);
  uint32_t* order = NULL;
  IREE_ASSERT_OK(loom_resource_plan_latency_order(
      nodes, IREE_ARRAYSIZE(nodes), &arena_, &order));
  EXPECT_EQ(order[0], 1u);
  EXPECT_EQ(order[1], 2u);
  EXPECT_EQ(order[2], 0u);
  EXPECT_EQ(order[3], 3u);
  const uint32_t waits[] = {1, 1, 2, 2, 3};
  uint32_t* kept = NULL;
  IREE_ASSERT_OK(loom_resource_plan_wait_minimization(
      waits, IREE_ARRAYSIZE(waits), &arena_, &kept));
  EXPECT_EQ(kept[0], 1u);
  EXPECT_EQ(kept[1], 2u);
  EXPECT_EQ(kept[2], 3u);
  const uint32_t uses[] = {0, 2, 5};
  uint32_t* loads = NULL;
  IREE_ASSERT_OK(loom_resource_plan_load_distance(
      uses, IREE_ARRAYSIZE(uses), 2, &arena_, &loads));
  EXPECT_EQ(loads[0], 0u);
  EXPECT_EQ(loads[1], 0u);
  EXPECT_EQ(loads[2], 3u);
  EXPECT_EQ(loom_resource_plan_loop_peel(5, 3), 3u);
  EXPECT_EQ(loom_resource_plan_loop_peel(2, 3), 2u);
  EXPECT_EQ(loom_resource_plan_pipeline_depth(2, 10), 0u);
  EXPECT_EQ(loom_resource_plan_pipeline_depth(10, 70), 2u);
  EXPECT_EQ(loom_resource_plan_pipeline_depth(10, 200), 1u);
  EXPECT_EQ(loom_resource_plan_buffering(3), 4u);
}

TEST_F(ResourcePlanTest, MemoryHierarchyPrimitives) {
  const loom_resource_layout_t layouts[] = {
      {16, 4, 1}, {16, 8, 2}, {16, 2, 1},
  };
  loom_resource_layout_t* propagated = NULL;
  IREE_ASSERT_OK(loom_resource_plan_layout_propagation(
      layouts, IREE_ARRAYSIZE(layouts), &arena_, &propagated));
  EXPECT_EQ(propagated[1].stride, 8u);
  const loom_resource_layout_t bad[] = {{16, 4, 1}, {8, 4, 1}};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_resource_plan_layout_propagation(
                            bad, IREE_ARRAYSIZE(bad), &arena_, &propagated));

  const uint32_t live[] = {8, 4, 4, 16};
  uint8_t* keep = NULL;
  IREE_ASSERT_OK(loom_resource_plan_register_reuse(
      live, IREE_ARRAYSIZE(live), 12, &arena_, &keep));
  EXPECT_EQ(keep[0], 0);
  EXPECT_EQ(keep[1], 1);
  EXPECT_EQ(keep[2], 1);
  EXPECT_EQ(keep[3], 0);

  EXPECT_TRUE(loom_resource_plan_lds_staging(100, 2, 128));
  EXPECT_FALSE(loom_resource_plan_lds_staging(100, 1, 128));
  EXPECT_EQ(loom_resource_plan_padding(1000, 32, 4), 24u);
  EXPECT_EQ(loom_resource_plan_cache_policy(0, 4),
            LOOM_RESOURCE_CACHE_NON_TEMPORAL);
  EXPECT_EQ(loom_resource_plan_cache_policy(2, 4),
            LOOM_RESOURCE_CACHE_STREAMING);
  EXPECT_EQ(loom_resource_plan_cache_policy(10, 4),
            LOOM_RESOURCE_CACHE_DEFAULT);

  const loom_resource_transient_t transients[] = {
      {1, 0, 1, 16, 4}, {2, 0, 1, 16, 4}, {3, 2, 3, 32, 8},
  };
  loom_resource_transient_offset_t* offsets = NULL;
  uint64_t extent = 0;
  IREE_ASSERT_OK(loom_resource_plan_transient_reuse(
      transients, IREE_ARRAYSIZE(transients), &arena_, &offsets, &extent));
  EXPECT_EQ(offsets[0].offset, 0u);
  EXPECT_EQ(offsets[1].offset, 16u);
  EXPECT_EQ(offsets[2].offset, 0u);
  EXPECT_EQ(extent, 32u);

  const loom_resource_traffic_t traffic =
      loom_resource_plan_traffic(100, 150);
  EXPECT_EQ(traffic.compulsory_bytes, 100u);
  EXPECT_EQ(traffic.avoidable_bytes, 50u);
}

TEST_F(ResourcePlanTest, MatrixPlanning) {
  EXPECT_EQ(loom_resource_plan_matrix_layout(128, 64, 256, 4),
            LOOM_RESOURCE_MATRIX_LAYOUT_BLOCKED);
  EXPECT_EQ(loom_resource_plan_matrix_layout(128, 64, 512, 1),
            LOOM_RESOURCE_MATRIX_LAYOUT_COL_MAJOR);
  EXPECT_EQ(loom_resource_plan_matrix_layout(128, 64, 64, 1),
            LOOM_RESOURCE_MATRIX_LAYOUT_ROW_MAJOR);

  const uint32_t operand_bytes[] = {64, 128, 256};
  uint8_t* staged = NULL;
  IREE_ASSERT_OK(loom_resource_plan_operand_staging(
      operand_bytes, IREE_ARRAYSIZE(operand_bytes), 128, &arena_, &staged));
  EXPECT_EQ(staged[0], 1);
  EXPECT_EQ(staged[1], 1);
  EXPECT_EQ(staged[2], 0);

  uint32_t* stages = NULL;
  IREE_ASSERT_OK(
      loom_resource_plan_matrix_pipeline(10, 3, &arena_, &stages));
  EXPECT_EQ(stages[0], 4u);
  EXPECT_EQ(stages[1], 3u);
  EXPECT_EQ(stages[2], 3u);

  const uint32_t intensities[] = {1, 10, 5};
  uint32_t* order = NULL;
  IREE_ASSERT_OK(loom_resource_plan_matrix_tile_order(
      intensities, IREE_ARRAYSIZE(intensities), &arena_, &order));
  EXPECT_EQ(order[0], 1u);
  EXPECT_EQ(order[1], 2u);
  EXPECT_EQ(order[2], 0u);

  const uint32_t epilogue_registers[] = {4, 4, 8};
  uint8_t* fused = NULL;
  IREE_ASSERT_OK(loom_resource_plan_matrix_epilogue(
      epilogue_registers, IREE_ARRAYSIZE(epilogue_registers), 8, &arena_,
      &fused));
  EXPECT_EQ(fused[0], 0);
  EXPECT_EQ(fused[1], 1);
  EXPECT_EQ(fused[2], 0);

  uint32_t* outputs = NULL;
  IREE_ASSERT_OK(
      loom_resource_plan_matrix_outputs(3, 5, &arena_, &outputs));
  EXPECT_EQ(outputs[0], 5u);
  EXPECT_EQ(outputs[2], 5u);
  uint32_t tail[2] = {};
  loom_resource_plan_matrix_tail(10, 7, 4, 4, tail);
  EXPECT_EQ(tail[0], 2u);
  EXPECT_EQ(tail[1], 3u);
  EXPECT_STREQ(loom_resource_plan_matrix_small_batch(1, 4, 4), "gemv");
  EXPECT_STREQ(loom_resource_plan_matrix_small_batch(8, 4, 4), "small_tile");
  EXPECT_STREQ(loom_resource_plan_matrix_small_batch(32, 4, 4), "blocked");

  const loom_resource_candidate_t candidates[] = {
      {0, 2, 10}, {1, 1, 20}, {2, 1, 5},
  };
  uint32_t* table = NULL;
  IREE_ASSERT_OK(loom_resource_plan_matrix_selection(
      candidates, IREE_ARRAYSIZE(candidates), &arena_, &table));
  EXPECT_EQ(table[0], 2u);
  EXPECT_EQ(table[1], 1u);
  EXPECT_EQ(table[2], 0u);
}

TEST_F(ResourcePlanTest, GemvSparseAndRecurrentPlanning) {
  const loom_resource_gemv_plan_t gemv =
      loom_resource_plan_gemv(4, 128, 64, 8);
  EXPECT_EQ(gemv.rows_per_workgroup, 4u);
  EXPECT_EQ(gemv.k_specialization, 1u);
  EXPECT_EQ(gemv.vector_width, 8u);
  EXPECT_TRUE(gemv.fuse_decode);
  EXPECT_TRUE(gemv.fuse_scale);
  EXPECT_TRUE(gemv.narrow_output);
  const loom_resource_gemv_plan_t wide =
      loom_resource_plan_gemv(256, 8192, 64, 32);
  EXPECT_EQ(wide.rows_per_workgroup, 64u);
  EXPECT_EQ(wide.k_specialization, 2u);
  EXPECT_EQ(wide.vector_width, 16u);
  EXPECT_FALSE(wide.narrow_output);

  const loom_resource_sparse_task_t tasks[] = {
      {0, 4, 8, 16}, {1, 0, 4, 0}, {2, 8, 8, 32},
  };
  loom_resource_sparse_plan_t sparse = {};
  IREE_ASSERT_OK(loom_resource_plan_sparse(
      tasks, IREE_ARRAYSIZE(tasks), 4, &arena_, &sparse));
  EXPECT_EQ(sparse.task_count, 2u);
  EXPECT_EQ(sparse.task_ids[0], 0u);
  EXPECT_EQ(sparse.task_ids[1], 2u);
  EXPECT_EQ(sparse.compacted_rows, 12u);
  // Four padding rows from task 0 plus the four padded rows of the empty
  // task 1 are both eliminated.
  EXPECT_EQ(sparse.eliminated_rows, 8u);
  EXPECT_EQ(sparse.expert_groups, 2u);

  const uint32_t expert_rows[] = {1, 2, 3, 4};
  uint32_t* rows = NULL;
  IREE_ASSERT_OK(loom_resource_plan_expert_distribution(
      expert_rows, IREE_ARRAYSIZE(expert_rows), 2, &arena_, &rows));
  EXPECT_EQ(rows[0], 5u);
  EXPECT_EQ(rows[1], 5u);
  EXPECT_EQ(loom_resource_plan_padding_group(10, 8), 16u);

  loom_resource_chunk_t* chunks = NULL;
  iree_host_size_t chunk_count = 0;
  IREE_ASSERT_OK(loom_resource_plan_chunks(10, 4, &arena_, &chunks,
                                           &chunk_count));
  ASSERT_EQ(chunk_count, 3u);
  EXPECT_EQ(chunks[0].first, 0u);
  EXPECT_EQ(chunks[2].count, 2u);

  EXPECT_STREQ(loom_resource_plan_state_residency(16, 64), "register");
  EXPECT_STREQ(loom_resource_plan_state_residency(32768, 64), "workgroup");
  EXPECT_STREQ(loom_resource_plan_state_residency(100000, 64), "global");
  EXPECT_TRUE(loom_resource_plan_scan_recognition("add", 2));
  EXPECT_FALSE(loom_resource_plan_scan_recognition("add", 1));
  EXPECT_FALSE(loom_resource_plan_scan_recognition("xor", 2));

  const loom_resource_attention_plan_t attention =
      loom_resource_plan_attention(128, 2048, 64, 64);
  EXPECT_EQ(attention.query_tile, 64u);
  EXPECT_EQ(attention.key_tile, 128u);
  EXPECT_EQ(attention.split_count, 2u);
  EXPECT_TRUE(attention.fuse_score);
  EXPECT_TRUE(attention.online_softmax);
  EXPECT_TRUE(attention.kv_transposed);
}

}  // namespace
}  // namespace loom
