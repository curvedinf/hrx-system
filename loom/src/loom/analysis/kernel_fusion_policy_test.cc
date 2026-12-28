// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/kernel_fusion_policy.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

iree_string_view_t FakeGfx908IdentityName(const loom_target_facts_t*) {
  return IREE_SV("gfx908");
}

const loom_target_fact_type_t kFakeAmdgpuFactType = {
    /*.name=*/IREE_SVL("amdgpu"),
    /*.storage_size=*/sizeof(loom_target_facts_t),
    /*.satisfies_identity_requirement=*/nullptr,
    /*.satisfies_specialization_requirement=*/nullptr,
    /*.family_state_equivalent=*/nullptr,
    /*.apply_specialization_requirement=*/nullptr,
    /*.rebind=*/nullptr,
    /*.identity_name=*/FakeGfx908IdentityName,
    /*.select_execution=*/nullptr,
    /*.project_worker=*/nullptr,
};

struct FakeTarget {
  loom_target_snapshot_t snapshot = {};
  loom_target_facts_t facts = {};

  FakeTarget() {
    snapshot.max_workgroup_size = {1024, 1024, 1024};
    snapshot.max_flat_workgroup_size = 1024;
    snapshot.max_workgroup_storage_bytes = 65536;
    snapshot.max_workgroup_count = {1024, 1024, 1024};
    facts.fact_type = &kFakeAmdgpuFactType;
    facts.storage.bundle.snapshot = &snapshot;
  }
};

loom_kernel_body_summary_t RowSummary(bool reduction, bool barrier = false,
                                      bool collective = false) {
  loom_kernel_body_summary_t summary = {};
  summary.valid = true;
  summary.single_block = true;
  summary.idiom = reduction ? LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION
                            : LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE;
  summary.structural_hash = reduction ? 0x1234u : 0x5678u;
  summary.parameter_count = 2;
  summary.has_barrier = barrier;
  summary.has_collective = collective;
  summary.read_parameters = nullptr;
  summary.write_parameters = nullptr;
  return summary;
}

TEST(KernelFusionPolicyTest, ProviderRequiresExactTargetAndCompatibleWidth) {
  FakeTarget target;
  auto select = [&]() {
    return loom_kernel_fusion_select_provider(
        &target.facts, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
        LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN);
  };
  target.snapshot.subgroup_size = 64;
  ASSERT_NE(select(), nullptr);
  EXPECT_TRUE(iree_string_view_equal(
      select()->name, IREE_SV("gfx908-wave64-packed-dot-horizontal")));
  target.snapshot.subgroup_size = 32;
  EXPECT_TRUE(iree_string_view_equal(select()->name,
                                     IREE_SV("portable-linear-horizontal")));
  target.snapshot.subgroup_size = 64;
  auto other = kFakeAmdgpuFactType;
  other.identity_name = [](const loom_target_facts_t*) {
    return IREE_SV("gfx9080");
  };
  target.facts.fact_type = &other;
  EXPECT_TRUE(iree_string_view_equal(select()->name,
                                     IREE_SV("portable-linear-horizontal")));
}

TEST(KernelFusionPolicyTest, CollectiveAndReductionAreIndependent) {
  auto broadcast = RowSummary(false, false, true);
  auto row = RowSummary(false);
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &broadcast, &row, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN);
  row.idiom = LOOM_KERNEL_BODY_IDIOM_PACKED_DOT;
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &row, &broadcast, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_PACKED_DOT_CHAIN);
}

TEST(KernelFusionPolicyTest, SelectsTargetProviderAndFallback) {
  const loom_kernel_fusion_provider_t* portable =
      loom_kernel_fusion_select_provider(
          nullptr, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
          LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN);
  ASSERT_NE(portable, nullptr);
  EXPECT_TRUE(iree_string_view_equal(portable->name,
                                     IREE_SV("portable-linear-horizontal")));

  FakeTarget target;
  const loom_kernel_fusion_provider_t* amdgpu =
      loom_kernel_fusion_select_provider(
          &target.facts, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
          LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN);
  ASSERT_NE(amdgpu, nullptr);
  EXPECT_TRUE(iree_string_view_equal(amdgpu->name,
                                     IREE_SV("gfx908-wave64-row-horizontal")));

  const loom_kernel_fusion_provider_t* tiled =
      loom_kernel_fusion_select_provider(&target.facts,
                                         LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
                                         LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN);
  ASSERT_NE(tiled, nullptr);
  EXPECT_TRUE(iree_string_view_equal(
      tiled->name, IREE_SV("gfx908-wave64-tiled-horizontal")));

  const loom_kernel_fusion_provider_t* vertical =
      loom_kernel_fusion_select_provider(
          &target.facts, LOOM_KERNEL_LAUNCH_FUSION_VERTICAL,
          LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN);
  ASSERT_NE(vertical, nullptr);
  EXPECT_TRUE(iree_string_view_equal(vertical->name,
                                     IREE_SV("gfx908-wave64-vertical")));
}

TEST(KernelFusionPolicyTest, MatchesCanonicalIdiomsAndStructuralHash) {
  loom_kernel_body_summary_t row = RowSummary(false);
  loom_kernel_body_summary_t reduction = RowSummary(true);
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &row, &row, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN);
  EXPECT_EQ(loom_kernel_fusion_match_bodies(&reduction, &row,
                                            LOOM_KERNEL_LAUNCH_FUSION_VERTICAL),
            LOOM_KERNEL_FUSION_MATCH_ROW_REDUCTION_EPILOGUE);
  loom_kernel_body_summary_t tiled = RowSummary(false);
  tiled.has_matrix_operations = true;
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &tiled, &row, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_TILED_CHAIN);
  EXPECT_NE(loom_kernel_fusion_pair_structural_hash(
                &row, &row, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            loom_kernel_fusion_pair_structural_hash(
                &row, &row, LOOM_KERNEL_LAUNCH_FUSION_VERTICAL));
}

TEST(KernelFusionPolicyTest, PairPlanMatchesExhaustiveSearch) {
  // Include gaps, zero-gain edges, ties and locally tempting middle pairs.
  for (unsigned pattern = 0; pattern < 1024; ++pattern) {
    loom_kernel_fusion_edge_t edges[5] = {};
    for (unsigned i = 0; i < 5; ++i) {
      edges[i].first_site = i + (i == 4);
      edges[i].second_site = edges[i].first_site + 1;
      edges[i].expected_savings_ns = (pattern >> (2 * i)) & 3;
    }
    uint64_t expected = 0;
    for (unsigned mask = 0; mask < 32; ++mask) {
      if ((mask & (mask << 1) & 15) != 0) {
        continue;
      }
      uint64_t cost = 0;
      for (unsigned i = 0; i < 5; ++i) {
        if ((mask >> i) & 1) {
          cost += edges[i].expected_savings_ns;
        }
      }
      if (cost > expected) {
        expected = cost;
      }
    }
    EXPECT_EQ(loom_kernel_fusion_plan_pairs(edges, 5), expected);
    uint64_t realized = 0;
    for (unsigned i = 0; i < 5; ++i) {
      if (!edges[i].selected) {
        continue;
      }
      ASSERT_GT(edges[i].expected_savings_ns, 0u);
      if (i && i != 4) {
        ASSERT_FALSE(edges[i - 1].selected);
      }
      realized += edges[i].expected_savings_ns;
    }
    EXPECT_EQ(realized, expected);
  }
  EXPECT_EQ(loom_kernel_fusion_plan_pairs(nullptr, 0), 0u);
}

TEST(KernelFusionPolicyTest, WindowPlanMatchesExhaustiveSearch) {
  // Compare all 4^6 cost assignments on overlapping short and long spans.
  for (unsigned pattern = 0; pattern < 4096; ++pattern) {
    loom_kernel_fusion_edge_t edges[6] = {};
    const unsigned starts[] = {0, 1, 0, 2, 1, 3};
    const unsigned ends[] = {1, 2, 2, 3, 4, 4};
    for (unsigned i = 0; i < 6; ++i) {
      edges[i].first_site = starts[i];
      edges[i].second_site = ends[i];
      edges[i].expected_savings_ns = (pattern >> (2 * i)) & 3;
    }
    uint64_t expected = 0;
    for (unsigned mask = 0; mask < 64; ++mask) {
      uint64_t cost = 0;
      unsigned used = 0;
      for (unsigned i = 0; i < 6; ++i) {
        if (!(mask & (1u << i))) {
          continue;
        }
        const unsigned endpoints = (1u << starts[i]) | (1u << ends[i]);
        if (endpoints & used) {
          cost = 0;
          break;
        }
        used |= endpoints;
        cost += edges[i].expected_savings_ns;
      }
      if (cost > expected) {
        expected = cost;
      }
    }
    EXPECT_EQ(loom_kernel_fusion_plan_pairs(edges, 6), expected);
    uint64_t realized = 0;
    unsigned used = 0;
    for (const auto& edge : edges) {
      if (!edge.selected) {
        continue;
      }
      const unsigned endpoints =
          (1u << edge.first_site) | (1u << edge.second_site);
      ASSERT_EQ(used & endpoints, 0u);
      ASSERT_GT(edge.expected_savings_ns, 0u);
      used |= endpoints;
      realized += edge.expected_savings_ns;
    }
    EXPECT_EQ(realized, expected);
  }
}

TEST(KernelFusionPolicyTest, CrossedAndNestedPairsAcrossLargeGap) {
  loom_kernel_fusion_edge_t edges[6] = {};
  const uint32_t starts[] = {0, 0, 1, 1000, 1001, 1000};
  const uint32_t ends[] = {1, 2, 3, 1001, 1002, 1003};
  for (unsigned i = 0; i < 6; ++i) {
    edges[i].first_site = starts[i];
    edges[i].second_site = ends[i];
    edges[i].expected_savings_ns = i % 3 == 0 ? 9 : 5;
  }
  EXPECT_EQ(loom_kernel_fusion_plan_pairs(edges, 6), 20u);
  for (unsigned i = 0; i < 6; ++i) {
    EXPECT_EQ(edges[i].selected, i % 3 != 0);
  }
}

TEST(KernelFusionPolicyTest, PreservesBaselineAcrossExpensiveBarrier) {
  FakeTarget target;
  auto body = RowSummary(false);
  const uint32_t grid[] = {1, 1, 1};
  const uint32_t size[] = {128, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &body, &body, LOOM_KERNEL_LAUNCH_FUSION_VERTICAL, grid,
      grid, size, size, LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP, false, false,
      &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE);
  EXPECT_EQ(decision.expected_savings_ns, 0u);
}

TEST(KernelFusionPolicyTest, AcceptsRowHorizontalWithTargetProvider) {
  FakeTarget target;
  loom_kernel_body_summary_t first = RowSummary(false);
  loom_kernel_body_summary_t second = RowSummary(false);
  const uint32_t first_grid[3] = {2, 1, 1};
  const uint32_t second_grid[3] = {3, 1, 1};
  const uint32_t first_size[3] = {64, 1, 1};
  const uint32_t second_size[3] = {128, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      first_grid, second_grid, first_size, second_size,
      LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL, /*has_guard=*/true,
      /*guard_has_sync=*/false, &decision));
  EXPECT_TRUE(decision.allowed);
  ASSERT_NE(decision.provider, nullptr);
  EXPECT_TRUE(iree_string_view_equal(decision.provider->name,
                                     IREE_SV("gfx908-wave64-row-horizontal")));
  EXPECT_GT(decision.launches_saved, 0u);
  EXPECT_NE(decision.structural_hash, 0u);
  EXPECT_GT(decision.expected_savings_ns, 0u);
}

TEST(KernelFusionPolicyTest, RejectsOccupancyAndResourceRegressions) {
  FakeTarget target;
  target.snapshot.max_flat_workgroup_size = 64;
  loom_kernel_body_summary_t first = RowSummary(false);
  loom_kernel_body_summary_t second = RowSummary(false);
  const uint32_t grid[3] = {1, 1, 1};
  const uint32_t small[3] = {64, 1, 1};
  const uint32_t large[3] = {128, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      grid, grid, small, large, LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL, false,
      false, &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF);

  FakeTarget storage_target;
  first.workgroup_storage_bytes = 40000;
  second.workgroup_storage_bytes = 40000;
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &storage_target.facts, &first, &second,
      LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL, grid, grid, small, small,
      LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL, false, false, &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF);

  first.workgroup_storage_bytes = 0;
  second.workgroup_storage_bytes = 0;
  first.has_matrix_operations = true;
  const uint32_t large_tile[3] = {1024, 1, 1};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &storage_target.facts, &first, &second,
      LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL, grid, grid, large_tile, large_tile,
      LOOM_KERNEL_FUSION_SHAPE_TILED, false, false, &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF);
}

TEST(KernelFusionPolicyTest, GuardResidentWorkgroupCountAndOverflow) {
  FakeTarget target;
  auto a = RowSummary(false), b = RowSummary(false);
  const uint32_t grid[] = {8, 1, 1}, size[] = {64, 1, 1};
  auto allowed = [&](uint64_t x, uint64_t y) {
    a.workgroup_storage_bytes = x;
    b.workgroup_storage_bytes = y;
    loom_kernel_fusion_decision_t d = {};
    IREE_EXPECT_OK(loom_kernel_fusion_policy_decide(
        &target.facts, &a, &b, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL, grid, grid,
        size, size, LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL, false, false, &d));
    return d.allowed;
  };
  EXPECT_TRUE(allowed(16384, 16384));
  EXPECT_FALSE(allowed(16384, 16385));
  EXPECT_TRUE(allowed(40000, 4000));
  EXPECT_FALSE(allowed(UINT64_MAX, 1));
}

TEST(KernelFusionPolicyTest, RejectsLargeImbalancedRowFusion) {
  FakeTarget target;
  target.snapshot.max_workgroup_count = {65536, 65536, 65536};
  loom_kernel_body_summary_t first = RowSummary(true);
  loom_kernel_body_summary_t second = RowSummary(true);
  const uint32_t balanced_a[3] = {768, 1, 1};
  const uint32_t balanced_b[3] = {1024, 1, 1};
  const uint32_t imbalanced_a[3] = {768, 1, 1};
  const uint32_t imbalanced_b[3] = {2304, 1, 1};
  const uint32_t size[3] = {256, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      balanced_a, balanced_b, size, size, LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE,
      false, false, &decision));
  EXPECT_TRUE(decision.allowed);
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      imbalanced_a, imbalanced_b, size, size,
      LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE, false, false, &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF);
}

TEST(KernelFusionPolicyTest, PriceSaturatedReductionPairsSymmetrically) {
  FakeTarget target;
  target.snapshot.subgroup_size = 64;
  target.snapshot.max_workgroup_count = {65536, 65536, 65536};
  auto reduction = RowSummary(true);
  auto check = [&](uint32_t a, uint32_t b, bool profitable) {
    const uint32_t first[] = {a, 1, 1};
    const uint32_t second[] = {b, 1, 1};
    const uint32_t size[] = {256, 1, 1};
    loom_kernel_fusion_decision_t decision = {};
    IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
        &target.facts, &reduction, &reduction,
        LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL, first, second, size, size,
        LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE, false, false, &decision));
    EXPECT_EQ(decision.allowed, profitable);
    EXPECT_EQ(decision.expected_savings_ns > 0, profitable);
    EXPECT_EQ(decision.reason,
              profitable ? LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE
                         : LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE);
  };
  check(768, 384, false);
  check(384, 768, false);
  check(2304, 1152, false);
  check(1152, 2304, false);
  check(768, 1152, false);
  check(1152, 768, false);
  check(769, 1153, true);
  check(769, 1154, false);
  check(192, 96, true);
  check(96, 192, true);
  check(768, 1024, true);
  check(512, 512, true);
  // No measured penalty for portable targets.
  target.snapshot.subgroup_size = 32;
  check(768, 384, true);
}

TEST(KernelFusionPolicyTest, RowShapeIsSymmetric) {
  FakeTarget target;
  target.snapshot.max_workgroup_count = {65536, 65536, 65536};
  loom_kernel_launch_site_t a = {}, b = {};
  a.body = b.body = RowSummary(false);
  a.workgroup_size = b.workgroup_size = {256, 1, 1};
  for (bool reverse : {false, true}) {
    a.workgroup_count = {reverse ? 64u : 1024u, 1, 1};
    b.workgroup_count = {reverse ? 1024u : 64u, 1, 1};
    loom_kernel_launch_fusion_candidate_t pair = {};
    pair.legal = true;
    pair.kind = LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL;
    loom_kernel_fusion_decision_t decision = {};
    IREE_ASSERT_OK(
        loom_kernel_fusion_evaluate(&target.facts, &a, &b, &pair, &decision));
    EXPECT_FALSE(decision.allowed);
    EXPECT_EQ(decision.shape_class, LOOM_KERNEL_FUSION_SHAPE_ROW_LARGE);
    EXPECT_EQ(decision.reason,
              LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF);
  }
}

TEST(KernelFusionPolicyTest, RejectsGuardedSyncAndUnsupportedEffects) {
  FakeTarget target;
  loom_kernel_body_summary_t first = RowSummary(false, /*barrier=*/false,
                                                /*collective=*/true);
  loom_kernel_body_summary_t second = RowSummary(false);
  const uint32_t grid[3] = {2, 1, 1};
  const uint32_t small[3] = {64, 1, 1};
  const uint32_t large[3] = {128, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide(
      &target.facts, &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      grid, grid, small, large, LOOM_KERNEL_FUSION_SHAPE_ROW_SMALL,
      /*has_guard=*/true, /*guard_has_sync=*/true, &decision));
  EXPECT_FALSE(decision.allowed);
  EXPECT_EQ(decision.reason, LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT);
}

TEST(KernelFusionPolicyTest, RegionPlanWeightsFrequencyAndRespectsBudget) {
  loom_kernel_fusion_region_edge_t edges[4] = {
      {.first_site = 0,
       .second_site = 2,
       .expected_savings_ns = 100,
       .execution_frequency = 1,
       .workgroup_storage_bytes = 4096,
       .estimated_register_pressure = 20},
      {.first_site = 1,
       .second_site = 3,
       .expected_savings_ns = 80,
       .execution_frequency = 4,
       .workgroup_storage_bytes = 4096,
       .estimated_register_pressure = 30},
      {.first_site = 4,
       .second_site = 5,
       .expected_savings_ns = 300,
       .execution_frequency = 1,
       .workgroup_storage_bytes = 1024,
       .estimated_register_pressure = 10},
      {.first_site = 0,
       .second_site = 5,
       .expected_savings_ns = 500,
       .execution_frequency = 1,
       .workgroup_storage_bytes = 1024,
       .estimated_register_pressure = 40},
  };
  const loom_kernel_fusion_region_plan_t plan =
      loom_kernel_fusion_plan_region(edges, IREE_ARRAYSIZE(edges), UINT64_MAX);
  EXPECT_EQ(plan.total_savings_ns, 620u);
  EXPECT_EQ(plan.selected_count, 2u);
  EXPECT_TRUE(edges[1].selected);
  EXPECT_TRUE(edges[2].selected);
  EXPECT_FALSE(edges[0].selected || edges[3].selected);
  EXPECT_EQ(plan.peak_workgroup_storage_bytes, 4096u);
  EXPECT_EQ(plan.peak_register_pressure, 30u);

  loom_kernel_fusion_region_edge_t budget_edges[2] = {
      {.first_site = 0,
       .second_site = 1,
       .expected_savings_ns = 100,
       .execution_frequency = 1,
       .workgroup_storage_bytes = 4096,
       .estimated_register_pressure = 10},
      {.first_site = 0,
       .second_site = 2,
       .expected_savings_ns = 1000,
       .execution_frequency = 1,
       .workgroup_storage_bytes = 8192,
       .estimated_register_pressure = 10},
  };
  const loom_kernel_fusion_region_plan_t budget =
      loom_kernel_fusion_plan_region(budget_edges, IREE_ARRAYSIZE(budget_edges),
                                     4096);
  EXPECT_EQ(budget.selected_count, 1u);
  EXPECT_TRUE(budget_edges[0].selected);
  EXPECT_FALSE(budget_edges[1].selected);
  EXPECT_EQ(budget.rejected_for_storage_count, 1u);
  EXPECT_EQ(budget.peak_workgroup_storage_bytes, 4096u);

  loom_kernel_fusion_region_edge_t invalid = {.first_site = 2,
                                              .second_site = 1,
                                              .expected_savings_ns = 100,
                                              .execution_frequency = 1};
  const loom_kernel_fusion_region_plan_t rejected =
      loom_kernel_fusion_plan_region(&invalid, 1, UINT64_MAX);
  EXPECT_EQ(rejected.selected_count, 0u);
  EXPECT_EQ(rejected.total_savings_ns, 0u);
}

TEST(KernelFusionPolicyTest, CostBreakdownExplainsComponents) {
  FakeTarget target;
  auto body = RowSummary(false);
  body.operation_count = 64;
  body.activations = 4;
  body.has_vector_memory = true;
  body.memory_endpoint_count = 1;
  const loom_kernel_memory_endpoint_t endpoint = {
      .element = LOOM_SCALAR_TYPE_F32, .store = true, .byte_count = 256};
  body.memory_endpoints = &endpoint;
  const uint32_t grid[3] = {1, 1, 1};
  const uint32_t size[3] = {64, 1, 1};
  loom_kernel_fusion_decision_t decision = {};
  IREE_ASSERT_OK(loom_kernel_fusion_policy_decide_with_exchange(
      &target.facts, &body, &body, LOOM_KERNEL_LAUNCH_FUSION_VERTICAL, grid,
      grid, size, size, LOOM_KERNEL_FUSION_SHAPE_SINGLE_WORKGROUP, false, false,
      LOOM_KERNEL_EXCHANGE_REGISTER, &decision));
  EXPECT_TRUE(decision.allowed);
  EXPECT_GT(decision.cost.launch_overhead_saved_ns, 0);
  EXPECT_LT(decision.cost.instruction_delta_ns, 0);
  EXPECT_LT(decision.cost.register_pressure_penalty_ns, 0);
  EXPECT_GT(decision.cost.memory_delta_ns, 0);
  EXPECT_EQ(decision.cost.total_ns,
            decision.cost.launch_overhead_saved_ns +
                decision.cost.instruction_delta_ns +
                decision.cost.register_pressure_penalty_ns +
                decision.cost.occupancy_penalty_ns +
                decision.cost.memory_delta_ns +
                decision.cost.synchronization_penalty_ns +
                decision.cost.imbalance_penalty_ns +
                decision.cost.calibration_adjustment_ns);
}

TEST(KernelFusionPolicyTest, RanksCompetingProvidersStably) {
  FakeTarget target;
  const loom_kernel_fusion_provider_t* providers[8] = {};
  const iree_host_size_t count = loom_kernel_fusion_rank_providers(
      &target.facts, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL,
      LOOM_KERNEL_FUSION_MATCH_ROW_ELEMENTWISE_CHAIN, providers, 8);
  EXPECT_GE(count, 2u);
  EXPECT_TRUE(iree_string_view_equal(providers[0]->name,
                                     IREE_SV("gfx908-wave64-row-horizontal")));
  EXPECT_TRUE(iree_string_view_equal(providers[1]->name,
                                     IREE_SV("portable-linear-horizontal")));
}

TEST(KernelFusionPolicyTest, MatchesNewComputationalIdioms) {
  auto first = RowSummary(false);
  auto second = RowSummary(false);
  first.activations = 2;
  second.residual_adds = 1;
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_ACTIVATION_RESIDUAL_CHAIN);
  first = RowSummary(false);
  second = RowSummary(false);
  first.scatters = 1;
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_SCATTER_ROUTING_CHAIN);
  first = RowSummary(false);
  second = RowSummary(false);
  first.has_matrix_operations = true;
  second.has_matrix_operations = true;
  EXPECT_EQ(loom_kernel_fusion_match_bodies(
                &first, &second, LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL),
            LOOM_KERNEL_FUSION_MATCH_GEMM_CHAIN);
}

}  // namespace
}  // namespace loom
