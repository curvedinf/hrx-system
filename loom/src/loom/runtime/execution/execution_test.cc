// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/execution/execution.h"

#include "iree/testing/gtest.h"

namespace {

TEST(ExecutionTest, NullLifetimeOperations) {
  loom_runtime_execution_retain(nullptr);
  loom_runtime_execution_release(nullptr);
}

TEST(ExecutionTest, IndependentDispatchesMayOmitInterDispatchBarriers) {
  loom_runtime_execution_dispatch_request_t requests[4] = {};
  requests[2].no_barrier_before = true;
  EXPECT_FALSE(loom_runtime_execution_dispatch_needs_barrier(requests, 4, 0));
  EXPECT_TRUE(loom_runtime_execution_dispatch_needs_barrier(requests, 4, 1));
  EXPECT_FALSE(loom_runtime_execution_dispatch_needs_barrier(requests, 4, 2));
  EXPECT_TRUE(loom_runtime_execution_dispatch_needs_barrier(requests, 4, 3));
  EXPECT_FALSE(loom_runtime_execution_dispatch_needs_barrier(requests, 4, 4));
  EXPECT_FALSE(loom_runtime_execution_dispatch_needs_barrier(nullptr, 4, 1));
}

}  // namespace
