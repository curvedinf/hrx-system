// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/schedule.h"

void loom_serve_text_draft_feedback_record(
    loom_serve_text_draft_feedback_t* feedback, uint32_t verifications,
    iree_host_size_t accepted, uint32_t outputs) {
  if (accepted) {
    *feedback = (loom_serve_text_draft_feedback_t){0};
  } else if (verifications) {
    // Three failed anchors include at least two independent publications.
    // A cold start gets a short pause. Persistent rejection doubles it
    // through eight committed outputs. Verification success resets both
    // the miss count and the pause duration for the next difficult span.
    if (verifications >= 3u - feedback->misses) {
      feedback->misses = 0;
      feedback->remaining = (uint8_t)(2u << feedback->penalty);
      if (feedback->penalty < 2) {
        ++feedback->penalty;
      }
    } else {
      feedback->misses += (uint8_t)verifications;
    }
  } else if (feedback->remaining) {
    feedback->remaining -= (uint8_t)iree_min(outputs, feedback->remaining);
  }
}

iree_host_size_t loom_serve_text_request_reservation(
    iree_host_size_t context_capacity, iree_host_size_t input_count,
    iree_host_size_t output_count, iree_host_size_t proposal_depth,
    iree_host_size_t block_size) {
  iree_host_size_t extent = input_count + output_count - 1;
  if (proposal_depth && output_count >= 3 &&
      context_capacity - input_count >= proposal_depth + 1) {
    // The last two-output verifier writes one anchor and a full draft, while
    // only two inputs can commit. Near the context limit only legal launches
    // contribute; an ordinary single-output tail requires no extra credit.
    extent = iree_min(context_capacity, extent + proposal_depth - 1);
  }
  return iree_host_size_ceil_div(extent, block_size) * block_size;
}

uint8_t loom_serve_text_draft_depth(
    const loom_serve_text_draft_feedback_t* feedback, uint8_t max_depth,
    iree_host_size_t context_remaining, iree_host_size_t pending_outputs) {
  if (!feedback || max_depth == 0 || feedback->remaining != 0 ||
      context_remaining < 2 || pending_outputs == 0) {
    return 0;
  }
  uint8_t depth = max_depth;
  if (feedback->penalty) {
    // Geometric backoff, retaining a one-token probe until acceptance resets
    // the penalty. Shift in a wide type to avoid integer promotion surprises.
    uint32_t reduced = (uint32_t)max_depth >> feedback->penalty;
    depth = reduced ? (uint8_t)reduced : 1;
  } else if (feedback->misses) {
    depth = max_depth > feedback->misses
                ? (uint8_t)(max_depth - feedback->misses)
                : 1;
  }
  // The verifier needs one anchor token plus the proposed draft inside the
  // context. Output credit limits how many tokens the request can commit.
  if (context_remaining <= depth) {
    depth = context_remaining ? (uint8_t)(context_remaining - 1) : 0;
  }
  if (pending_outputs < depth + 1) {
    depth = pending_outputs ? (uint8_t)(pending_outputs - 1) : 0;
  }
  return depth;
}
