// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SCHEDULE_H_
#define LOOM_SERVE_SERVICE_TEXT_SCHEDULE_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Feedback is private to a single request, independent of its resident slot.
// An owner samples it at admission and updates it once after device completion.
typedef struct loom_serve_text_draft_feedback_t {
  // Consecutive target verifications without a single accepted draft token.
  uint8_t misses;
  // Ordinary target outputs to commit before another verifier is worthwhile.
  uint8_t remaining;
  // Saturating exponent for repeated failed probes. Reset on acceptance.
  uint8_t penalty;
} loom_serve_text_draft_feedback_t;

// A paired publication reports only aggregate acceptance. Treat any accepted
// prefix as a success, even when the other verifier rejected its entire draft.
void loom_serve_text_draft_feedback_record(
    loom_serve_text_draft_feedback_t* feedback, uint32_t verifications,
    iree_host_size_t accepted, uint32_t outputs);

// Reserves page-rounded capacity for a validated request through completion.
// input_count includes retained and appended input. The final selected output
// stays pending and does not enter KV. Legal speculative steps may transiently
// write past that committed endpoint, even when output credit is only two.
// Positive input/output counts already fit context_capacity; proposal_depth is
// within the source-validated draft depth and block_size is positive. No
// allocation or state mutation.
iree_host_size_t loom_serve_text_request_reservation(
    iree_host_size_t context_capacity, iree_host_size_t input_count,
    iree_host_size_t output_count, iree_host_size_t proposal_depth,
    iree_host_size_t block_size);

// Chooses the next speculative proposal depth for one request.
//
// |max_depth| is the source-validated upper bound. |context_remaining| is the
// number of tokens still available before the context limit. |pending_outputs|
// is the output credit still available for this request. The policy is pure
// and deterministic: zero disables speculation, successful acceptance returns
// to the full depth, repeated rejection backs off geometrically, and the
// result never exceeds what the context and output credit can legally verify.
uint8_t loom_serve_text_draft_depth(
    const loom_serve_text_draft_feedback_t* feedback, uint8_t max_depth,
    iree_host_size_t context_remaining, iree_host_size_t pending_outputs);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SCHEDULE_H_
