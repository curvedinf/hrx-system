// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_OPTION_CHAIN_H_
#define LOOMC_OPTION_CHAIN_H_

#include "loom/sanitizer/options.h"
#include "loomc/compile_report.h"
#include "loomc/pass.h"
#include "loomc/pass_trace.h"
#include "loomc/sanitizer.h"
#include "loomc/target.h"
#include "visibility.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_pass_report_t loom_pass_report_t;
typedef struct loom_target_compile_report_t loom_target_compile_report_t;

enum loomc_option_chain_allowed_bit_e {
  LOOMC_OPTION_CHAIN_ALLOW_TARGET_SPECIALIZATION = 1u << 0,
  LOOMC_OPTION_CHAIN_ALLOW_SANITIZER = 1u << 1,
  LOOMC_OPTION_CHAIN_ALLOW_PASS_TRACE = 1u << 2,
  LOOMC_OPTION_CHAIN_ALLOW_NATIVE_PASS_REPORT = 1u << 3,
  LOOMC_OPTION_CHAIN_ALLOW_NATIVE_COMPILE_REPORT = 1u << 4,
  LOOMC_OPTION_CHAIN_ALLOW_PASS_REPORT = 1u << 5,
  LOOMC_OPTION_CHAIN_ALLOW_COMPILE_REPORT = 1u << 6,
  LOOMC_OPTION_CHAIN_ALLOW_DISABLED_PASSES = 1u << 7,
};
typedef uint32_t loomc_option_chain_allowed_t;

typedef struct loomc_option_chain_t {
  // Target specialization descriptor found in the option chain, or NULL.
  const loomc_target_specialization_options_t* target_specialization;
  // True when a sanitizer descriptor was present in the option chain.
  bool has_sanitizer;
  // Sanitizer options found in the option chain.
  loom_sanitizer_options_t sanitizer;
  // Pass trace descriptor found in the option chain, or NULL.
  const loomc_pass_trace_options_t* pass_trace;
  // Result-owned pass report request, or NULL. Exclusive with pass_report.
  const loomc_pass_report_options_t* pass_report_options;
  // Caller-owned pass invocation collector, or NULL.
  loom_pass_report_t* pass_report;
  // Result-owned target report request, or NULL. Exclusive with compile_report.
  const loomc_compile_report_options_t* compile_report_options;
  // Caller-owned target compilation collector, or NULL.
  loom_target_compile_report_t* compile_report;
  // Disabled pass descriptor found in the option chain, or NULL.
  const loomc_disabled_pass_options_t* disabled_passes;
} loomc_option_chain_t;

// Resolves a public option-extension chain into the descriptors allowed by
// |allowed_options|. Known descriptors outside that set and unknown descriptors
// fail loudly.
LOOMC_API_PRIVATE loomc_status_t loomc_option_chain_resolve(
    const void* next, loomc_option_chain_allowed_t allowed_options,
    loomc_option_chain_t* out_options);

// Converts public sanitizer options into compiler-internal sanitizer options.
LOOMC_API_PRIVATE loomc_status_t
loomc_sanitizer_options_resolve(const loomc_sanitizer_options_t* options,
                                loom_sanitizer_options_t* out_options);

// Validates a disabled-pass option descriptor.
LOOMC_API_PRIVATE loomc_status_t loomc_disabled_pass_options_resolve(
    const loomc_disabled_pass_options_t* options);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOMC_OPTION_CHAIN_H_
