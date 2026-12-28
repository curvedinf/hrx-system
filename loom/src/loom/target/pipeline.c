// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/pipeline.h"

#include <stdlib.h>
#include <string.h>

#include "loom/codegen/low/pipeline/pipeline.h"
#include "loom/pass/builder.h"
#include "loom/sanitizer/options.h"
#include "loom/transforms/symbol/template_expansion_pipeline.h"

typedef struct loom_target_pipeline_build_context_t {
  // Target providers linked into the current compile driver.
  const loom_target_environment_t* target_environment;
  // Pass capabilities required by produced pass IR.
  loom_pass_environment_t pass_environment;
  // Caller-selected options for the pipeline.
  const loom_target_pipeline_options_t* options;
  // True when source-low output is a required-asm artifact surface.
  bool source_low_artifact_preparation;
  // True when this inspection pipeline must verify its final target-Low IR.
  bool verify_source_low_output;
  // Sanitizer options resolved for the pipeline being built.
  loom_sanitizer_options_t sanitizer_options;
} loom_target_pipeline_build_context_t;

typedef struct loom_target_pipeline_function_body_t {
  // Authored function representation selected by this phase: source or low.
  iree_string_view_t representation;
  // Function-anchor body builder guarded by the target predicate.
  loom_pass_ir_body_build_fn_t build_body;
  // Opaque user data forwarded to |build_body|.
  void* user_data;
} loom_target_pipeline_function_body_t;

// Removes passes named in the options from a built pipeline. See the
// definition below for the validation contract.
static iree_status_t loom_target_pipeline_filter_disabled_passes(
    loom_module_t* module, const loom_op_t* pipeline_op,
    const loom_target_pipeline_options_t* options, bool validate);

static iree_status_t loom_target_pipeline_resolve_control_flow_lowering(
    const loom_target_pipeline_options_t* options,
    loom_target_control_flow_lowering_t* out_lowering) {
  if (options == NULL) {
    *out_lowering = LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
    return iree_ok_status();
  }
  switch (options->control_flow_lowering) {
    case LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG:
    case LOOM_TARGET_CONTROL_FLOW_LOWERING_STRUCTURED_LOW:
      *out_lowering = options->control_flow_lowering;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown target control-flow lowering mode %d",
                              (int)options->control_flow_lowering);
  }
}

static iree_status_t loom_target_pipeline_build_run(loom_builder_t* builder,
                                                    iree_string_view_t key) {
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(builder, 0, key, loom_named_attr_slice_empty(),
                                &run_op);
}

static bool loom_target_pipeline_sanitizer_enabled(
    const loom_target_pipeline_build_context_t* context) {
  return loom_sanitizer_options_is_enabled(&context->sanitizer_options);
}

static bool loom_target_pipeline_sanitizer_has_checks(
    const loom_target_pipeline_build_context_t* context,
    loom_sanitizer_checks_t checks) {
  return iree_any_bit_set(context->sanitizer_options.checks, checks);
}

static bool loom_target_pipeline_source_to_low_has_memory_diagnostics(
    const loom_target_pipeline_build_context_t* context) {
  if (!context->options) {
    return false;
  }
  return iree_any_bit_set(
      context->options->source_to_low_legality_diagnostic_flags,
      LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_MEMORY_ACCESS);
}

static iree_status_t loom_target_pipeline_build_string_attr(
    loom_builder_t* builder, iree_string_view_t name, iree_string_view_t value,
    loom_named_attr_t* out_attr) {
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(builder->module, name, &name_id));
  loom_string_id_t value_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(builder->module, value, &value_id));
  *out_attr = (loom_named_attr_t){
      .name_id = name_id,
      .value = loom_attr_string(value_id),
  };
  return iree_ok_status();
}

static iree_status_t loom_target_pipeline_build_run_with_string_option(
    loom_builder_t* builder, iree_string_view_t key, iree_string_view_t name,
    iree_string_view_t value) {
  loom_named_attr_t option_attr = {0};
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
      builder, name, value, &option_attr));
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(
      builder, LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS, key,
      loom_make_named_attr_slice(&option_attr, 1), &run_op);
}

static iree_status_t loom_target_pipeline_build_run_with_uint32_option(
    loom_builder_t* builder, iree_string_view_t key, iree_string_view_t name,
    uint32_t value) {
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(builder->module, name, &name_id));
  const loom_named_attr_t option_attr = {
      .name_id = name_id,
      .value = loom_attr_i64((int64_t)value),
  };
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(
      builder, LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS, key,
      loom_make_named_attr_slice(&option_attr, 1), &run_op);
}

static iree_status_t loom_target_pipeline_build_inline_callables(
    loom_builder_t* builder, iree_string_view_t stage) {
  loom_named_attr_t option_attrs[2] = {0};
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
      builder, IREE_SV("policy"), IREE_SV("target"), &option_attrs[0]));
  iree_host_size_t option_count = 1;
  if (!iree_string_view_is_empty(stage)) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
        builder, IREE_SV("stage"), stage, &option_attrs[option_count++]));
  }
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(
      builder, LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS,
      IREE_SV("inline-callables"),
      loom_make_named_attr_slice(option_attrs, option_count), &run_op);
}

static iree_status_t loom_target_pipeline_build_target_legalize(
    loom_builder_t* builder, iree_string_view_t mode) {
  return loom_target_pipeline_build_run_with_string_option(
      builder, IREE_SV("target-legalize"), IREE_SV("mode"), mode);
}

static iree_status_t loom_target_pipeline_build_projected_target_legalize(
    loom_builder_t* builder) {
  loom_named_attr_t option_attrs[2] = {0};
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
      builder, IREE_SV("mode"), IREE_SV("complete"), &option_attrs[0]));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
      builder, IREE_SV("boundaries"), IREE_SV("projected"), &option_attrs[1]));
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(
      builder, LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS, IREE_SV("target-legalize"),
      loom_make_named_attr_slice(option_attrs, 2), &run_op);
}

static iree_status_t loom_target_pipeline_build_sanitizer_assertion_selection(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  iree_string_view_t checks_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_sanitizer_checks_format(
      context->sanitizer_options.checks, &checks_value));
  return loom_target_pipeline_build_run_with_string_option(
      builder, IREE_SV("sanitizer-insert-assertions"), IREE_SV("checks"),
      checks_value);
}

static iree_status_t
loom_target_pipeline_build_sanitizer_assertion_materialization(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(
      builder, IREE_SV("sanitizer-materialize-assertions"));
}

static iree_status_t loom_target_pipeline_build_sanitizer_race_finalization(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context = user_data;
  loom_target_control_flow_lowering_t lowering;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &lowering));
  return lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG
             ? loom_target_pipeline_build_run(builder, IREE_SV("scf-to-cfg"))
             : iree_ok_status();
}

static iree_status_t loom_target_pipeline_build_sanitizer_race_observations(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  iree_string_view_t checks_value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_sanitizer_checks_format(
      context->sanitizer_options.checks, &checks_value));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run_with_string_option(
      builder, IREE_SV("sanitizer-insert-race-observations"), IREE_SV("checks"),
      checks_value));
  // Vector observations retain loops after ordinary source CFG finalization.
  loom_op_t* changed = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_sanitizer_race_finalization,
      user_data, &changed);
}

static iree_status_t loom_target_pipeline_build_vector_memory_footprint(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder,
                                        IREE_SV("vector-memory-footprint"));
}

static iree_status_t loom_target_pipeline_build_target_function_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_function_body_t* body =
      (const loom_target_pipeline_function_body_t*)user_data;
  loom_op_t* where_op = NULL;
  return loom_pass_ir_build_where(builder, 0, IREE_SV("target"),
                                  loom_named_attr_slice_empty(),
                                  body->build_body, body->user_data, &where_op);
}

static iree_status_t loom_target_pipeline_build_function_representation(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_function_body_t* body =
      (const loom_target_pipeline_function_body_t*)user_data;
  loom_op_t* where_op = NULL;
  return loom_pass_ir_build_where(
      builder, 0, body->representation, loom_named_attr_slice_empty(),
      loom_target_pipeline_build_target_function_body, user_data, &where_op);
}

static iree_status_t loom_target_pipeline_build_for_target_functions(
    loom_builder_t* builder, iree_string_view_t representation,
    loom_pass_ir_body_build_fn_t build_body, void* user_data,
    loom_op_t** out_for_op) {
  const loom_target_pipeline_function_body_t body = {
      .representation = representation,
      .build_body = build_body,
      .user_data = user_data,
  };
  return loom_pass_ir_build_for(
      builder, LOOM_PASS_ANCHOR_FUNC,
      loom_target_pipeline_build_function_representation, (void*)&body,
      out_for_op);
}

static iree_status_t loom_target_pipeline_build_canonicalize_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder, IREE_SV("canonicalize"));
}

static iree_status_t loom_target_pipeline_build_combine_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder, IREE_SV("combine"));
}

static iree_status_t loom_target_pipeline_build_expanded_source_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_combine_body(builder, user_data));
  // Expansion exposes private storage that previously escaped into a callee.
  // Combine first to remove unused call results before promotion classifies
  // their reads. Subsequent cleanup can then erase dead calculations and loops
  // retained by unobserved writes.
  return loom_target_pipeline_build_run(builder,
                                        IREE_SV("promote-private-fragments"));
}

static iree_status_t loom_target_pipeline_build_cse_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder, IREE_SV("cse"));
}

static iree_status_t loom_target_pipeline_build_deduplicate_target_functions(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"), loom_target_pipeline_build_cse_body, NULL,
      &for_op);
}

static iree_status_t
loom_target_pipeline_build_cleanup_expanded_target_functions(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  // Selected providers can expose more ordinary helpers. Give those helpers
  // the caller's context before the next template-selection iteration.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  // Newly specialized helpers must participate in CSE before inlining costs
  // their bodies; repeated constants and view construction are shared work.
  loom_op_t* specialized_source_changed = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_deduplicate_target_functions, NULL,
      &specialized_source_changed));
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_expanded_source_cleanup_body, NULL, &for_op);
}

static iree_status_t loom_target_pipeline_build_source_to_low(
    loom_builder_t* builder, const loom_target_pipeline_options_t* options) {
  loom_named_attr_t option_attrs[4] = {0};
  loom_named_attr_slice_t option_slice = loom_named_attr_slice_empty();
  iree_host_size_t option_count = 0;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      options, &control_flow_lowering));
  if (control_flow_lowering ==
      LOOM_TARGET_CONTROL_FLOW_LOWERING_STRUCTURED_LOW) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
        builder, IREE_SV("control-flow"), IREE_SV("structured-low"),
        &option_attrs[option_count++]));
  }
  if (options != NULL && options->source_to_low_max_errors != 0) {
    loom_string_id_t option_name_id = LOOM_STRING_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        builder->module, IREE_SV("max-errors"), &option_name_id));
    option_attrs[option_count++] = (loom_named_attr_t){
        .name_id = option_name_id,
        .value = loom_attr_i64(options->source_to_low_max_errors),
    };
  }
  const loom_target_low_legality_diagnostic_flags_t diagnostic_flags =
      options != NULL ? options->source_to_low_legality_diagnostic_flags : 0;
  if (diagnostic_flags != 0) {
    iree_string_view_t diagnostics_value = iree_string_view_empty();
    switch (diagnostic_flags) {
      case LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_MEMORY_ACCESS:
        diagnostics_value = IREE_SV("memory");
        break;
      case LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_OPERAND_FORM:
        diagnostics_value = IREE_SV("operand-forms");
        break;
      case LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_ALL:
        diagnostics_value = IREE_SV("all");
        break;
      default:
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "unknown source-to-low legality diagnostic flags 0x%08X",
            diagnostic_flags);
    }
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
        builder, IREE_SV("diagnostics"), diagnostics_value,
        &option_attrs[option_count++]));
  }
  const loom_sanitizer_reporting_mode_t sanitizer_reporting_mode =
      options != NULL ? options->sanitizer.reporting_mode
                      : LOOM_SANITIZER_REPORTING_MODE_DEFAULT;
  if (sanitizer_reporting_mode != LOOM_SANITIZER_REPORTING_MODE_DEFAULT) {
    iree_string_view_t reporting_value = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_sanitizer_reporting_mode_format(
        sanitizer_reporting_mode, &reporting_value));
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
        builder, IREE_SV("sanitizer-reporting"), reporting_value,
        &option_attrs[option_count++]));
  }
  if (option_count != 0) {
    option_slice = loom_make_named_attr_slice(option_attrs, option_count);
  }

  loom_op_t* run_op = NULL;
  const loom_pass_run_build_flags_t build_flags =
      option_count != 0 ? LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS : 0;
  return loom_pass_ir_build_run(builder, build_flags, IREE_SV("source-to-low"),
                                option_slice, &run_op);
}

static iree_status_t loom_target_pipeline_contribute_phase(
    loom_builder_t* builder,
    const loom_target_pipeline_build_context_t* context,
    loom_target_pipeline_phase_t phase) {
  // A phase is one change boundary even when several providers contribute.
  // Otherwise a trailing provider's no-op hides earlier mutations from the
  // following `if changed` cleanup.
  loom_pass_ir_scope_t scope;
  IREE_RETURN_IF_ERROR(
      loom_pass_ir_begin_repeat(builder, LOOM_PASS_REPEAT_BUILD_FLAG_HAS_COUNT,
                                LOOM_PASS_REPEAT_MODE_FIXED, 1, 0, &scope));
  iree_status_t status = loom_target_environment_contribute_pipeline(
      context->target_environment, phase, context->pass_environment, builder);
  if (!iree_status_is_ok(status)) {
    loom_pass_ir_abandon_scope(builder, &scope);
    return status;
  }
  return loom_pass_ir_end_scope(builder, &scope);
}

static iree_status_t loom_target_pipeline_build_cleanup(
    loom_builder_t* builder) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("canonicalize")));
  return loom_target_pipeline_build_run(builder, IREE_SV("cse"));
}

static iree_status_t loom_target_pipeline_build_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_cleanup(builder);
}

static iree_status_t loom_target_pipeline_build_combining_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_combine_body(builder, user_data));
  return loom_target_pipeline_build_run(builder, IREE_SV("cse"));
}

static iree_status_t loom_target_pipeline_build_cleanup_if_changed(
    loom_builder_t* builder) {
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_cleanup_body, NULL, &if_changed_op);
}

static iree_status_t loom_target_pipeline_build_cleanup_target_functions(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"), loom_target_pipeline_build_cleanup_body, NULL,
      &for_op);
}

static iree_status_t
loom_target_pipeline_build_source_normalization_before_authoring_expansion(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context, LOOM_TARGET_PIPELINE_PHASE_SOURCE_NORMALIZATION));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("normalize-kernel-resources")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("promote-private-fragments")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_combine_body(builder, NULL));
  return loom_target_pipeline_build_run(builder, IREE_SV("cse"));
}

static iree_status_t
loom_target_pipeline_build_source_preparation_before_legalize(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("legalize-math")));
  // Several recipes can widen the same operand. Share those expressions
  // before target legalization expands each conversion into instructions.
  loom_op_t* math_changed = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_cse_body, NULL, &math_changed));
  // Materialize selected and carried view origins before native memory
  // legalization queries their address expressions.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("decompose-view-transports")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("workgroup-rhs-layout")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("workgroup-vector-layout")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("workgroup-load-staging")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("workgroup-fragment-init")));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("scf-if-sink")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("hoist-region-loads")));
  return loom_target_pipeline_build_cleanup_if_changed(builder);
}

static iree_status_t
loom_target_pipeline_build_source_safe_normalization_after_legalize(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  if (loom_target_pipeline_sanitizer_enabled(context)) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
        builder, IREE_SV("vector-memory-to-scalar")));
  }
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("relax-spin-acquire")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("linearize-view-accesses")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup(builder));

  // CSE may replace a branch predicate and leave assumptions on a newly
  // unreachable edge. Recanonicalize only when CSE changed the function so
  // dead edges and their contradictory assumptions are removed before target
  // verification.
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_canonicalize_body, NULL,
      &if_changed_op);
}

static iree_status_t loom_target_pipeline_build_source_loop_fusion(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("loop-fusion")));
  return loom_target_pipeline_build_cleanup_if_changed(builder);
}

// Per-thread unit-stride loops become 16-byte element groups before loop
// scheduling sees them. The lanes of one group are adjacent scalar accesses,
// so combining lets view-access coalescing merge them into 128-bit vector
// accesses; canonicalization then folds the grouped bounds.
static iree_status_t loom_target_pipeline_build_reblocking_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_combine_body(builder, user_data));
  return loom_target_pipeline_build_cleanup(builder);
}

static iree_status_t loom_target_pipeline_build_source_thread_loop_reblocking(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("reblock-thread-loops")));
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_reblocking_cleanup_body, NULL,
      &if_changed_op);
}

static iree_status_t loom_target_pipeline_build_source_loop_pipelining(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run_with_uint32_option(
      builder, IREE_SV("pipeline-scf-for"), IREE_SV("auto-depth"), 3));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup_if_changed(builder));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("decompose-scf-layout-transports")));
  return loom_target_pipeline_build_cleanup_if_changed(builder);
}

static iree_status_t loom_target_pipeline_build_dce_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder, IREE_SV("dce"));
}

static iree_status_t
loom_target_pipeline_build_view_root_selection_decomposition(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("decompose-view-root-selections")));
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_dce_body, NULL, &if_changed_op);
}

static iree_status_t loom_target_pipeline_build_source_loop_unrolling(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_named_attr_t options[2] = {0};
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      builder->module, IREE_SV("auto-factor"), &options[0].name_id));
  options[0].value = loom_attr_i64(4);
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      builder->module, IREE_SV("auto-narrow-factor"), &options[1].name_id));
  options[1].value = loom_attr_i64(16);
  loom_op_t* run = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_run(
      builder, LOOM_PASS_RUN_BUILD_FLAG_HAS_OPTIONS, IREE_SV("unroll-scf-for"),
      loom_make_named_attr_slice(options, IREE_ARRAYSIZE(options)), &run));
  // Expansion exposes source combines across iterations, including complete
  // vector constructions that native lowering must see as one operation.
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_combining_cleanup_body, NULL,
      &if_changed_op);
}

static iree_status_t
loom_target_pipeline_build_post_expansion_private_storage_promotion(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("promote-private-fragments")));
  return loom_target_pipeline_build_cleanup_if_changed(builder);
}

static iree_status_t loom_target_pipeline_build_legalized_source_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  // Final legalization can expose scalar cells by decomposing vector accesses
  // and private atomics. Promote those cells before physical storage selection.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("promote-private-fragments")));
  return loom_target_pipeline_build_cleanup(builder);
}

static iree_status_t loom_target_pipeline_build_legalized_source_cleanup(
    loom_builder_t* builder, void* user_data) {
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_legalized_source_cleanup_body, user_data,
      &for_op);
}

// Motion consumes structured loop entry and effect facts before CFG conversion
// erases those boundaries, including when lexical workers are still inline.
static iree_status_t loom_target_pipeline_build_source_cfg_lowering(
    loom_builder_t* builder) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("licm")));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("scf-to-cfg")));
  return loom_target_pipeline_build_run(builder, IREE_SV("cfg-simplify"));
}

static iree_status_t loom_target_pipeline_build_structured_source_finalization(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_view_root_selection_decomposition(builder,
                                                                   user_data));
  // Legalization can leave scalar lanes at the original vector read while
  // materializing their arithmetic much later, at the consuming operation.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("sink-single-use-reads")));
  return loom_target_pipeline_build_run(builder, IREE_SV("licm"));
}

static iree_status_t
loom_target_pipeline_build_cfg_source_finalization_after_bank_sroa(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("sink-single-use-reads")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup_if_changed(builder));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_view_root_selection_decomposition(builder,
                                                                   NULL));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_source_cfg_lowering(builder));
  // This is the final source canonicalization boundary before lowering. Run it
  // even when CFG simplification made no change because canonicalization may
  // have independent pending work, such as propagating callee effect contracts.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup(builder));
  return loom_target_pipeline_build_run(builder, IREE_SV("branch-sink"));
}

static iree_status_t loom_target_pipeline_build_cfg_simplification_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(builder, IREE_SV("cfg-simplify"));
}

static iree_status_t loom_target_pipeline_build_low_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("canonicalize")));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("low-cse")));
  return loom_target_pipeline_build_run(builder, IREE_SV("low-dce"));
}

static iree_status_t loom_target_pipeline_build_low_cleanup(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));

  loom_op_t* for_op = NULL;
  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("low"),
        loom_target_pipeline_build_cfg_simplification_body, NULL, &for_op));
  }
  // Compose every eligible Low function in one boundary-projection plan. The
  // surrounding simplification and cleanup remain target-function local.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("low-decompose-cfg-tuples")));
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("low"), loom_target_pipeline_build_low_cleanup_body,
      NULL, &for_op);
}

static iree_status_t loom_target_pipeline_build_inlined_source_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));
  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("cfg-simplify")));
  }
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_expanded_source_cleanup_body(builder, NULL));
  return loom_target_pipeline_build_run(builder, IREE_SV("cse"));
}

static iree_status_t loom_target_pipeline_build_inlined_source_cleanup(
    loom_builder_t* builder, void* user_data) {
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_inlined_source_cleanup_body, user_data,
      &for_op);
}

static iree_status_t loom_target_pipeline_build_preparatory_source_inlining(
    loom_builder_t* builder, void* user_data) {
  // Remove boundaries without a target ABI before target legalization so
  // caller facts guide representation selection. A callable exit retains its
  // semantic boundary until target control flow has made completion legal.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inline_callables(builder, IREE_SV("prepare")));
  loom_op_t* inlining_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_inlined_source_cleanup, user_data,
      &inlining_changed_op);
}

static iree_status_t
loom_target_pipeline_build_boundary_projection_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));

  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(builder, IREE_SV("dce")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("decompose-view-root-selections")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(builder, IREE_SV("dce")));
  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("scf-to-cfg")));
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("cfg-simplify")));
  }
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup(builder));
  return control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG
             ? loom_target_pipeline_build_run(builder, IREE_SV("branch-sink"))
             : iree_ok_status();
}

static iree_status_t
loom_target_pipeline_build_source_legalization_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));

  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("scf-to-cfg")));
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("cfg-simplify")));
  }
  return loom_target_pipeline_build_legalized_source_cleanup_body(builder,
                                                                  user_data);
}

static iree_status_t loom_target_pipeline_build_source_legalization_cleanup(
    loom_builder_t* builder, void* user_data) {
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_legalization_cleanup_body, user_data,
      &for_op);
}

static iree_status_t loom_target_pipeline_build_resumed_source_relegalization(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_target_legalize(builder, IREE_SV("complete")));
  // Target legalization can materialize structured source guards. Restore the
  // selected target control-flow form only when it changed the source.
  loom_op_t* legalization_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_source_legalization_cleanup,
      user_data, &legalization_changed_op);
}

static iree_status_t loom_target_pipeline_build_resumed_source_cleanup(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inlined_source_cleanup(builder, user_data));
  // Deferred inlining merges source that complete target legalization already
  // processed independently. Its cleanup can form new source operations, so
  // reestablish target legality only when that cleanup changed the source.
  loom_op_t* cleanup_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_resumed_source_relegalization,
      user_data, &cleanup_changed_op);
}

static iree_status_t loom_target_pipeline_build_resumed_source_inlining(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inline_callables(builder, IREE_SV("resume")));
  loom_op_t* inlining_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_resumed_source_cleanup, user_data,
      &inlining_changed_op);
}

static iree_status_t loom_target_pipeline_build_boundary_projection_cleanup(
    loom_builder_t* builder, void* user_data) {
  loom_op_t* for_op = NULL;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_boundary_projection_cleanup_body, user_data,
      &for_op));
  // Projected legalization consumes the finalized physical CFG but can
  // materialize new structured source guards, such as dynamic native-packet
  // selection. Re-finalize the target source set only when legalization
  // changed it, before source-to-Low consumes the CFG contract.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_projected_target_legalize(builder));
  loom_op_t* legalization_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_source_legalization_cleanup,
      user_data, &legalization_changed_op);
}

static iree_status_t loom_target_pipeline_build_boundary_projection(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("project-boundary-representations")));
  loom_op_t* projection_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_boundary_projection_cleanup,
      user_data, &projection_changed_op);
}

static iree_status_t loom_target_pipeline_build_predicate_lifetimes(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  return loom_target_pipeline_build_run(
      builder, IREE_SV("project-loop-predicate-lifetimes"));
}

static iree_status_t loom_target_pipeline_build_source_low_artifact_preparation(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  return loom_target_pipeline_contribute_phase(
      builder, context,
      LOOM_TARGET_PIPELINE_PHASE_SOURCE_LOW_ARTIFACT_PREPARATION);
}

static iree_status_t loom_target_pipeline_build_low_preparation(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context, LOOM_TARGET_PIPELINE_PHASE_TARGET_LOW_MATERIALIZATION));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context, LOOM_TARGET_PIPELINE_PHASE_TARGET_LOW_PREPARATION));
  return loom_low_pipeline_build_packetization_preparation(builder);
}

static iree_status_t loom_target_pipeline_build_expanded_source_body(
    loom_builder_t* builder, void* user_data) {
  // Template applications in ordinary helpers consume the same invocation
  // context as applications written directly in the entry.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  loom_op_t* for_op = NULL;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_normalization_before_authoring_expansion,
      user_data, &for_op));
  IREE_RETURN_IF_ERROR(loom_template_expansion_pipeline_build(
      builder, loom_target_pipeline_build_cleanup_expanded_target_functions,
      NULL));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("materialize-buffer-constants")));
  return loom_target_pipeline_build_run(builder,
                                        IREE_SV("materialize-locations"));
}

static iree_status_t loom_target_pipeline_build_worker_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));
  // Physical selection consumes the loop schedules and executable control of
  // both lexical and named workers.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_cleanup(builder));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_source_loop_fusion(builder, user_data));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_source_thread_loop_reblocking(
      builder, user_data));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_source_loop_pipelining(builder, user_data));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_source_loop_unrolling(builder, user_data));
  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_source_cfg_lowering(builder));
  }
  return loom_target_pipeline_build_cleanup(builder);
}

static bool loom_target_pipeline_prepares_workers(
    const loom_target_environment_t* environment) {
  const loom_target_provider_set_t* providers = environment->provider_set;
  for (iree_host_size_t i = 0; i < providers->provider_count; ++i) {
    if (providers->providers[i]->requires_worker_preparation) {
      return true;
    }
  }
  return false;
}

iree_status_t loom_target_pipeline_build_worker_program(
    loom_module_t* module, const loom_target_pipeline_options_t* options,
    const loom_target_environment_t* environment, loom_op_t** out_pipeline) {
  *out_pipeline = NULL;
  if (!loom_target_pipeline_prepares_workers(environment)) {
    return iree_ok_status();
  }
  loom_target_pipeline_build_context_t context = {.options = options};
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_pipeline(
      module, IREE_SV("__loomc_worker_pipeline"), LOOM_PASS_ANCHOR_FUNC,
      loom_target_pipeline_build_worker_body, &context, out_pipeline));
  const iree_status_t status = loom_target_pipeline_filter_disabled_passes(
      module, *out_pipeline, options, false);
  if (!iree_status_is_ok(status)) {
    *out_pipeline = NULL;
  }
  return status;
}

typedef struct loom_target_worker_preparation_t {
  // Authored lexical region or independently named strand definition.
  iree_string_view_t form;
  // Common pipeline options for both forms.
  loom_target_pipeline_build_context_t* context;
} loom_target_worker_preparation_t;

static iree_status_t loom_target_pipeline_build_worker_preparation(
    loom_builder_t* builder, void* user_data) {
  const loom_target_worker_preparation_t* preparation = user_data;
  loom_named_attr_t form;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_string_attr(
      builder, IREE_SV("worker_preparation"), preparation->form, &form));
  loom_op_t* where_op = NULL;
  return loom_pass_ir_build_where(
      builder, LOOM_PASS_WHERE_BUILD_FLAG_HAS_ATTRS, IREE_SV("target"),
      loom_make_named_attr_slice(&form, 1),
      loom_target_pipeline_build_worker_body, preparation->context, &where_op);
}

static iree_status_t loom_target_pipeline_build_prepare_workers(
    loom_builder_t* builder, loom_target_pipeline_build_context_t* context,
    iree_string_view_t form) {
  if (!loom_target_pipeline_prepares_workers(context->target_environment)) {
    return iree_ok_status();
  }
  loom_target_worker_preparation_t preparation = {form, context};
  loom_op_t* for_op;
  return loom_pass_ir_build_for(builder, LOOM_PASS_ANCHOR_FUNC,
                                loom_target_pipeline_build_worker_preparation,
                                &preparation, &for_op);
}

static iree_status_t loom_target_pipeline_build_execution_cleanup(
    loom_builder_t* builder, void* user_data) {
  // Execution realization introduces ordinary helper boundaries after the
  // initial source inlining pass. Consume required source calls before private
  // storage promotion and target resource legalization make those boundaries
  // physical. Callable exits retain the same staged completion contract.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inline_callables(builder, IREE_SV("prepare")));
  // Realized channel endpoints introduce ordinary source expressions and CFG
  // forwarding edges after initial normalization. Normalize them under their
  // worker target contexts before target legalization selects native packets.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inlined_source_cleanup(builder, user_data));
  // Ordered workers can share a physical entry whose context differs from
  // their outlined contexts. Reproject the retained calls after their bodies
  // move into that entry, then retire obsolete helper versions before
  // legalization requires facts from their now-absent callers.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  return loom_target_pipeline_build_run(builder, IREE_SV("symbol-dce"));
}

static iree_status_t loom_target_pipeline_build_finalize_refined_callgraph(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  // Boundary specialization retargets every concrete call away from the
  // generic private definition. Erase that now-unreachable definition and
  // reconcile its function version before registering the new specializations.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("symbol-dce")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  // Refinement can leave one call to a formerly shared body. Reprice those
  // calls while the source representation and caller facts remain available.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_inline_callables(builder, IREE_SV("prepare")));
  // Exact boundary facts become body constants. Remove newly unreachable
  // branches and their edge assumptions before target legalization checks
  // those assumptions against the refined facts.
  return loom_target_pipeline_build_cleanup_target_functions(builder, NULL);
}

static iree_status_t loom_target_pipeline_build_math_function_callgraph(
    loom_builder_t* builder, void* user_data) {
  // Bind the tables and target versions introduced by private definitions.
  // The following source pipeline already normalizes their callers.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("materialize-buffer-constants")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  return loom_target_pipeline_build_inline_callables(builder,
                                                     IREE_SV("prepare"));
}

static iree_status_t loom_target_pipeline_build_refine_boundaries(
    loom_builder_t* builder) {
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run_with_string_option(
      builder, IREE_SV("refine-boundaries"), IREE_SV("mode"),
      IREE_SV("encodings")));
  // Boundary specialization may replace a generic private definition with new
  // concrete definitions. Retire the obsolete version and project the new
  // definitions into their callers' target contexts before target-local passes
  // acquire the function-version list.
  loom_op_t* refinement_changed = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_finalize_refined_callgraph, NULL,
      &refinement_changed);
}

static iree_status_t loom_target_pipeline_build_realized_lexical_workers(
    loom_builder_t* builder, void* user_data) {
  // Execution realization may introduce pipeline strands after the initial
  // lexical-worker boundary. Give them the same scheduling and control-flow
  // preparation as authored strands before target-owned execution lowering.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_prepare_workers(
      builder, user_data, IREE_SV("lexical")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("outline-pipeline-strands")));
  // Outlining gives every spatial worker its own target context. Reproject
  // retained helper closures into those contexts before target-aware worker
  // lowering observes their call edges.
  return loom_target_pipeline_build_run(builder,
                                        IREE_SV("specialize-target-callgraph"));
}

static iree_status_t loom_target_pipeline_build_source_low_body(
    loom_builder_t* builder, void* user_data) {
  const loom_target_pipeline_build_context_t* context =
      (const loom_target_pipeline_build_context_t*)user_data;
  loom_target_control_flow_lowering_t control_flow_lowering =
      LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG;
  IREE_RETURN_IF_ERROR(loom_target_pipeline_resolve_control_flow_lowering(
      context->options, &control_flow_lowering));
  loom_op_t* for_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_expanded_source_body(builder, user_data));
  // Drop unreachable handlers before inlining functions into kernel or
  // worker bodies. CFG targets keep live scopes until boundary projection.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG
                   ? IREE_SV("simplify-errors")
                   : IREE_SV("project-errors")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_preparatory_source_inlining(
      builder, user_data));
  // Lexical loops can borrow view facts that their outlined formals would
  // lose. Named strands keep their original definitions through outlining.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_prepare_workers(
      builder, user_data, IREE_SV("lexical")));
  // Worker bodies enter the existing function pipeline after required source
  // expansion, while their target-specific math and representations are still
  // available for legalization. Outlining registers their target versions.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("outline-pipeline-strands")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("specialize-target-callgraph")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context,
      LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_REALIZATION));
  loom_op_t* realization_changed = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_realized_lexical_workers, user_data,
      &realization_changed));
  // The final projection identifies each worker version once, even if many
  // placements call it or a construction helper exposed it during expansion.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_prepare_workers(
      builder, user_data, IREE_SV("named")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context, LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_LOWERING));
  loom_op_t* execution_changed = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_execution_cleanup, user_data,
      &execution_changed));
  // Authoring and execution expansion have now exposed the complete semantic
  // call graph. Resolve facts owned by private callable boundaries before
  // target-local analysis requires concrete dependent types such as view
  // layouts and extents.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_refine_boundaries(builder));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_preparation_before_legalize, user_data,
      &for_op));
  // A program target may realize a different ISA for its workers. Select
  // private math after function-local legalization has used the worker
  // facts to fold identities and select fixed-degree products and roots.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
      builder, IREE_SV("materialize-math-functions")));
  loom_op_t* functions_changed = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_math_function_callgraph, NULL,
      &functions_changed));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_target_legalize(builder, IREE_SV("eager")));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_safe_normalization_after_legalize,
      user_data, &for_op));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"), loom_target_pipeline_build_source_loop_fusion,
      user_data, &for_op));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_thread_loop_reblocking, user_data,
      &for_op));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_loop_pipelining, user_data, &for_op));
  // Authored unroll policies determine source expansion independently of the
  // target's control-flow representation. Cleanup exposes scalar uses of banks
  // assembled and consumed by fully unrolled loops before target lowering.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_source_loop_unrolling, user_data, &for_op));
  // Banks cross structured loops and branches independently of the target's
  // control-flow representation. Project their static slots before final
  // legalization decomposes tail-vector accesses into target-native packets.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("sroa-vector-banks")));
  loom_op_t* bank_sroa_changed_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_cleanup_target_functions, NULL,
      &bank_sroa_changed_op));
  // Source expansion can turn dynamically indexed private fragments into
  // static cells. Promote them for every control-flow representation before
  // complete legalization requires target-native memory spaces.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_post_expansion_private_storage_promotion, NULL,
      &for_op));
  if (loom_target_pipeline_sanitizer_has_checks(
          context, LOOM_SANITIZER_CHECK_ACCESS | LOOM_SANITIZER_CHECK_VALUE |
                       LOOM_SANITIZER_CHECK_OPERATION)) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("source"),
        loom_target_pipeline_build_sanitizer_assertion_selection, user_data,
        &for_op));
  }
  // Both authored and inserted checks produce ordinary scalar arithmetic.
  // Legalize those expressions along with the program they check.
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_sanitizer_assertion_materialization, user_data,
      &for_op));
  // Finish reference rewrites after source expansion exposes static lanes and
  // before CFG finalization. Source-to-low owns the final legality check.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_target_legalize(builder, IREE_SV("complete")));
  // Module legalization may mutate any target function. Normalize the full
  // target set only when it did so before function-local CFG finalization.
  loom_op_t* if_changed_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_target_pipeline_build_legalized_source_cleanup, NULL,
      &if_changed_op));
  if (control_flow_lowering == LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_run(
        builder, IREE_SV("project-loop-boundary-representations")));
    // Rewrite callable boundaries and their protected exits together before
    // function-local CFG conversion. Earlier passes see ordinary successful
    // return values and can remove calls without materializing error paths.
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("expand-raises")));
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_run(builder, IREE_SV("project-errors")));
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("source"),
        loom_target_pipeline_build_cfg_source_finalization_after_bank_sroa,
        user_data, &for_op));
    // func.exit is now ordinary CFG control. Finish only the source call graph
    // that preparation recorded, before independent callee lowering can choose
    // representations incompatible with its callers.
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_resumed_source_inlining(builder, user_data));
  }
  if (loom_target_pipeline_sanitizer_has_checks(context,
                                                LOOM_SANITIZER_CHECK_RACE)) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("source"),
        loom_target_pipeline_build_sanitizer_race_observations, user_data,
        &for_op));
  }
  if (loom_target_pipeline_source_to_low_has_memory_diagnostics(context)) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("source"),
        loom_target_pipeline_build_vector_memory_footprint, user_data,
        &for_op));
  }
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_boundary_projection(builder, user_data));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_contribute_phase(
      builder, context, LOOM_TARGET_PIPELINE_PHASE_SOURCE_TO_LOW));
  if (control_flow_lowering ==
      LOOM_TARGET_CONTROL_FLOW_LOWERING_STRUCTURED_LOW) {
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("source"),
        loom_target_pipeline_build_structured_source_finalization, user_data,
        &for_op));
  }
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("source"),
      loom_target_pipeline_build_predicate_lifetimes, NULL, &for_op));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_source_to_low(builder, context->options));
  IREE_RETURN_IF_ERROR(loom_target_pipeline_build_inline_callables(
      builder, iree_string_view_empty()));
  if (context->source_low_artifact_preparation) {
    IREE_RETURN_IF_ERROR(
        loom_target_pipeline_build_low_cleanup(builder, user_data));
    IREE_RETURN_IF_ERROR(loom_target_pipeline_build_for_target_functions(
        builder, IREE_SV("low"),
        loom_target_pipeline_build_source_low_artifact_preparation, user_data,
        &for_op));
  }
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_low_cleanup(builder, user_data));
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("low-borrow-lifetime")));
  return context->verify_source_low_output
             ? loom_target_pipeline_build_run(builder, IREE_SV("verify-low"))
             : iree_ok_status();
}

static iree_status_t loom_target_pipeline_build_prepared_low_body(
    loom_builder_t* builder, void* user_data) {
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_source_low_body(builder, user_data));
  // Prune private definitions made unreachable by authored and target-required
  // Low call inlining before target-Low function passes can mistake them for
  // artifact entries.
  IREE_RETURN_IF_ERROR(
      loom_target_pipeline_build_run(builder, IREE_SV("symbol-dce")));
  loom_op_t* for_op = NULL;
  return loom_target_pipeline_build_for_target_functions(
      builder, IREE_SV("low"), loom_target_pipeline_build_low_preparation,
      user_data, &for_op);
}

// ---------------------------------------------------------------------------
// Disabled-pass filtering.
//
// Pipeline options name passes to omit so each transformation can be measured
// on its own. Filtering runs once over the built pass IR, which covers every
// emit site including target-provider phases and called pipelines.

// One pipeline already visited by the filter.
typedef struct loom_target_pipeline_visit_t {
  // The pipeline's defining op.
  const loom_op_t* pipeline_op;
  // True when the pipeline body was empty before filtering. A later call to
  // it must stay in place, because no disabled pass reached it.
  bool was_empty;
} loom_target_pipeline_visit_t;

#define LOOM_TARGET_PIPELINE_COMBINE_PROVIDER_PREFIX "combine."

typedef struct loom_target_pipeline_disabled_passes_t {
  // Interned ids of the requested pass keys, in request order among them.
  loom_string_id_t* key_ids;
  // Request position of each pass key.
  size_t* key_slots;
  size_t count;
  // Providers named by keys of the form combine.<provider>, in request order
  // among them. Each is left out of every combine pass instead of removing a
  // pass. The bytes stay borrowed from the options.
  iree_string_view_t* providers;
  // Request position of each provider key.
  size_t* provider_slots;
  size_t provider_count;
  // Per request position: the key reached a pass run.
  bool* reached;
  // Interned id of the combine pass key.
  loom_string_id_t combine_key_id;
  // combine runs that need the provider option, in pipeline order.
  loom_op_t** combine_runs;
  size_t combine_run_count;
  size_t combine_run_capacity;
  // True when the combine run list could not grow. The build then fails
  // instead of dropping the option.
  bool combine_runs_exhausted;
  // Pipelines already filtered. Each entry is one module symbol's defining
  // op, so the module symbol count bounds the list.
  loom_target_pipeline_visit_t* visited;
  size_t visited_count;
} loom_target_pipeline_disabled_passes_t;

// True when only the region terminator remains.
static bool loom_target_pipeline_region_is_empty(const loom_region_t* region) {
  return loom_region_entry_block((loom_region_t*)region)->op_count == 1;
}

// Resolves a pipeline symbol reference to its diagnostic name.
static iree_string_view_t loom_target_pipeline_symbol_name(
    const loom_module_t* module, loom_symbol_ref_t ref) {
  if (!loom_symbol_ref_is_valid(ref) || ref.module_id != 0 ||
      ref.symbol_id >= module->symbols.count) {
    return iree_string_view_empty();
  }
  const loom_symbol_t* symbol = &module->symbols.entries[ref.symbol_id];
  if (symbol->name_id >= module->strings.count) {
    return iree_string_view_empty();
  }
  return loom_string_table_get(&module->strings, symbol->name_id);
}

// Filters one pass pipeline region. Returns true when only the terminator
// remains, so the owning control op has become a no-op.
static bool loom_target_pipeline_filter_region(
    loom_module_t* module, loom_region_t* region,
    loom_target_pipeline_disabled_passes_t* disabled);

// Filters the body of a called pipeline. Returns true when the callee is left
// empty, so the call itself is a no-op. Missing or invalid callees stay in
// place for pass verification to report.
static bool loom_target_pipeline_filter_callee(
    loom_module_t* module, loom_symbol_ref_t callee,
    loom_target_pipeline_disabled_passes_t* disabled) {
  if (!loom_symbol_ref_is_valid(callee) || callee.module_id != 0 ||
      callee.symbol_id >= module->symbols.count) {
    return false;
  }
  const loom_op_t* callee_op =
      module->symbols.entries[callee.symbol_id].defining_op;
  if (callee_op == NULL || !loom_pass_pipeline_isa(callee_op)) {
    return false;
  }
  loom_region_t* body = loom_pass_pipeline_body(callee_op);
  for (size_t i = 0; i < disabled->visited_count; ++i) {
    if (disabled->visited[i].pipeline_op == callee_op) {
      // Already filtered. A pipeline that was empty from the start keeps its
      // callers; one emptied here makes every call to it a no-op.
      return !disabled->visited[i].was_empty &&
             loom_target_pipeline_region_is_empty(body);
    }
  }
  const bool was_empty = loom_target_pipeline_region_is_empty(body);
  disabled->visited[disabled->visited_count++] = (loom_target_pipeline_visit_t){
      .pipeline_op = callee_op, .was_empty = was_empty};
  if (!was_empty) {
    loom_target_pipeline_filter_region(module, body, disabled);
  }
  return !was_empty && loom_target_pipeline_region_is_empty(body);
}

// Filters the body of a control wrapper. Returns true when the wrapper must
// stay. A body that was already empty keeps its wrapper, so disabling a pass
// never reshapes pipeline structure that the pass did not reach.
static bool loom_target_pipeline_filter_wrapper(
    loom_module_t* module, loom_region_t* body,
    loom_target_pipeline_disabled_passes_t* disabled) {
  if (loom_target_pipeline_region_is_empty(body)) {
    return true;
  }
  return !loom_target_pipeline_filter_region(module, body, disabled);
}

static bool loom_target_pipeline_filter_region(
    loom_module_t* module, loom_region_t* region,
    loom_target_pipeline_disabled_passes_t* disabled) {
  loom_block_t* block = loom_region_entry_block(region);
  loom_op_t* terminator = block->last_op;
  // A pass.if_changed runs its body when the immediately preceding sibling
  // changed the anchor. Track whether the previous sibling survived.
  bool previous_kept = false;
  for (loom_op_t* op = block->first_op; op != NULL && op != terminator;) {
    loom_op_t* next = op->next_op;
    bool keep = true;
    switch (op->kind) {
      case LOOM_OP_PASS_FOR:
        keep = loom_target_pipeline_filter_wrapper(
            module, loom_pass_for_body(op), disabled);
        break;
      case LOOM_OP_PASS_WHERE:
        keep = loom_target_pipeline_filter_wrapper(
            module, loom_pass_where_body(op), disabled);
        break;
      case LOOM_OP_PASS_REPEAT:
        keep = loom_target_pipeline_filter_wrapper(
            module, loom_pass_repeat_body(op), disabled);
        break;
      case LOOM_OP_PASS_IF_CHANGED:
        // The body runs when the immediately preceding sibling changed the
        // anchor. A removed or emptied trigger can never do that.
        keep = previous_kept &&
               loom_target_pipeline_filter_wrapper(
                   module, loom_pass_if_changed_body(op), disabled);
        break;
      case LOOM_OP_PASS_RUN: {
        const loom_string_id_t key_id = loom_pass_run_key(op);
        for (size_t i = 0; i < disabled->count; ++i) {
          if (disabled->key_ids[i] == key_id) {
            disabled->reached[disabled->key_slots[i]] = true;
            keep = false;
            break;
          }
        }
        if (keep && key_id == disabled->combine_key_id &&
            disabled->provider_count != 0) {
          if (disabled->combine_run_count == disabled->combine_run_capacity) {
            // Filtering is not on the hot path; grow from the system
            // allocator and release the list after the options are set.
            const size_t capacity =
                disabled->combine_run_capacity == 0
                    ? 8
                    : disabled->combine_run_capacity * 2;
            loom_op_t** grown = (loom_op_t**)realloc(disabled->combine_runs,
                                                     capacity * sizeof(*grown));
            if (grown == NULL) {
              disabled->combine_runs_exhausted = true;
              break;
            }
            disabled->combine_runs = grown;
            disabled->combine_run_capacity = capacity;
          }
          disabled->combine_runs[disabled->combine_run_count++] = op;
          for (size_t i = 0; i < disabled->provider_count; ++i) {
            disabled->reached[disabled->provider_slots[i]] = true;
          }
        }
        break;
      }
      case LOOM_OP_PASS_CALL:
        keep = !loom_target_pipeline_filter_callee(
            module, loom_pass_call_callee(op), disabled);
        break;
      default:
        break;
    }
    if (!keep) {
      loom_block_unlink_op(module, op);
    }
    previous_kept = keep;
    op = next;
  }
  return loom_target_pipeline_region_is_empty(region);
}

// Sorts providers by spelling and joins them with '|'.
static iree_status_t loom_target_pipeline_join_providers(
    const iree_string_view_t* providers, size_t count, iree_allocator_t allocator,
    iree_string_view_t* out_joined) {
  *out_joined = iree_string_view_empty();
  if (count == 0) {
    return iree_ok_status();
  }
  iree_string_view_t* sorted = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, count, sizeof(*sorted), (void**)&sorted));
  size_t length = 0;
  for (size_t i = 0; i < count; ++i) {
    sorted[i] = providers[i];
    size_t j = i;
    while (j > 0 && iree_string_view_compare(sorted[j - 1], sorted[j]) > 0) {
      const iree_string_view_t swap = sorted[j - 1];
      sorted[j - 1] = sorted[j];
      sorted[j] = swap;
      --j;
    }
    length += sorted[i].size + 1;
  }
  char* joined = NULL;
  iree_status_t status =
      iree_allocator_malloc(allocator, length, (void**)&joined);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, sorted);
    return status;
  }
  size_t offset = 0;
  for (size_t i = 0; i < count; ++i) {
    if (i != 0) {
      joined[offset++] = '|';
    }
    memcpy(joined + offset, sorted[i].data, sorted[i].size);
    offset += sorted[i].size;
  }
  iree_allocator_free(allocator, sorted);
  *out_joined = iree_make_string_view(joined, offset);
  return iree_ok_status();
}

// Sets the disable-providers option on every recorded combine run. The
// providers are sorted, so one key set always builds the same option value.
static iree_status_t loom_target_pipeline_set_combine_providers(
    loom_module_t* module, loom_target_pipeline_disabled_passes_t* disabled) {
  const iree_allocator_t allocator = iree_allocator_system();
  iree_string_view_t joined = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_target_pipeline_join_providers(
      disabled->providers, disabled->provider_count, allocator, &joined));
  loom_string_id_t value_id = LOOM_STRING_ID_INVALID;
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  iree_status_t status = loom_module_intern_string(module, joined, &value_id);
  if (iree_status_is_ok(status)) {
    status = loom_module_intern_string(module, IREE_SV("disable-providers"),
                                       &name_id);
  }
  for (size_t i = 0;
       iree_status_is_ok(status) && i < disabled->combine_run_count; ++i) {
    loom_op_t* run_op = disabled->combine_runs[i];
    const loom_named_attr_slice_t existing = loom_pass_run_options(run_op);
    loom_named_attr_t* entries = NULL;
    status = iree_allocator_malloc_array(
        allocator, existing.count + 1, sizeof(*entries), (void**)&entries);
    if (!iree_status_is_ok(status)) {
      break;
    }
    for (iree_host_size_t entry = 0; entry < existing.count; ++entry) {
      entries[entry] = existing.entries[entry];
    }
    entries[existing.count] =
        (loom_named_attr_t){.name_id = name_id,
                            .value = loom_attr_string(value_id)};
    loom_attribute_t attr = {0};
    status = loom_module_make_canonical_attr_dict(
        module, loom_make_named_attr_slice(entries, existing.count + 1),
        &attr);
    if (iree_status_is_ok(status)) {
      status = loom_op_set_attr(module, run_op, 1, attr);
    }
    iree_allocator_free(allocator, entries);
  }
  iree_allocator_free(allocator, (void*)joined.data);
  return status;
}

// Applies the disabled pass keys to |pipeline_op| and every pipeline it
// calls. A pass key removes its pass.run ops. A key of the form
// combine.<provider> removes no pass; it names a source-combine provider that
// every combine pass leaves out. When |validate| is set, each requested key
// must reach at least one pass.run; a key naming a pass this pipeline never
// runs fails the build instead of silently doing nothing. Callers that filter
// a secondary pipeline built from the same options pass false, because the
// entry point validates the keys once against its main pipeline.
static iree_status_t loom_target_pipeline_filter_disabled_passes(
    loom_module_t* module, const loom_op_t* pipeline_op,
    const loom_target_pipeline_options_t* options, bool validate) {
  if (options == NULL || options->disabled_pass_count == 0) {
    return iree_ok_status();
  }
  const iree_allocator_t allocator = iree_allocator_system();
  const size_t requested = options->disabled_pass_count;
  loom_target_pipeline_disabled_passes_t disabled = {0};
  iree_status_t status = iree_allocator_malloc_array(
      allocator, requested, sizeof(*disabled.key_ids),
      (void**)&disabled.key_ids);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, requested, sizeof(*disabled.key_slots),
        (void**)&disabled.key_slots);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, requested, sizeof(*disabled.providers),
        (void**)&disabled.providers);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, requested, sizeof(*disabled.provider_slots),
        (void**)&disabled.provider_slots);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, requested, sizeof(*disabled.reached),
        (void**)&disabled.reached);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, module->symbols.count, sizeof(*disabled.visited),
        (void**)&disabled.visited);
  }
  if (iree_status_is_ok(status)) {
    status = loom_module_intern_string(module, IREE_SV("combine"),
                                       &disabled.combine_key_id);
  }
  const iree_string_view_t prefix =
      IREE_SV(LOOM_TARGET_PIPELINE_COMBINE_PROVIDER_PREFIX);
  for (size_t i = 0; iree_status_is_ok(status) && i < requested; ++i) {
    const iree_string_view_t key = options->disabled_pass_keys[i];
    disabled.reached[i] = false;
    if (iree_string_view_is_empty(key)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "disabled pass key must not be empty");
      break;
    }
    if (iree_string_view_starts_with(key, prefix)) {
      const iree_string_view_t provider =
          iree_string_view_substr(key, prefix.size, key.size - prefix.size);
      if (iree_string_view_is_empty(provider)) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "disabled pass key 'combine.' names no provider");
        break;
      }
      disabled.provider_slots[disabled.provider_count] = i;
      disabled.providers[disabled.provider_count++] = provider;
      continue;
    }
    disabled.key_slots[disabled.count] = i;
    status = loom_module_intern_string(module, key,
                                       &disabled.key_ids[disabled.count++]);
  }
  if (iree_status_is_ok(status)) {
    disabled.visited[disabled.visited_count++] =
        (loom_target_pipeline_visit_t){.pipeline_op = pipeline_op};
    loom_target_pipeline_filter_region(
        module, loom_pass_pipeline_body(pipeline_op), &disabled);
    if (disabled.combine_runs_exhausted) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "could not record the combine passes");
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_target_pipeline_set_combine_providers(module, &disabled);
  }
  for (size_t i = 0; validate && iree_status_is_ok(status) && i < requested;
       ++i) {
    if (disabled.reached[i]) {
      continue;
    }
    const iree_string_view_t name = loom_target_pipeline_symbol_name(
        module, loom_pass_pipeline_symbol(pipeline_op));
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "disabled pass '%.*s' does not run in pipeline @%.*s",
        (int)options->disabled_pass_keys[i].size,
        options->disabled_pass_keys[i].data, (int)name.size, name.data);
  }
  iree_allocator_free(allocator, disabled.combine_runs);
  iree_allocator_free(allocator, disabled.visited);
  iree_allocator_free(allocator, disabled.reached);
  iree_allocator_free(allocator, disabled.provider_slots);
  iree_allocator_free(allocator, disabled.providers);
  iree_allocator_free(allocator, disabled.key_slots);
  iree_allocator_free(allocator, disabled.key_ids);
  return status;
}

// Finishes a successful build by applying disabled-pass filtering. A
// rejected request clears the output so callers never observe a partially
// filtered pipeline.
static iree_status_t loom_target_pipeline_finish_build(
    loom_module_t* module, loom_op_t** out_pipeline_op,
    const loom_target_pipeline_options_t* options) {
  const iree_status_t status = loom_target_pipeline_filter_disabled_passes(
      module, *out_pipeline_op, options, true);
  if (!iree_status_is_ok(status)) {
    *out_pipeline_op = NULL;
  }
  return status;
}

iree_status_t loom_target_pipeline_build_to_source_low(
    loom_module_t* pipeline_module, iree_string_view_t name,
    const loom_target_pipeline_options_t* options,
    const loom_target_environment_t* target_environment,
    loom_pass_environment_t pass_environment, loom_op_t** out_pipeline_op) {
  IREE_ASSERT_ARGUMENT(pipeline_module);
  IREE_ASSERT_ARGUMENT(target_environment);
  IREE_ASSERT_ARGUMENT(out_pipeline_op);
  *out_pipeline_op = NULL;

  const loom_sanitizer_options_t sanitizer_options =
      options ? options->sanitizer : (loom_sanitizer_options_t){0};
  IREE_RETURN_IF_ERROR(loom_sanitizer_options_validate(&sanitizer_options));
  const loom_target_pipeline_build_context_t context = {
      .target_environment = target_environment,
      .pass_environment = pass_environment,
      .options = options,
      .verify_source_low_output = true,
      .sanitizer_options = sanitizer_options,
  };
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_pipeline(
      pipeline_module, name, LOOM_PASS_ANCHOR_MODULE,
      loom_target_pipeline_build_source_low_body, (void*)&context,
      out_pipeline_op));
  return loom_target_pipeline_finish_build(pipeline_module, out_pipeline_op,
                                           options);
}

iree_status_t loom_target_pipeline_build_to_source_low_artifacts(
    loom_module_t* pipeline_module, iree_string_view_t name,
    const loom_target_pipeline_options_t* options,
    const loom_target_environment_t* target_environment,
    loom_pass_environment_t pass_environment, loom_op_t** out_pipeline_op) {
  IREE_ASSERT_ARGUMENT(pipeline_module);
  IREE_ASSERT_ARGUMENT(target_environment);
  IREE_ASSERT_ARGUMENT(out_pipeline_op);
  *out_pipeline_op = NULL;

  const loom_sanitizer_options_t sanitizer_options =
      options ? options->sanitizer : (loom_sanitizer_options_t){0};
  IREE_RETURN_IF_ERROR(loom_sanitizer_options_validate(&sanitizer_options));
  const loom_target_pipeline_build_context_t context = {
      .target_environment = target_environment,
      .pass_environment = pass_environment,
      .options = options,
      .source_low_artifact_preparation = true,
      .verify_source_low_output = true,
      .sanitizer_options = sanitizer_options,
  };
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_pipeline(
      pipeline_module, name, LOOM_PASS_ANCHOR_MODULE,
      loom_target_pipeline_build_source_low_body, (void*)&context,
      out_pipeline_op));
  return loom_target_pipeline_finish_build(pipeline_module, out_pipeline_op,
                                           options);
}

iree_status_t loom_target_pipeline_build_to_prepared_low(
    loom_module_t* pipeline_module, iree_string_view_t name,
    const loom_target_pipeline_options_t* options,
    const loom_target_environment_t* target_environment,
    loom_pass_environment_t pass_environment, loom_op_t** out_pipeline_op) {
  IREE_ASSERT_ARGUMENT(pipeline_module);
  IREE_ASSERT_ARGUMENT(target_environment);
  IREE_ASSERT_ARGUMENT(out_pipeline_op);
  *out_pipeline_op = NULL;

  const loom_sanitizer_options_t sanitizer_options =
      options ? options->sanitizer : (loom_sanitizer_options_t){0};
  IREE_RETURN_IF_ERROR(loom_sanitizer_options_validate(&sanitizer_options));
  const loom_target_pipeline_build_context_t context = {
      .target_environment = target_environment,
      .pass_environment = pass_environment,
      .options = options,
      .sanitizer_options = sanitizer_options,
  };
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_pipeline(
      pipeline_module, name, LOOM_PASS_ANCHOR_MODULE,
      loom_target_pipeline_build_prepared_low_body, (void*)&context,
      out_pipeline_op));
  return loom_target_pipeline_finish_build(pipeline_module, out_pipeline_op,
                                           options);
}
