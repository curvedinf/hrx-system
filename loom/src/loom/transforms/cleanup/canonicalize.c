// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/cleanup/canonicalize.h"

#include "loom/pass/options.h"
#include "loom/pass/pipeline.h"
#include "loom/pass/registry.h"
#include "loom/pass/value_facts.h"
#include "loom/transforms/cleanup/canonicalizer.h"
#include "loom/transforms/cleanup/integer_division.h"
#include "loom/transforms/cleanup/pass_environment.h"

static const loom_pass_option_def_t kCanonicalizeOptions[] = {
    {IREE_SVL("max-iterations"),
     IREE_SVL("Maximum number of worklist iterations.")},
};

// The combine pass shares the iteration budget and adds provider selection.
static const loom_pass_option_def_t kCombineOptions[] = {
    {IREE_SVL("disable-providers"),
     IREE_SVL("'|'-separated source-combine providers to leave out, for "
              "example view|vector.")},
    {IREE_SVL("max-iterations"),
     IREE_SVL("Maximum number of worklist iterations.")},
};

#define LOOM_CANONICALIZE_STATISTICS(V, statistics_type)                       \
  V(statistics_type, ops_modified, "ops-modified",                             \
    "Number of ops simplified or combined.")                                   \
  V(statistics_type, type_propagation_conflicts, "type-propagation-conflicts", \
    "Number of type propagation candidate closures rejected as "               \
    "inconsistent.")                                                           \
  V(statistics_type, type_propagation_rejection_cache_hits,                    \
    "type-propagation-rejection-cache-hits",                                   \
    "Number of repeated rejected type candidates skipped within an "           \
    "iteration.")

LOOM_PASS_STATISTICS_DEFINE(loom_canonicalize_statistics,
                            loom_canonicalize_statistics_t,
                            LOOM_CANONICALIZE_STATISTICS)

static const loom_pass_info_t loom_canonicalize_pass_info_storage = {
    .name = IREE_SVL("canonicalize"),
    .description =
        IREE_SVL("Apply universal simplifications at any pipeline stage."),
    .kind = LOOM_PASS_FUNCTION,
    .option_defs = kCanonicalizeOptions,
    .option_count = IREE_ARRAYSIZE(kCanonicalizeOptions),
    .statistic_layout = &loom_canonicalize_statistics_layout,
};

static const loom_pass_info_t loom_combine_pass_info_storage = {
    .name = IREE_SVL("combine"),
    .description =
        IREE_SVL("Combine source operations before target legalization."),
    .kind = LOOM_PASS_FUNCTION,
    .option_defs = kCombineOptions,
    .option_count = IREE_ARRAYSIZE(kCombineOptions),
    .statistic_layout = &loom_canonicalize_statistics_layout,
};

const loom_pass_info_t* loom_canonicalize_pass_info(void) {
  return &loom_canonicalize_pass_info_storage;
}

const loom_pass_info_t* loom_combine_pass_info(void) {
  return &loom_combine_pass_info_storage;
}

typedef struct loom_canonicalize_pass_options_t {
  // Maximum worklist iterations. Zero selects the shared driver's default.
  uint32_t max_iterations;
} loom_canonicalize_pass_options_t;

typedef iree_status_t (*loom_canonicalizer_post_run_fn_t)(
    loom_module_t* module, loom_func_like_t function,
    const loom_value_fact_table_t* facts, iree_arena_allocator_t* arena,
    loom_canonicalizer_result_t* result, bool* out_changed);

static iree_status_t loom_canonicalize_parse_option(void* user_data,
                                                    iree_string_view_t name,
                                                    iree_string_view_t value) {
  loom_pass_t* pass = (loom_pass_t*)user_data;
  loom_canonicalize_pass_options_t* options =
      (loom_canonicalize_pass_options_t*)pass->state;
  if (iree_string_view_equal(name, IREE_SV("max-iterations"))) {
    if (options->max_iterations != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "duplicate option 'max-iterations' for pass '%.*s'",
          (int)pass->info->name.size, pass->info->name.data);
    }
    IREE_RETURN_IF_ERROR(loom_pass_option_parse_uint32(
        pass->info->name, name, value, &options->max_iterations));
    if (options->max_iterations == 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "pass '%.*s' option 'max-iterations' must be greater than 0",
          (int)pass->info->name.size, pass->info->name.data);
    }
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown option '%.*s' for pass '%.*s'",
                          (int)name.size, name.data, (int)pass->info->name.size,
                          pass->info->name.data);
}

iree_status_t loom_canonicalizer_pass_create(
    loom_pass_t* pass, iree_string_view_t options_string) {
  loom_canonicalize_pass_options_t* options = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(pass->instance_arena,
                                           sizeof(*options), (void**)&options));
  *options = (loom_canonicalize_pass_options_t){0};
  pass->state = options;
  if (pass->decoded_options) {
    // Both pass schemas contain only max-iterations. Option decoding validates
    // it and supplies zero for the absent option, selecting the default.
    options->max_iterations = pass->decoded_options->options[0].uint32_value;
    return iree_ok_status();
  }
  return loom_pass_options_parse(pass->info->name, options_string,
                                 (loom_pass_option_parse_callback_t){
                                     .fn = loom_canonicalize_parse_option,
                                     .user_data = pass,
                                 });
}

// State of one combine pass. The canonicalizer driver reads the iteration
// budget through the leading member.
typedef struct loom_combine_pass_options_t {
  // Iteration budget shared with the canonicalizer driver.
  loom_canonicalize_pass_options_t canonicalize;
  // Providers to leave out, as authored.
  iree_string_view_t disabled_providers;
  // Registry composed without |disabled_providers|, when any was named.
  loom_rewrite_pattern_registry_storage_t filtered;
  // Registry the pass applies. It points at |filtered| when a provider was
  // left out and at the composed source-combine registry otherwise.
  const loom_rewrite_pattern_registry_t* source_combine;
} loom_combine_pass_options_t;

// Calls |visit| for every '|'-separated name in |names| and returns true at
// the first name |visit| rejects (returns false for).
static bool loom_combine_any_name(
    iree_string_view_t names, bool (*visit)(void* user_data, iree_string_view_t),
    void* user_data) {
  iree_string_view_t rest = names;
  while (!iree_string_view_is_empty(rest)) {
    const iree_host_size_t separator =
        iree_string_view_find_char(rest, '|', 0);
    const iree_string_view_t name =
        separator == IREE_STRING_VIEW_NPOS
            ? rest
            : iree_string_view_substr(rest, 0, separator);
    if (!visit(user_data, name)) {
      return true;
    }
    rest = separator == IREE_STRING_VIEW_NPOS
               ? iree_string_view_empty()
               : iree_string_view_substr(rest, separator + 1,
                                         rest.size - separator - 1);
  }
  return false;
}

static bool loom_combine_name_is_provider(void* user_data,
                                          iree_string_view_t name) {
  loom_rewrite_pattern_provider_list_t* providers = user_data;
  for (iree_host_size_t i = 0; i < providers->count; ++i) {
    if (iree_string_view_equal(name, providers->values[i]->name)) {
      return true;
    }
  }
  return false;
}

// True when |name| is one of the '|'-separated names in |names|.
static bool loom_combine_is_named(iree_string_view_t names,
                                  iree_string_view_t name) {
  iree_string_view_t rest = names;
  while (!iree_string_view_is_empty(rest)) {
    const iree_host_size_t separator =
        iree_string_view_find_char(rest, '|', 0);
    const iree_string_view_t current =
        separator == IREE_STRING_VIEW_NPOS
            ? rest
            : iree_string_view_substr(rest, 0, separator);
    if (iree_string_view_equal(current, name)) {
      return true;
    }
    rest = separator == IREE_STRING_VIEW_NPOS
               ? iree_string_view_empty()
               : iree_string_view_substr(rest, separator + 1,
                                         rest.size - separator - 1);
  }
  return false;
}

// Composes the source-combine registry without the disabled providers. A name
// that matches no provider fails the pass, so a misspelling cannot silently
// keep the provider it meant to leave out.
static iree_status_t loom_combine_select_providers(loom_pass_t* pass) {
  loom_combine_pass_options_t* options = pass->state;
  loom_rewrite_pattern_provider_list_t providers =
      loom_cleanup_pass_source_combine_providers(pass);
  options->source_combine = loom_cleanup_pass_source_combine_registry(pass);
  if (iree_string_view_is_empty(options->disabled_providers)) {
    return iree_ok_status();
  }
  if (loom_combine_any_name(options->disabled_providers,
                            loom_combine_name_is_provider, &providers)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "unknown source-combine provider in '%.*s' for pass 'combine'",
        (int)options->disabled_providers.size,
        options->disabled_providers.data);
  }
  const loom_rewrite_pattern_provider_t** kept = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->instance_arena, providers.count, sizeof(*kept), (void**)&kept));
  iree_host_size_t kept_count = 0;
  for (iree_host_size_t i = 0; i < providers.count; ++i) {
    if (loom_combine_is_named(options->disabled_providers,
                              providers.values[i]->name)) {
      continue;
    }
    kept[kept_count++] = providers.values[i];
  }
  IREE_RETURN_IF_ERROR(loom_rewrite_pattern_registry_storage_initialize(
      loom_rewrite_pattern_provider_list_make(kept, kept_count),
      iree_arena_allocator(pass->instance_arena), &options->filtered));
  options->source_combine =
      loom_rewrite_pattern_registry_storage_registry(&options->filtered);
  return iree_ok_status();
}

static iree_status_t loom_combine_parse_option(void* user_data,
                                               iree_string_view_t name,
                                               iree_string_view_t value) {
  loom_pass_t* pass = (loom_pass_t*)user_data;
  loom_combine_pass_options_t* options = pass->state;
  if (iree_string_view_equal(name, IREE_SV("disable-providers"))) {
    if (!iree_string_view_is_empty(options->disabled_providers)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "pass 'combine' option 'disable-providers' was given twice");
    }
    options->disabled_providers = value;
    return iree_ok_status();
  }
  if (iree_string_view_equal(name, IREE_SV("max-iterations"))) {
    // Zero is rejected below, so a nonzero budget means the option was set.
    if (options->canonicalize.max_iterations != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "duplicate option 'max-iterations' for pass 'combine'");
    }
    IREE_RETURN_IF_ERROR(loom_pass_option_parse_uint32(
        IREE_SV("combine"), name, value,
        &options->canonicalize.max_iterations));
    if (options->canonicalize.max_iterations == 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "pass 'combine' option 'max-iterations' must be greater than 0");
    }
    return iree_ok_status();
  }
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "unknown option '%.*s' for pass 'combine'", (int)name.size, name.data);
}

iree_status_t loom_combine_pass_create(loom_pass_t* pass,
                                       iree_string_view_t options_string) {
  loom_combine_pass_options_t* options = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      pass->instance_arena, sizeof(*options), (void**)&options));
  *options = (loom_combine_pass_options_t){0};
  pass->state = options;
  if (pass->decoded_options) {
    for (uint16_t i = 0; i < pass->decoded_options->option_count; ++i) {
      const loom_pass_decoded_option_t* option =
          &pass->decoded_options->options[i];
      if (!option->present) {
        continue;
      }
      if (option->schema->kind == LOOM_PASS_OPTION_SCHEMA_UINT32) {
        options->canonicalize.max_iterations = option->uint32_value;
      } else if (option->schema->kind == LOOM_PASS_OPTION_SCHEMA_STRING) {
        options->disabled_providers = option->string_value;
      }
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_pass_options_parse(
        pass->info->name, options_string,
        (loom_pass_option_parse_callback_t){
            .fn = loom_combine_parse_option, .user_data = pass}));
  }
  return loom_combine_select_providers(pass);
}

static iree_status_t loom_canonicalizer_run_pass(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    const loom_cleanup_pass_capability_t* cleanup_capability,
    loom_canonicalizer_pattern_registries_t patterns,
    bool preserve_cse_fact_identities,
    loom_canonicalizer_post_run_fn_t post_run) {
  loom_canonicalizer_options_t run_options = {
      .patterns = patterns,
      .preserve_cse_fact_identities = preserve_cse_fact_identities,
  };
  if (pass->state) {
    run_options.max_iterations =
        ((const loom_canonicalize_pass_options_t*)pass->state)->max_iterations;
  }
  loom_cleanup_canonicalizer_context_t context = {0};
  IREE_RETURN_IF_ERROR(
      loom_cleanup_pass_capability_resolve_canonicalizer_context(
          cleanup_capability, pass, module, function, &context));
  run_options.target_facts = context.target_facts;
  run_options.math_policy = context.math_policy;
  const loom_cleanup_pattern_registry_t* pattern_registry =
      loom_cleanup_pass_capability_pattern_registry(cleanup_capability);

  loom_canonicalizer_t canonicalizer;
  IREE_RETURN_IF_ERROR(loom_canonicalizer_initialize(
      module, pass->arena, pass->value_facts,
      pattern_registry ? pattern_registry->special_value_policy : NULL,
      pattern_registry ? pattern_registry->fact_refinement_policy : NULL,
      &canonicalizer));

  loom_canonicalizer_result_t result;
  iree_status_t status = loom_canonicalizer_run_function(
      &canonicalizer, function, &run_options, &result);
  if (iree_status_is_ok(status) && post_run) {
    bool post_run_changed = false;
    status = post_run(module, function,
                      loom_canonicalizer_fact_table(&canonicalizer),
                      pass->arena, &result, &post_run_changed);
    if (!iree_status_is_ok(status) || post_run_changed) {
      loom_pass_value_fact_owner_invalidate(pass->value_facts);
    }
  }
  if (iree_status_is_ok(status)) {
    if (result.changed) {
      loom_pass_mark_changed(pass);
    }
    loom_canonicalize_statistics_t* statistics =
        loom_canonicalize_statistics(pass);
    statistics->ops_modified += result.ops_modified;
    statistics->type_propagation_conflicts += result.type_propagation_conflicts;
    statistics->type_propagation_rejection_cache_hits +=
        result.type_propagation_rejection_cache_hits;
  }
  loom_canonicalizer_deinitialize(&canonicalizer);
  if (context.target_facts &&
      !(context.flags & LOOM_CLEANUP_CONTEXT_PERSISTENT_TARGET_FACTS)) {
    // An unrefined source invocation can own the target facts itself. No
    // workspace may outlive those inputs, even when the pass changed no IR.
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
  }
  if (iree_status_is_ok(status)) {
    // The driver publishes pending facts before detaching its scratch state.
    // Post-run edits above explicitly invalidate the workspace when necessary.
    pass->preserved_analyses |= LOOM_PASS_ANALYSIS_VALUE_FACTS;
  }
  return status;
}

static iree_status_t loom_combine_integer_division(
    loom_module_t* module, loom_func_like_t function,
    const loom_value_fact_table_t* facts, iree_arena_allocator_t* arena,
    loom_canonicalizer_result_t* result, bool* out_changed) {
  *out_changed = false;
  loom_integer_division_combine_result_t combine_result;
  IREE_RETURN_IF_ERROR(loom_integer_division_combine(module, function, facts,
                                                     arena, &combine_result));
  if (combine_result.combined_operation_count != 0) {
    *out_changed = true;
    result->changed = true;
    result->boundary_maybe_changed = true;
    result->ops_modified += combine_result.retired_operation_count;
  }
  return iree_ok_status();
}

iree_status_t loom_canonicalize_run(loom_pass_t* pass, loom_module_t* module,
                                    loom_func_like_t function) {
  const loom_cleanup_pass_capability_t* cleanup_capability =
      loom_cleanup_pass_capability_from_pass(pass);
  const loom_cleanup_pattern_registry_t* registry =
      loom_cleanup_pass_capability_pattern_registry(cleanup_capability);
  const loom_canonicalizer_pattern_registries_t patterns =
      loom_canonicalizer_pattern_registries_from_cleanup_registry(registry);
  return loom_canonicalizer_run_pass(pass, module, function, cleanup_capability,
                                     patterns,
                                     /*preserve_cse_fact_identities=*/false,
                                     /*post_run=*/NULL);
}

iree_status_t loom_combine_run(loom_pass_t* pass, loom_module_t* module,
                               loom_func_like_t function) {
  const loom_cleanup_pass_capability_t* cleanup_capability =
      loom_cleanup_pass_capability_from_pass(pass);
  const loom_cleanup_pattern_registry_t* registry =
      loom_cleanup_pass_capability_pattern_registry(cleanup_capability);
  IREE_ASSERT(registry != NULL);
  IREE_ASSERT(registry->source_combine != NULL);
  const loom_rewrite_pattern_registry_t* source_combine =
      registry->source_combine;
  if (pass->state) {
    // The create step selected this pass's providers.
    source_combine =
        ((const loom_combine_pass_options_t*)pass->state)->source_combine;
  }
  IREE_ASSERT(source_combine != NULL);
  loom_canonicalizer_pattern_registries_t patterns =
      loom_canonicalizer_pattern_registries_from_cleanup_registry(registry);
  patterns.post_canonicalization = source_combine;
  return loom_canonicalizer_run_pass(
      pass, module, function, cleanup_capability, patterns,
      /*preserve_cse_fact_identities=*/true, loom_combine_integer_division);
}
