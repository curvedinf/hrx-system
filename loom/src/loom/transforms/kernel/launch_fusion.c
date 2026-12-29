// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/kernel/launch_fusion.h"

#include <inttypes.h>
#include <string.h>

#include "loom/analysis/kernel_fusion_policy.h"
#include "loom/analysis/kernel_launch_graph.h"
#include "loom/analysis/symbol_facts.h"
#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/target/facts.h"
#include "loom/pass/report.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/kernel/fusion_builder.h"

#define LOOM_LAUNCH_FUSION_MAX_ROUNDS 16

static const loom_pass_statistic_field_t kLaunchFusionStatisticFields[] = {
    LOOM_LAUNCH_FUSION_STATISTICS(LOOM_PASS_STATISTIC_LAYOUT_FIELD_,
                                  loom_launch_fusion_statistics_t)};

static const loom_pass_statistic_layout_t kLaunchFusionStatisticLayout =
    LOOM_PASS_STATISTIC_LAYOUT(loom_launch_fusion_statistics_t,
                               kLaunchFusionStatisticFields);

static const loom_pass_info_t loom_launch_fusion_pass_info_storage = {
    .name = IREE_SVL("launch-fusion"),
    .description = IREE_SVL(
        "Fuse inferred adjacent kernel launches into single dispatches."),
    .kind = LOOM_PASS_MODULE,
    .statistic_layout = &kLaunchFusionStatisticLayout,
};

const loom_pass_info_t* loom_launch_fusion_pass_info(void) {
  return &loom_launch_fusion_pass_info_storage;
}

static iree_string_view_t loom_launch_fusion_join_alternatives(
    const loom_kernel_fusion_decision_t* decision,
    iree_arena_allocator_t* arena) {
  if (decision == NULL || decision->alternative_provider_count == 0) {
    return iree_string_view_empty();
  }
  iree_host_size_t length = decision->alternative_provider_count - 1;
  for (uint32_t i = 0; i < decision->alternative_provider_count; ++i) {
    length += decision->alternative_providers[i].size;
  }
  char* text = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          arena, length + 1, sizeof(*text), (void**)&text))) {
    return iree_string_view_empty();
  }
  char* cursor = text;
  for (uint32_t i = 0; i < decision->alternative_provider_count; ++i) {
    if (i != 0) {
      *cursor++ = ',';
    }
    const iree_string_view_t name = decision->alternative_providers[i];
    memcpy(cursor, name.data, name.size);
    cursor += name.size;
  }
  *cursor = '\0';
  return iree_make_string_view(text, length);
}

// Describes a body's contraction: the trip count when the loop bounds are
// constants, the two loaded parameters and whether the weight index follows
// the lane. Empty for any other body.
static iree_string_view_t loom_launch_fusion_describe_contraction(
    const loom_kernel_body_summary_t* body, iree_arena_allocator_t* arena) {
  if (!body->has_loop_contraction) {
    return iree_string_view_empty();
  }
  char count[32];
  if (body->contraction_count_known) {
    iree_snprintf(count, sizeof(count), "%" PRIu64, body->contraction_count);
  } else {
    iree_snprintf(count, sizeof(count), "unknown");
  }
  char weights[32];
  if (body->contraction_right_parameter == UINT16_MAX) {
    iree_snprintf(weights, sizeof(weights), "staged");
  } else {
    iree_snprintf(weights, sizeof(weights), "%u",
                  (unsigned)body->contraction_right_parameter);
  }
  char text[112];
  iree_snprintf(text, sizeof(text),
                "k=%s activation=%u weights=%s rows=%s%s%s", count,
                (unsigned)body->contraction_left_parameter, weights,
                body->contraction_row_varying ? "lane" : "fixed",
                body->contraction_cooperative ? " cooperative" : "",
                body->contraction_activation_lane_indexed ? " lane-strided"
                                                          : "");
  const iree_string_view_t spelled = iree_make_cstring_view(text);
  char* copy = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          arena, spelled.size + 1, sizeof(char), (void**)&copy))) {
    return iree_string_view_empty();
  }
  memcpy(copy, spelled.data, spelled.size + 1);
  return iree_make_string_view(copy, spelled.size);
}

// The spelling of a pipeline's scale: loaded, constant or both.
static const char* loom_launch_fusion_scale_name(bool loaded,
                                                 bool constant) {
  if (loaded && constant) {
    return "loaded,constant";
  }
  if (loaded) {
    return "loaded";
  }
  return constant ? "constant" : "none";
}

// Describes a body's unrolled dots; empty when it has none.
static iree_string_view_t loom_launch_fusion_describe_dots(
    const loom_kernel_body_summary_t* body, iree_arena_allocator_t* arena) {
  if (body->unrolled_dots == 0) {
    return iree_string_view_empty();
  }
  char text[160];
  iree_snprintf(text, sizeof(text),
                "unrolled=%" PRIu64 " terms=%" PRIu64 " decoded=%" PRIu64
                " scaled=%s,%s",
                (uint64_t)body->unrolled_dots,
                (uint64_t)body->unrolled_dot_terms,
                (uint64_t)body->unrolled_dot_decoded,
                body->unrolled_dot_scaled_loaded ? "loaded" : "none",
                body->unrolled_dot_scaled_constant ? "constant" : "none");
  const iree_string_view_t spelled = iree_make_cstring_view(text);
  char* copy = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          arena, spelled.size + 1, sizeof(char), (void**)&copy))) {
    return iree_string_view_empty();
  }
  memcpy(copy, spelled.data, spelled.size + 1);
  return iree_make_string_view(copy, spelled.size);
}

// Describes a body's routing; empty when it has none.
static iree_string_view_t loom_launch_fusion_describe_routing(
    const loom_kernel_body_summary_t* body, iree_arena_allocator_t* arena) {
  if (body->routing_gathers == 0 && body->routing_scatters == 0 &&
      body->selection_chains == 0 && body->routed_accumulations == 0) {
    return iree_string_view_empty();
  }
  char text[160];
  iree_snprintf(text, sizeof(text),
                "gathers=%" PRIu64 " scatters=%" PRIu64 " selections=%" PRIu64
                " updates=%" PRIu64 " accumulations=%" PRIu64,
                (uint64_t)body->routing_gathers,
                (uint64_t)body->routing_scatters,
                (uint64_t)body->selection_chains,
                (uint64_t)body->selection_updates,
                (uint64_t)body->routed_accumulations);
  const iree_string_view_t spelled = iree_make_cstring_view(text);
  char* copy = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          arena, spelled.size + 1, sizeof(char), (void**)&copy))) {
    return iree_string_view_empty();
  }
  memcpy(copy, spelled.data, spelled.size + 1);
  return iree_make_string_view(copy, spelled.size);
}

// Describes a body's quantization pipelines; empty when it has none.
static iree_string_view_t loom_launch_fusion_describe_quantization(
    const loom_kernel_body_summary_t* body, iree_arena_allocator_t* arena) {
  if (body->dequant_pipelines == 0 && body->quant_pipelines == 0) {
    return iree_string_view_empty();
  }
  char text[160];
  iree_snprintf(text, sizeof(text),
                "dequant=%" PRIu64 " scale=%s%s quant=%" PRIu64
                " scale=%s%s%s%s",
                (uint64_t)body->dequant_pipelines,
                loom_launch_fusion_scale_name(body->dequant_scale_loaded,
                                              body->dequant_scale_constant),
                body->dequant_in_loop ? " in_loop" : "",
                (uint64_t)body->quant_pipelines,
                loom_launch_fusion_scale_name(body->quant_scale_loaded,
                                              body->quant_scale_constant),
                body->quant_rounds ? " rounds" : "",
                body->quant_clamps ? " clamps" : "",
                body->quant_packs ? " packs" : "");
  const iree_string_view_t spelled = iree_make_cstring_view(text);
  char* copy = NULL;
  if (!iree_status_is_ok(iree_arena_allocate_array(
          arena, spelled.size + 1, sizeof(char), (void**)&copy))) {
    return iree_string_view_empty();
  }
  memcpy(copy, spelled.data, spelled.size + 1);
  return iree_make_string_view(copy, spelled.size);
}

static iree_status_t loom_launch_fusion_report_candidate(
    loom_pass_t* pass, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_launch_fusion_candidate_t* candidate,
    iree_string_view_t outcome,
    const loom_kernel_fusion_decision_t* decision) {
  const loom_pass_report_detail_field_t base_fields[] = {
      loom_pass_report_detail_string_field(
          IREE_SV("kind"), loom_kernel_fusion_kind_name(candidate->kind)),
      loom_pass_report_detail_string_field(
          IREE_SV("reason"), loom_kernel_fusion_reason_name(candidate->reason)),
      loom_pass_report_detail_string_field(
          IREE_SV("first_idiom"),
          loom_kernel_fusion_idiom_name(first->body.idiom)),
      loom_pass_report_detail_string_field(
          IREE_SV("second_idiom"),
          loom_kernel_fusion_idiom_name(second->body.idiom)),
      loom_pass_report_detail_string_field(
          IREE_SV("match"),
          decision != NULL
              ? loom_kernel_fusion_match_name(decision->match)
              : IREE_SV("none")),
      loom_pass_report_detail_string_field(
          IREE_SV("provider"),
          decision != NULL && decision->provider != NULL
              ? decision->provider->name
              : iree_string_view_empty()),
      loom_pass_report_detail_uint64_field(
          IREE_SV("alternative_provider_count"),
          decision != NULL ? decision->alternative_provider_count : 0),
      loom_pass_report_detail_string_field(
          IREE_SV("alternative_providers"),
          loom_launch_fusion_join_alternatives(decision, pass->arena)),
      loom_pass_report_detail_string_field(
          IREE_SV("first_contraction"),
          loom_launch_fusion_describe_contraction(&first->body, pass->arena)),
      loom_pass_report_detail_string_field(
          IREE_SV("second_contraction"),
          loom_launch_fusion_describe_contraction(&second->body, pass->arena)),
      loom_pass_report_detail_string_field(
          IREE_SV("shared_projection"),
          candidate->shared_projection ? IREE_SV("true") : IREE_SV("false")),
      loom_pass_report_detail_string_field(IREE_SV("outcome"), outcome),
  };
  // The quantization pipelines follow the outcome, and only when either body
  // has one, so that every other row reads as it did.
  loom_pass_report_detail_field_t fields[IREE_ARRAYSIZE(base_fields) + 6];
  memcpy(fields, base_fields, sizeof(base_fields));
  size_t field_count = IREE_ARRAYSIZE(base_fields);
  const iree_string_view_t described[2][3] = {
      {loom_launch_fusion_describe_quantization(&first->body, pass->arena),
       loom_launch_fusion_describe_routing(&first->body, pass->arena),
       loom_launch_fusion_describe_dots(&first->body, pass->arena)},
      {loom_launch_fusion_describe_quantization(&second->body, pass->arena),
       loom_launch_fusion_describe_routing(&second->body, pass->arena),
       loom_launch_fusion_describe_dots(&second->body, pass->arena)},
  };
  static const char* const names[2][3] = {
      {"first_quantization", "first_routing", "first_dots"},
      {"second_quantization", "second_routing", "second_dots"},
  };
  for (int kind = 0; kind < 3; ++kind) {
    if (described[0][kind].size != 0 || described[1][kind].size != 0) {
      for (int side = 0; side < 2; ++side) {
        fields[field_count++] = loom_pass_report_detail_string_field(
            iree_make_cstring_view(names[side][kind]), described[side][kind]);
      }
    }
  }
  return loom_pass_report_append_detail(pass, IREE_SV("launch-fusion"), fields,
                                        field_count);
}

static iree_status_t loom_launch_fusion_reserve_symbol(
    loom_module_t* module, const loom_symbol_ref_t* first_ref,
    const loom_symbol_ref_t* second_ref, uint32_t* next_name,
    loom_symbol_ref_t* out_symbol) {
  *out_symbol = loom_symbol_ref_null();
  char text[64];
  while (true) {
    iree_snprintf(text, sizeof(text), "__launch_fusion_%u", (*next_name)++);
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module, iree_make_cstring_view(text), &name_id));
    if (loom_module_find_symbol(module, name_id) != LOOM_SYMBOL_ID_INVALID) {
      continue;
    }
    loom_symbol_id_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_add_symbol(module, name_id, &symbol_id));
    const loom_symbol_ref_t candidate = {
        .module_id = 0,
        .symbol_id = symbol_id,
    };
    if ((loom_symbol_ref_is_valid(*first_ref) &&
         first_ref->symbol_id == candidate.symbol_id) ||
        (loom_symbol_ref_is_valid(*second_ref) &&
         second_ref->symbol_id == candidate.symbol_id)) {
      continue;
    }
    *out_symbol = candidate;
    return iree_ok_status();
  }
}

static iree_status_t loom_launch_fusion_replace_launches(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second, loom_symbol_ref_t fused_ref,
    const uint16_t* used_argument_indices, uint16_t used_argument_count) {
  const uint16_t first_count = first->arguments.count;
  loom_value_id_t* arguments = NULL;
  if (used_argument_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, used_argument_count, sizeof(*arguments),
        (void**)&arguments));
    for (uint16_t i = 0; i < used_argument_count; ++i) {
      const uint16_t index = used_argument_indices[i];
      IREE_ASSERT_LT(index, first_count + second->arguments.count);
      arguments[i] = index < first_count
                         ? first->arguments.values[index]
                         : second->arguments.values[index - first_count];
    }
  }
  loom_builder_t* builder = &rewriter->builder;
  // The window proves that the first launch may move to the second.
  loom_builder_set_before(builder, second->launch_op);
  loom_op_t* new_launch = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_launch_build(
      builder, fused_ref, /*workloads=*/NULL, /*workloads_count=*/0, arguments,
      used_argument_count, first->launch_op->location, &new_launch));
  return iree_ok_status();
}

static iree_status_t loom_launch_fusion_fuse_candidate(
    loom_pass_t* pass, loom_module_t* module, loom_rewriter_t* rewriter,
    const loom_kernel_launch_graph_t* graph,
    const loom_kernel_launch_fusion_candidate_t* candidate, uint32_t* next_name,
    bool* out_fused) {
  *out_fused = false;
  const loom_kernel_launch_site_t* first =
      &graph->sites[candidate->first_site_ordinal];
  const loom_kernel_launch_site_t* second =
      &graph->sites[candidate->second_site_ordinal];
  loom_symbol_ref_t fused_ref = loom_symbol_ref_null();
  IREE_RETURN_IF_ERROR(loom_launch_fusion_reserve_symbol(
      module, &first->callee, &second->callee, next_name, &fused_ref));
  bool elide_stores = candidate->forward_count != 0;
  for (uint16_t i = 0; i < candidate->forward_count; ++i) {
    elide_stores &= loom_kernel_launch_forward_is_private(
        module, first, second, &candidate->forward[i]);
  }
  const uint16_t first_count = first->arguments.count;
  const uint16_t total_count = first_count + second->arguments.count;
  const uint16_t* used_argument_indices = NULL;
  uint16_t used_argument_count = 0;
  const loom_kernel_fusion_local_intermediate_t local_intermediate = {
      .bytes = candidate->intermediate_bytes,
      .alignment = candidate->intermediate_alignment,
      .producer_argument = candidate->producer_write_argument,
      .consumer_argument = candidate->consumer_read_argument,
  };
  const loom_kernel_fusion_options_t options = {
      .kind = candidate->kind,
      .exchange = candidate->exchange,
      .bindings = candidate->forward,
      .binding_count = candidate->forward_count,
      .shared_loads = candidate->shared_load,
      .shared_load_count = candidate->shared_load_count,
      .elide_stores = elide_stores,
      .local_intermediate =
          candidate->local_intermediate ? &local_intermediate : NULL,
  };
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_build(
      module, first, second, &options, fused_ref,
      /*prune_unused_arguments=*/true, &used_argument_indices,
      &used_argument_count, pass->arena));
  loom_value_id_t* unused_values = NULL;
  uint16_t unused_count = 0;
  if (used_argument_count < total_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, total_count - used_argument_count,
        sizeof(*unused_values), (void**)&unused_values));
    uint16_t used_index = 0;
    for (uint16_t i = 0; i < total_count; ++i) {
      if (used_index < used_argument_count &&
          used_argument_indices[used_index] == i) {
        ++used_index;
        continue;
      }
      unused_values[unused_count++] =
          i < first_count ? first->arguments.values[i]
                          : second->arguments.values[i - first_count];
    }
  }
  IREE_RETURN_IF_ERROR(loom_launch_fusion_replace_launches(
      pass, rewriter, first, second, fused_ref, used_argument_indices,
      used_argument_count));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, first->launch_op));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, second->launch_op));
  IREE_RETURN_IF_ERROR(loom_kernel_fusion_erase_dead_intermediates(
      rewriter, unused_values, unused_count));
  *out_fused = true;
  return iree_ok_status();
}

// One round of pair fusion over the module as it stands.
static iree_status_t loom_launch_fusion_run_round(
    loom_pass_t* pass, loom_module_t* module, bool first_round,
    uint32_t* next_name, bool* out_changed) {
  *out_changed = false;
  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, module, loom_pass_value_fact_scope_module(), &facts));
  loom_kernel_launch_graph_t graph = {0};
  IREE_RETURN_IF_ERROR(
      loom_kernel_launch_graph_build(module, facts, pass->arena, &graph));
  loom_launch_fusion_statistics_t* statistics =
      loom_launch_fusion_statistics(pass);
  // Later rounds visit fused kernels beside what earlier rounds left alone.
  if (first_round) {
    statistics->sites_visited += (int64_t)graph.site_count;
  }

  loom_kernel_fusion_edge_t* edges = NULL;
  loom_kernel_fusion_decision_t* decisions = NULL;
  if (graph.candidate_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, graph.candidate_count, sizeof(*edges), (void**)&edges));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, graph.candidate_count, sizeof(*decisions),
        (void**)&decisions));
    memset(decisions, 0, graph.candidate_count * sizeof(*decisions));
  }
  loom_symbol_fact_table_t symbols;
  loom_symbol_fact_table_initialize(&symbols, pass->arena);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  bool changed = false;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < graph.candidate_count && iree_status_is_ok(status); ++i) {
    loom_kernel_launch_fusion_candidate_t* candidate = &graph.candidates[i];
    edges[i] = (loom_kernel_fusion_edge_t){
        .first_site = candidate->first_site_ordinal,
        .second_site = candidate->second_site_ordinal};
    if (candidate->legal) {
      loom_kernel_fusion_decision_t decision;
      const loom_target_facts_t* target_facts = NULL;
      const loom_symbol_ref_t target = loom_kernel_def_target(
          graph.sites[candidate->first_site_ordinal].kernel_def_op);
      if (loom_symbol_ref_is_valid(target)) {
        const loom_symbol_facts_base_t* base = NULL;
        status =
            loom_symbol_fact_table_lookup_ref(&symbols, module, target, &base);
        if (!iree_status_is_ok(status)) {
          break;
        }
        const loom_target_symbol_facts_t* sf =
            loom_target_symbol_facts_cast(base);
        if (sf) {
          target_facts = sf->projection;
        }
      }
      status = loom_kernel_fusion_evaluate(
          target_facts, &graph.sites[candidate->first_site_ordinal],
          &graph.sites[candidate->second_site_ordinal], candidate, &decision);
      if (!iree_status_is_ok(status)) {
        break;
      }
      edges[i].expected_savings_ns = decision.expected_savings_ns;
      decisions[i] = decision;
    }
  }
  if (iree_status_is_ok(status)) {
    loom_kernel_fusion_plan_pairs(edges, graph.candidate_count);
  }
  for (iree_host_size_t i = 0;
       i < graph.candidate_count && iree_status_is_ok(status); ++i) {
    loom_kernel_launch_fusion_candidate_t* candidate = &graph.candidates[i];
    ++statistics->candidates_considered;
    if (!candidate->legal) {
      ++statistics->rejected;
      status = loom_launch_fusion_report_candidate(
          pass, &graph.sites[candidate->first_site_ordinal],
          &graph.sites[candidate->second_site_ordinal], candidate,
          IREE_SV("rejected"), NULL);
      continue;
    }
    const uint32_t first_ordinal = candidate->first_site_ordinal;
    const uint32_t second_ordinal = candidate->second_site_ordinal;
    if (!edges[i].selected) {
      candidate->reason = LOOM_KERNEL_LAUNCH_FUSION_REASON_OVERLAP;
      ++statistics->rejected;
      status = loom_launch_fusion_report_candidate(
          pass, &graph.sites[candidate->first_site_ordinal],
          &graph.sites[candidate->second_site_ordinal], candidate,
          IREE_SV("skipped"), &decisions[i]);
      continue;
    }
    const loom_kernel_launch_site_t* first = &graph.sites[first_ordinal];
    const loom_kernel_launch_site_t* second = &graph.sites[second_ordinal];
    if (iree_any_bit_set(first->launch_op->flags, LOOM_OP_FLAG_DEAD) ||
        iree_any_bit_set(second->launch_op->flags, LOOM_OP_FLAG_DEAD)) {
      ++statistics->rejected;
      status = loom_launch_fusion_report_candidate(
          pass, first, second, candidate, IREE_SV("skipped"), &decisions[i]);
      continue;
    }
    bool fused = false;
    status = loom_launch_fusion_fuse_candidate(pass, module, &rewriter, &graph,
                                               candidate, next_name, &fused);
    if (!iree_status_is_ok(status) || !fused) {
      ++statistics->rejected;
      if (iree_status_is_ok(status)) {
        status = loom_launch_fusion_report_candidate(
            pass, first, second, candidate, IREE_SV("rejected"),
            &decisions[i]);
      }
      continue;
    }
    status = loom_launch_fusion_report_candidate(
        pass, first, second, candidate, IREE_SV("fused"), &decisions[i]);
    if (!iree_status_is_ok(status)) {
      break;
    }
    changed = true;
    if (candidate->kind == LOOM_KERNEL_LAUNCH_FUSION_VERTICAL) {
      ++statistics->vertical_fused;
    } else {
      ++statistics->horizontal_fused;
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  if (iree_status_is_ok(status) && changed) {
    // The next round must analyze the fused kernels beside the rest.
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
  }
  *out_changed = changed;
  return status;
}

iree_status_t loom_launch_fusion_run(loom_pass_t* pass, loom_module_t* module) {
  IREE_ASSERT_ARGUMENT(pass);
  IREE_ASSERT_ARGUMENT(module);
  // Pairwise fusion composes: a fused kernel is a kernel a later round can
  // pair with a neighbour, so three or more operations fuse through rounds
  // until a round fuses nothing. Each round that fuses removes a launch, so
  // the rounds end; the bound only keeps a pathological module bounded.
  uint32_t next_name = 0;
  bool changed = false;
  iree_status_t status = iree_ok_status();
  for (uint32_t round = 0;
       round < LOOM_LAUNCH_FUSION_MAX_ROUNDS && iree_status_is_ok(status);
       ++round) {
    bool fused_any = false;
    status = loom_launch_fusion_run_round(pass, module, round == 0,
                                          &next_name, &fused_any);
    if (!iree_status_is_ok(status) || !fused_any) {
      break;
    }
    changed = true;
  }
  if (iree_status_is_ok(status) && changed) {
    loom_pass_mark_changed(pass);
  }
  return status;
}
