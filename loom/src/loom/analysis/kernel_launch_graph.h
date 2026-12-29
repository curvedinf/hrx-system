// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Inferred launch-level dependency and fusion-candidate graph.
//
// The graph inspects existing source IR without requiring annotations. Each
// kernel.launch site is paired with its defining kernel body when the body is
// present in the same module, summarized from kernel body structure, buffer
// access roots, workgroup/workitem mapping, and synchronization/effect use.
// Adjacent launch pairs are classified as vertical producer-consumer or
// horizontal same-geometry candidates with conservative legality checks.

#ifndef LOOM_ANALYSIS_KERNEL_LAUNCH_GRAPH_H_
#define LOOM_ANALYSIS_KERNEL_LAUNCH_GRAPH_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/ir.h"
#include "loom/ops/op_defs.h"
#include "loom/target/types.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Canonical body-idiom class inferred from operation structure (no names).
typedef enum loom_kernel_body_idiom_e {
  LOOM_KERNEL_BODY_IDIOM_UNKNOWN = 0,
  LOOM_KERNEL_BODY_IDIOM_ROW_ELEMENTWISE = 1,
  LOOM_KERNEL_BODY_IDIOM_ROW_REDUCTION = 2,
  LOOM_KERNEL_BODY_IDIOM_TILED_MATRIX = 3,
  LOOM_KERNEL_BODY_IDIOM_DOT,
  LOOM_KERNEL_BODY_IDIOM_PACKED_DOT,
  LOOM_KERNEL_BODY_IDIOM_REDUCTION_RSQRT,
  LOOM_KERNEL_BODY_IDIOM_EXP_REDUCTION,
  LOOM_KERNEL_BODY_IDIOM_SCAN,
  LOOM_KERNEL_BODY_IDIOM_GATHER,
  LOOM_KERNEL_BODY_IDIOM_SCATTER,
  LOOM_KERNEL_BODY_IDIOM_ACTIVATION,
  LOOM_KERNEL_BODY_IDIOM_ACTIVATION_RESIDUAL,
  LOOM_KERNEL_BODY_IDIOM_NORMALIZATION,
  LOOM_KERNEL_BODY_IDIOM_QUANTIZED_CONTRACTION,
  LOOM_KERNEL_BODY_IDIOM_RECURRENT,
  LOOM_KERNEL_BODY_IDIOM_COLLECTIVE,
  // A loop carries a value forward by adding products of two loaded
  // sequences to it and stores the result: a per-row dot product when one
  // sequence's index also follows the lane.
  LOOM_KERNEL_BODY_IDIOM_LOOP_CONTRACTION,
  // A body with no contraction that decodes loaded quantized values to float
  // for its stores, and one that scales, rounds and narrows float values
  // into packed integers for its stores.
  LOOM_KERNEL_BODY_IDIOM_DEQUANTIZATION,
  LOOM_KERNEL_BODY_IDIOM_QUANTIZATION,
  // A body that gathers or scatters at indices a load or a selection
  // produced, or accumulates a gathered row by a loaded weight, and one
  // whose only structure is a running selection over loaded candidates.
  LOOM_KERNEL_BODY_IDIOM_ROUTING,
  LOOM_KERNEL_BODY_IDIOM_TOP_K,
} loom_kernel_body_idiom_t;

// Dense scalar addressing patterns with a known work-item correspondence.
typedef enum loom_kernel_lane_index_e {
  LOOM_KERNEL_LANE_INDEX_UNKNOWN,
  LOOM_KERNEL_LANE_INDEX_ZERO,
  LOOM_KERNEL_LANE_INDEX_LOCAL_X,
  LOOM_KERNEL_LANE_INDEX_GLOBAL_X,
} loom_kernel_lane_index_t;

// Lane permutation applied to a local-x access index. Both kinds permute
// the lane range once the classification checks the constant against the
// launch width: a reversal is (width - 1) - lane, and an xor with a constant
// below a power-of-two width is a bijection.
typedef enum loom_kernel_lane_permute_e {
  LOOM_KERNEL_LANE_PERMUTE_NONE = 0,
  LOOM_KERNEL_LANE_PERMUTE_REVERSE,
  LOOM_KERNEL_LANE_PERMUTE_XOR,
  // The index is a function of the local-x lane alone and of non-negative
  // constants, and is provably below |permute_offset| for every lane. Any
  // such index is a gather from another lane of the same workgroup; it need
  // not be a permutation.
  LOOM_KERNEL_LANE_PERMUTE_INDEX,
} loom_kernel_lane_permute_t;

typedef struct loom_kernel_lane_access_t {
  loom_kernel_lane_index_t index;
  // Permutation of the local-x lane in |index|, or NONE for the identity.
  // Set only beside LOOM_KERNEL_LANE_INDEX_LOCAL_X.
  loom_kernel_lane_permute_t permute;
  // The reversal constant, the xor constant, or for a lane-pure index the
  // exclusive bound of |permute|.
  uint32_t permute_offset;
  uint16_t parameter;
  loom_scalar_type_t element;
  // True when the access is a vector.load/vector.store footprint.
  bool vector;
  // Number of elements in the accessed vector footprint, or one for scalar.
  uint32_t element_count;
  // Vector footprint rank, or zero for scalar.
  uint8_t vector_rank;
  // Type hashes proving the view projection and accessed value agree.
  uint64_t view_hash;
  uint64_t access_hash;
} loom_kernel_lane_access_t;

// Classifies a scalar or vector view load/store relative to the arguments of
// the given kernel entry block. Unproven layouts return UNKNOWN.
loom_kernel_lane_access_t loom_kernel_launch_lane_access(
    const loom_module_t* module, const loom_block_t* entry, const loom_op_t* op,
    bool store);

// One scalar or vector memory endpoint recorded for cross-launch forwarding.
// The key includes the canonical parameter identity, view type shape/encoding,
// all multidimensional index expressions, and access kind. Equal keys across
// two kernels refer to the same logical element footprint for the same actual
// launch argument, independent of authored SSA value numbering.
// An index expression as a linear form over its leaves: the constant, and
// terms over kernel entry arguments (by ordinal), launch coordinates and the
// induction variable of a loop. Two forms are equal when their constants are
// and every term has a partner with the same coefficient over the same leaf;
// two arguments are the same leaf when the launches pass the same value.
#define LOOM_LAUNCH_AFFINE_MAX_TERMS 6
struct loom_kernel_launch_site_t;
typedef enum loom_launch_affine_leaf_e {
  LOOM_LAUNCH_AFFINE_ARGUMENT = 0,
  LOOM_LAUNCH_AFFINE_COORDINATE = 1,
  LOOM_LAUNCH_AFFINE_INDUCTION = 2,
} loom_launch_affine_leaf_t;
typedef struct loom_launch_affine_term_t {
  uint8_t leaf;
  // Entry argument ordinal, or the coordinate operation and dimension.
  uint32_t id;
  int64_t coefficient;
} loom_launch_affine_term_t;
typedef struct loom_launch_affine_form_t {
  int64_t constant;
  uint8_t term_count;
  loom_launch_affine_term_t terms[LOOM_LAUNCH_AFFINE_MAX_TERMS];
} loom_launch_affine_form_t;

// True when two linear forms over the two launches' arguments name the same
// element: the constants agree and so does every coefficient.
bool loom_launch_affine_forms_equal(
    const struct loom_kernel_launch_site_t* first,
    const loom_launch_affine_form_t* a,
    const struct loom_kernel_launch_site_t* second,
    const loom_launch_affine_form_t* b);

typedef struct loom_kernel_memory_endpoint_t {
  // Canonical key over parameter, view type, indices, and access shape.
  uint64_t key_hash;
  // Key over the addressed footprint without store/load direction.
  uint64_t layout_hash;
  // Canonical key over multidimensional index expressions only.
  uint64_t index_hash;
  // The linear form of each index and of the view's byte offset, over the
  // kernel's arguments and launch coordinates, when every one of them is a
  // linear expression; |affine_known| says so. Two accesses whose forms
  // agree address the same element however differently they were spelled.
  bool affine_known;
  uint8_t affine_index_count;
  loom_launch_affine_form_t affine_offset;
  loom_launch_affine_form_t affine_indices[4];
  // Number of statically addressed elements, or zero when dynamic.
  uint32_t element_count;
  // Accessed element type.
  loom_scalar_type_t element;
  // Launch argument ordinal supplying the view root.
  uint16_t parameter;
  // True for a store, false for a load.
  bool store;  // True when the access was authored with vector.load/store.
  bool vector;
  // True when a mask or predicate guards only a subset of lanes.
  bool masked;
  // Estimated logical bytes transferred by one invocation.
  uint64_t byte_count;
  // Zero-based position among top-level memory operations in the body block.
  uint16_t ordinal;
  // Entry arguments the access reads through its index expressions and view
  // offsets, one bit per argument ordinal. The canonical hashes identify an
  // entry argument by ordinal alone, so a pair must also pass the same
  // actual argument for every bit set here; see loom_launch_endpoints_agree.
  // |index_arguments_known| is false when the footprint depends on a value
  // the walk could not resolve.
  uint64_t index_argument_mask;
  bool index_arguments_known;
  // True when any index of the access derives from a workitem or workgroup
  // id, so different lanes address different elements. False covers both a
  // static literal and an index computed from constants alone.
  bool lane_varying_index;
  // For a scalar store, true when its stored value is workgroup-uniform by
  // contract, so every lane of a workgroup stores the same value.
  bool uniform_value;
} loom_kernel_memory_endpoint_t;

// Storage used for the producer-consumer transfer.
typedef enum loom_kernel_exchange_e {
  LOOM_KERNEL_EXCHANGE_MEMORY,
  LOOM_KERNEL_EXCHANGE_REGISTER,
  LOOM_KERNEL_EXCHANGE_SUBGROUP_BROADCAST,
  LOOM_KERNEL_EXCHANGE_WORKGROUP_BROADCAST,
  LOOM_KERNEL_EXCHANGE_SHARED_LOAD,
  LOOM_KERNEL_EXCHANGE_VECTOR_REGISTER,
  // The consumer reads a permutation of the producer's lanes within one
  // wave64 subgroup; a subgroup shuffle moves the value in registers.
  LOOM_KERNEL_EXCHANGE_SUBGROUP_SHUFFLE,
  // Two contractions of one activation run as one loop in the fused
  // workgroup, which loads the activation once per iteration for both.
  LOOM_KERNEL_EXCHANGE_FUSED_LOOPS,
  // The consumer reads a permuted lane's value in a workgroup wider than one
  // subgroup: every lane stages its value in workgroup storage behind a
  // barrier, and each reads the lane it names.
  LOOM_KERNEL_EXCHANGE_WORKGROUP_PERMUTE,
} loom_kernel_exchange_t;

// Body-structure facts inferred from one kernel definition.
typedef struct loom_kernel_body_summary_t {
  // True when |kernel_op| is a kernel.def whose body was analyzed.
  bool valid;
  // True when the body has one block ending in kernel.return.
  bool single_block;
  // Workgroup-ID axes referenced by the body, one bit per dimension.
  uint8_t workgroup_id_axes_mask;
  // Workitem-ID axes referenced by the body, one bit per dimension.
  uint8_t workitem_id_axes_mask;
  // True when the body contains kernel.barrier or a memory fence.
  bool has_barrier;
  // True when the body contains an atomic operation.
  bool has_atomic;
  // True when the body contains async-copy/async-group operations.
  bool has_async;
  // True when the body contains a workgroup collective operation.
  bool has_collective;
  // True when the body queries workgroup-cluster dispatch coordinates.
  bool has_cluster;
  // True when a memory effect could not be attributed to one kernel argument.
  bool has_opaque_memory;
  // True when the body contains vector load/store memory operations.
  bool has_vector_memory;
  // True when the body contains matrix fragment/MMA operations.
  bool has_matrix_operations;
  // Structural evidence retained independently of the dominant idiom.
  // Direct, unconditional accesses only. A second scalar operation or
  // ambiguous address disqualifies the corresponding forwarding endpoint.
  loom_kernel_lane_access_t input;
  loom_kernel_lane_access_t output;
  // True when the body's single scalar store carries the direct result of a
  // workgroup-uniform operation, so every lane of a workgroup stores the same
  // value and a consumer may use each lane's own copy instead of reloading.
  bool output_uniform;
  // Scalar view accesses that reach a kernel parameter, plus any access
  // whose root cannot be traced. Accesses to kernel-private storage do not
  // count: they are never the intermediate.
  uint32_t scalar_load_count;
  uint32_t scalar_store_count;
  // Parameter vector.load accesses; vector stores have no separate count.
  uint32_t vector_load_count;
  // Parameter accesses by read and write effect.
  uint32_t loads;
  uint32_t stores;
  uint32_t reductions;
  uint32_t scans;
  uint32_t packed_dots;
  uint32_t dots;
  uint32_t gathers;
  uint32_t scatters;
  uint32_t activations;
  uint32_t residual_adds;
  uint32_t activation_residuals;
  uint32_t normalizations;
  uint32_t normalization_epilogues;
  // The bytes of each parameter the body accesses, relative to the
  // parameter's byte origin: a hull over every access through views at
  // constant byte offsets with static shapes, and unknown for a parameter
  // with any other access. Two launches whose accesses to one buffer fall
  // in disjoint ranges do not conflict on it, whatever their parameters.
  bool* parameter_interval_known;
  int64_t* parameter_interval_begin;
  int64_t* parameter_interval_end;
  uint32_t quantization_ops;
  uint32_t dequantization_ops;
  // Quantization pipelines as dataflow, beside the single-op counts above.
  // A dequantization pipeline converts a value loaded in a packed or
  // integer representation to float; |dequant_scale_loaded| and
  // |dequant_scale_constant| say that a loaded or a constant scale
  // multiplies its result, and |dequant_in_loop| that the conversion sits
  // inside a loop. A quantization pipeline stores a scaled float value to a
  // parameter as an integer or an encoding, optionally rounding and clamping
  // it first and packing it for the store.
  uint32_t dequant_pipelines;
  bool dequant_scale_loaded;
  bool dequant_scale_constant;
  bool dequant_in_loop;
  uint32_t quant_pipelines;
  bool quant_scale_loaded;
  bool quant_scale_constant;
  bool quant_rounds;
  bool quant_clamps;
  bool quant_packs;
  // Routing as dataflow. A routed access reads or writes at an index that a
  // load, a selection or a call produced. A selection update chooses, under
  // one comparison of values that are not both constants, among several
  // tracked values at once, as a running best and its identifier do;
  // |selection_updates| counts them and |selection_chains| the runs of
  // updates linked through the values they track. |routed_accumulations|
  // counts products of a routed load and a loaded weight inside a loop, the
  // routed combine.
  uint32_t routing_gathers;
  uint32_t routing_scatters;
  uint32_t selection_updates;
  uint32_t selection_chains;
  uint32_t routed_accumulations;
  // Unrolled dots as dataflow: a chain of fused multiply-adds, or of adds of
  // products, whose terms are lanes of two vectors, one the weights and one
  // the activation. |unrolled_dot_terms| is the longest chain. A dot whose
  // weight vector descends from an integer-to-float conversion is decoded;
  // one whose result a loaded or constant scale multiplies is scaled.
  uint32_t unrolled_dots;
  uint32_t unrolled_dot_terms;
  uint32_t unrolled_dot_decoded;
  uint32_t unrolled_dot_scaled_loaded;
  uint32_t unrolled_dot_scaled_constant;
  uint32_t loop_regions;
  uint32_t collective_ops;
  // Calls into local functions whose effects this summary carries: what the
  // callee reads and writes among its arguments is recorded against the
  // caller's parameters through the call's operands, and its counts and
  // flags are added. A callee that cannot be placed, or that is opaque,
  // leaves the body opaque. Forwarding exchanges pair accesses they can see,
  // so they require this to be zero.
  uint32_t calls;
  // A top-level or nested loop contracts two loaded sequences (see the
  // loop-contraction idiom). |contraction_left_parameter| supplies the
  // sequence indexed by the induction variable alone, the activation;
  // |contraction_right_parameter| the other, the weights, whose index also
  // follows the lane when |contraction_row_varying|. |contraction_count| is
  // the trip count when its bounds and step are constants.
  bool has_loop_contraction;
  bool contraction_row_varying;
  bool contraction_count_known;
  uint64_t contraction_count;
  uint16_t contraction_left_parameter;
  uint16_t contraction_right_parameter;
  // Where the builder finds the contraction: the loop's position among the
  // body block's live top-level operations and the activation load's
  // position among the loop block's operations. A loop nested inside
  // another, or inside a callee, has no position in the body block: its
  // ordinal is UINT32_MAX and no fused loop may be built from it.
  uint32_t contraction_loop_ordinal;
  uint32_t contraction_load_ordinal;
  // The loop's constant lower bound and step, known when the count is.
  int64_t contraction_lower;
  int64_t contraction_step;
  uint16_t contraction_carries;
  // Bytes one activation load reads.
  uint32_t contraction_activation_bytes;
  // True when the loop body is straight-line and only loads and computes:
  // no region, store, barrier, collective or atomic. Two such loops of one
  // trip count may run as one.
  bool contraction_body_straight;
  // A cooperative contraction reduces its results across the workgroup or a
  // subgroup before the store, which may sit under a lane guard; the lanes
  // then split one row's sequence, so the activation load is indexed by a
  // launch coordinate as well as by the induction variable. Fused loops
  // hand one body's activation load to the other, so they require
  // |contraction_activation_lane_indexed| to be false in both.
  bool contraction_cooperative;
  bool contraction_activation_lane_indexed;
  // The entry arguments the weight index depends on, one bit each, so that
  // a caller can tell whether it passes a launch coordinate there.
  uint32_t contraction_coordinate_args;
  // The linear form of the activation load's indices and view offset over
  // the kernel's arguments, the launch coordinates and the loop's induction
  // variable, when all are linear; |contraction_activation_affine_known|
  // says so. Two loops whose forms agree read the same activation elements
  // in every iteration and may run as one.
  bool contraction_activation_affine_known;
  uint8_t contraction_activation_index_count;
  loom_launch_affine_form_t contraction_activation_offset;
  loom_launch_affine_form_t contraction_activation_indices[4];
  bool reduction_feeds_rsqrt;
  bool exp_feeds_reduction;
  bool has_recurrent_update;
  // Memory endpoints recorded in body traversal order.
  const loom_kernel_memory_endpoint_t* memory_endpoints;
  uint16_t memory_endpoint_count;
  bool memory_endpoints_overflow;
  // Canonical body idiom inferred from operation structure.
  loom_kernel_body_idiom_t idiom;
  // Number of visited operations in the body, including nested regions.
  uint32_t operation_count;
  // Sum of statically sized workgroup storage allocations in the body.
  uint64_t workgroup_storage_bytes;
  // True when a workgroup allocation has a dynamic byte length.
  bool has_dynamic_workgroup_storage;
  // Canonical structural identity: each op's kind, attributes, operand
  // structure and accessed parameters, combined so that neither names nor the
  // order of independent definitions matter. Commutative operand order is
  // canonicalized. Bound by LOOM_KERNEL_LAUNCH_GRAPH_HASH_DEPTH.
  uint64_t structural_hash;
  // Number of launch arguments in the kernel signature.
  uint16_t parameter_count;
  // Per-parameter read bit (1 when read, 0 otherwise).
  uint8_t* read_parameters;
  // Per-parameter write bit (1 when written, 0 otherwise).
  uint8_t* write_parameters;
  // Per-parameter scalar or vector load count.
  uint16_t* load_counts_by_parameter;
  // Per-parameter scalar or vector store count.
  uint16_t* store_counts_by_parameter;
} loom_kernel_body_summary_t;

// One kernel.launch site in the module.
typedef struct loom_kernel_launch_site_t {
  // Launch operation.
  loom_op_t* launch_op;
  // Block containing the launch operation.
  loom_block_t* parent_block;
  // Enclosing function-like operation.
  loom_op_t* parent_function_op;
  // Logical kernel callee reference.
  loom_symbol_ref_t callee;
  // Defining kernel.def operation when available in this module, else NULL.
  loom_op_t* kernel_def_op;
  // Borrowed launch workload argument slice.
  loom_value_slice_t workloads;
  // Borrowed launch argument slice.
  loom_value_slice_t arguments;
  // Inferred body summary.
  loom_kernel_body_summary_t body;
  // Number of kernel config/workload arguments in the kernel signature.
  uint16_t config_parameter_count;
  // True when static workgroup count/size was proven from the kernel config.
  bool has_static_geometry;
  // Static workgroup count when |has_static_geometry| is true.
  loom_target_dispatch_workgroup_count_t workgroup_count;
  // Static workgroup size when |has_static_geometry| is true.
  loom_target_workgroup_size_t workgroup_size;
} loom_kernel_launch_site_t;

// Launch-level fusion candidate kind.
typedef enum loom_kernel_launch_fusion_kind_e {
  LOOM_KERNEL_LAUNCH_FUSION_NONE = 0,
  // Producer launch followed by its consumer launch.
  LOOM_KERNEL_LAUNCH_FUSION_VERTICAL = 1,
  // Independent same-geometry launches merged into one dispatch.
  LOOM_KERNEL_LAUNCH_FUSION_HORIZONTAL = 2,
} loom_kernel_launch_fusion_kind_t;

// Conservative reason a candidate pair was rejected or deferred.
typedef enum loom_kernel_launch_fusion_reason_e {
  LOOM_KERNEL_LAUNCH_FUSION_REASON_NONE = 0,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_UNAVAILABLE,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_BODY_NOT_SINGLE_BLOCK,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_GEOMETRY_MISMATCH,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_OPAQUE_MEMORY,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_UNSUPPORTED_EFFECT,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_DEPENDENCY,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_ALIAS_CONFLICT,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_DIFFERENT_CALLEE,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_REPLACEMENT_LIMIT,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_NO_PROVIDER,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_DOMAIN_MISMATCH,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_BARRIER_CONFLICT,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_OCCUPANCY_CLIFF,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_VERIFICATION_FAILED,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_FALLBACK,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_UNPROFITABLE,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_OVERLAP,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_DISABLED,
  LOOM_KERNEL_LAUNCH_FUSION_REASON_ANALYSIS_ONLY,
} loom_kernel_launch_fusion_reason_t;

// Narrowest proven synchronization domain for a potential data dependency.
typedef enum loom_kernel_dependency_scope_e {
  LOOM_KERNEL_DEPENDENCY_UNKNOWN,
  LOOM_KERNEL_DEPENDENCY_INDEPENDENT,
  LOOM_KERNEL_DEPENDENCY_WORKITEM,
  LOOM_KERNEL_DEPENDENCY_SUBGROUP,
  LOOM_KERNEL_DEPENDENCY_WORKGROUP,
  LOOM_KERNEL_DEPENDENCY_GRID,
} loom_kernel_dependency_scope_t;

// Bit d-1 represents the earlier launch at distance d. Carry an endpoint
// forward only when the previous pair proved complete independence. An
// opaque operation or a block boundary clears the whole window.
#define LOOM_KERNEL_LAUNCH_MAX_DISTANCE 3u

static inline uint32_t loom_kernel_launch_window_advance(uint32_t independent,
                                                         bool transparent) {
  return transparent ? ((independent << 1) | 1u) &
                           ((1u << LOOM_KERNEL_LAUNCH_MAX_DISTANCE) - 1u)
                     : 0;
}

// One proven producer-store to consumer-load forwarding edge. The analysis
// compares the canonical multidimensional footprint keys and the actual
// launch arguments before retaining a binding.
// One memory endpoint of a producer body paired with one of a consumer body
// that addresses the same footprint in every lane for the same actual
// arguments: a store with the load that replaces it, or two loads the fused
// workgroup performs once.
typedef struct loom_kernel_forward_binding_t {
  // Body-local memory-operation ordinals in the producer and consumer.
  uint16_t producer_ordinal;
  uint16_t consumer_ordinal;
  // Launch argument positions of the paired views' roots.
  uint16_t producer_parameter;
  uint16_t consumer_parameter;
  // Canonical footprint key shared by both endpoints.
  uint64_t layout_hash;
  // Static elements transferred by this binding.
  uint32_t element_count;
  // Logical bytes removed from the unfused memory traffic.
  uint64_t byte_count;
} loom_kernel_forward_binding_t;

#define LOOM_KERNEL_FUSION_MAX_FORWARDS 8

// One launch-pair classification.
typedef struct loom_kernel_launch_fusion_candidate_t {
  // Classification when legal, or NONE for a rejected pair.
  loom_kernel_launch_fusion_kind_t kind;
  loom_kernel_dependency_scope_t scope;
  loom_kernel_exchange_t exchange;
  // A single workgroup publishes a dense row, then every lane reads element
  // zero.
  bool broadcasts_first;
  // A single workgroup publishes a dense row, then every lane reads the
  // element of a permuted lane, a reversal or an xor, within one subgroup.
  bool permutes_first;
  // Legal to rewrite.
  bool legal;
  // Reason classification when not legal.
  loom_kernel_launch_fusion_reason_t reason;
  // First site ordinal (producer for vertical, left for horizontal).
  uint32_t first_site_ordinal;
  // Second site ordinal (consumer for vertical, right for horizontal).
  uint32_t second_site_ordinal;
  // Intermediate buffer value for vertical candidates, else INVALID.
  loom_value_id_t intermediate_value;
  // The private allocation behind the intermediate of a vertical pair, when
  // both launches reach it through view chains nothing else uses, no chain
  // op asserts a memory space and the allocation has a static byte length.
  // NULL for an observable or unproven intermediate.
  const loom_op_t* intermediate_allocation;
  uint64_t intermediate_bytes;
  uint32_t intermediate_alignment;
  // Set by the policy when a memory exchange should move a private
  // intermediate into workgroup storage instead of global memory.
  bool local_intermediate;
  // Producer argument ordinal written for vertical candidates.
  uint16_t producer_write_argument;
  // Consumer argument ordinal read for vertical candidates.
  uint16_t consumer_read_argument;
  // Proven store-to-load bindings for multi-value or vector forwarding.
  uint16_t forward_count;
  loom_kernel_forward_binding_t forward[LOOM_KERNEL_FUSION_MAX_FORWARDS];
  // Loads a horizontal pair's two bodies read from the same actual arguments
  // with the same footprints. Every parameter load of either body has
  // exactly one, so the fused workgroup reads exactly what both bodies read.
  uint16_t shared_load_count;
  loom_kernel_forward_binding_t shared_load[LOOM_KERNEL_FUSION_MAX_FORWARDS];
  // Two independent projections read the same activation over the same
  // reduction dimension, whatever their output geometry. Recognized, not yet
  // realized: the bodies still read the activation each on its own.
  bool shared_projection;
} loom_kernel_launch_fusion_candidate_t;

// Arena-owned inferred launch graph for one module snapshot.
typedef struct loom_kernel_launch_graph_t {
  // Module inspected by this graph.
  const loom_module_t* module;
  // Launch sites in module traversal order.
  loom_kernel_launch_site_t* sites;
  // Number of launch sites.
  iree_host_size_t site_count;
  // Classified launch pairs in increasing end-site order.
  loom_kernel_launch_fusion_candidate_t* candidates;
  // Number of classified pairs.
  iree_host_size_t candidate_count;
} loom_kernel_launch_graph_t;

// Summarizes one kernel definition body.
//
// The kernel definition may live in any module whose IR is modern enough for
// the structural op set (raw source bodies or materialized class products).
// All returned storage is arena-owned.
iree_status_t loom_kernel_body_summary_build(
    const loom_module_t* module, const loom_op_t* kernel_op,
    iree_arena_allocator_t* arena, loom_kernel_body_summary_t* out_summary);

// Checks compatible specialization contracts in the same module.
bool loom_kernel_fusion_contracts_match(const loom_module_t* module,
                                        const loom_op_t* a, const loom_op_t* b);

// Both direct launches and materialized dispatches use the same dependency
// test. Argument IDs are in the caller's fact domain. |module| owns the
// launches' arguments and supplies the use lists for privacy proofs.
void loom_kernel_launch_classify_pair(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    loom_kernel_launch_fusion_candidate_t* out_candidate);

// Attempts to prove that the producer store in |binding| writes only a
// command-local transient allocation whose complete use chain is the two
// launches in |first| and |second|. True permits the fusion builder to elide
// the observable store and, when all intermediate uses disappear, the
// allocation itself. Parameter-backed storage is never considered private.
bool loom_kernel_launch_forward_is_private(
    const loom_module_t* module, const loom_kernel_launch_site_t* first,
    const loom_kernel_launch_site_t* second,
    const loom_kernel_forward_binding_t* binding);

// Builds the inferred launch graph for |module|.
//
// All returned storage is arena-owned and remains valid while |arena| is live
// and the module is unmodified. The graph is invalidated by any IR mutation.
iree_status_t loom_kernel_launch_graph_build(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    iree_arena_allocator_t* arena, loom_kernel_launch_graph_t* out_graph);

// Returns true when |summary| permits cloning both bodies into a fused
// single-block kernel without introducing unmodeled memory effects.
bool loom_kernel_body_summary_is_fusion_safe(
    const loom_kernel_body_summary_t* summary);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_KERNEL_LAUNCH_GRAPH_H_
