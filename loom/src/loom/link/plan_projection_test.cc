// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/link/plan_projection.h"

#include <memory>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/format/text/parser.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/testing/context.h"
#include "loom/ops/test/registry.h"

namespace loom {
namespace {

struct ModuleIndexDeleter {
  void operator()(loom_link_module_index_t* index) const {
    loom_link_module_index_free(index);
  }
};
using ModuleIndexPtr =
    std::unique_ptr<loom_link_module_index_t, ModuleIndexDeleter>;

struct LinkPlanDeleter {
  void operator()(loom_link_plan_t* plan) const { loom_link_plan_free(plan); }
};
using LinkPlanPtr = std::unique_ptr<loom_link_plan_t, LinkPlanDeleter>;

class LinkPlanProjectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(32 * 1024, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    // The extern launch below parses command, index, kernel and scalar text
    // beside the function definitions the other cases use.
    IREE_ASSERT_OK(loom_testing_context_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
  }

  void TearDown() override {
    for (loom_module_t* module : modules_) {
      loom_module_free(module);
    }
    iree_arena_deinitialize(&arena_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* Parse(iree_string_view_t source) {
    loom_module_t* module = nullptr;
    const loom_text_parse_options_t options = {
        .diagnostic_sink = {loom_diagnostic_stderr_sink, nullptr},
        .max_errors = 20,
    };
    IREE_EXPECT_OK(loom_text_parse(source, IREE_SV("projection_test.loom"),
                                   &context_, &block_pool_, &options, &module));
    EXPECT_NE(module, nullptr);
    if (module) {
      modules_.push_back(module);
    }
    return module;
  }

  ModuleIndexPtr CreateIndex() {
    loom_link_module_index_t* index = nullptr;
    IREE_CHECK_OK(loom_link_module_index_allocate(
        &context_, &block_pool_, iree_allocator_system(), &index));
    return ModuleIndexPtr(index);
  }

  void AddModule(loom_link_module_index_t* index, const loom_module_t* module,
                 iree_string_view_t provider_name,
                 loom_link_provider_role_t role) {
    const loom_link_module_index_add_options_t options = {
        .provider_name = provider_name,
        .role = role,
    };
    IREE_ASSERT_OK(loom_link_module_index_add_materialized(
        index, module, &options, /*out_provider_ordinal=*/nullptr));
  }

  LinkPlanPtr BuildPlan(const loom_link_module_index_t* index,
                        const loom_link_plan_options_t* options) {
    loom_link_plan_t* plan = nullptr;
    IREE_CHECK_OK(
        loom_link_plan_build(index, options, iree_allocator_system(), &plan));
    return LinkPlanPtr(plan);
  }

  iree_arena_block_pool_t block_pool_;
  iree_arena_allocator_t arena_;
  loom_context_t context_ = {};
  std::vector<loom_module_t*> modules_;
};

TEST_F(LinkPlanProjectionTest, GroupsExactOrdinalsBySourceModule) {
  loom_module_t* harness = Parse(IREE_SV(R"(
func.decl public @callee(%x: i32) -> (i32)

func.def public @entry(%x: i32) -> (i32) {
  %y = func.call @callee(%x) : (i32) -> (i32)
  func.return %y : i32
}
)"));
  loom_module_t* library = Parse(IREE_SV(R"(
func.def public @callee(%x: i32) -> (i32) {
  %y = func.call @helper(%x) : (i32) -> (i32)
  func.return %y : i32
}

func.def @helper(%x: i32) -> (i32) {
  func.return %x : i32
}
)"));

  ModuleIndexPtr index = CreateIndex();
  AddModule(index.get(), harness, IREE_SV("harness"),
            LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddModule(index.get(), library, IREE_SV("library"),
            LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  const iree_string_view_t roots[] = {IREE_SV("@entry")};
  const loom_link_plan_options_t options = {
      .mode = LOOM_LINK_PLAN_LINK,
      .root_symbols = {.count = IREE_ARRAYSIZE(roots), .values = roots},
  };
  LinkPlanPtr plan = BuildPlan(index.get(), &options);

  loom_link_plan_module_projection_t projection;
  IREE_ASSERT_OK(
      loom_link_plan_project_modules(plan.get(), &arena_, &projection));
  ASSERT_EQ(projection.modules.count, 2u);
  ASSERT_EQ(projection.symbols.count, 4u);

  for (iree_host_size_t module_index = 0;
       module_index < projection.modules.count; ++module_index) {
    const loom_link_plan_module_selection_t* module =
        &projection.modules.values[module_index];
    ASSERT_NE(module->source_module, nullptr);
    EXPECT_EQ(module->source_module->ordinal, module_index);
    ASSERT_EQ(module->symbols.count, 2u);
    EXPECT_EQ(module->symbols.values[0].source_symbol->module_symbol_ordinal,
              0u);
    EXPECT_EQ(module->symbols.values[1].source_symbol->module_symbol_ordinal,
              1u);
    for (iree_host_size_t symbol_index = 0;
         symbol_index < module->symbols.count; ++symbol_index) {
      const loom_link_plan_module_symbol_t* projected_symbol =
          &module->symbols.values[symbol_index];
      EXPECT_EQ(projected_symbol->source_symbol->module_ordinal,
                module->source_module->ordinal);
      const loom_link_plan_symbol_t* planned_symbol =
          projected_symbol->plan_symbol;
      ASSERT_NE(planned_symbol, nullptr);
      const loom_link_module_index_symbol_t* source_symbol =
          loom_link_module_index_symbol_at(index.get(),
                                           planned_symbol->symbol_ordinal);
      ASSERT_NE(source_symbol, nullptr);
      EXPECT_EQ(source_symbol, projected_symbol->source_symbol);
    }
  }
  EXPECT_EQ(projection.modules.values[0].symbols.values[0].plan_symbol->ordinal,
            1u);
  EXPECT_EQ(projection.modules.values[0].symbols.values[1].plan_symbol->ordinal,
            0u);
}

TEST_F(LinkPlanProjectionTest, EmptyMergeHasNoProjectionStorage) {
  ModuleIndexPtr index = CreateIndex();
  LinkPlanPtr plan = BuildPlan(index.get(), /*options=*/nullptr);

  loom_link_plan_module_projection_t projection;
  IREE_ASSERT_OK(
      loom_link_plan_project_modules(plan.get(), &arena_, &projection));
  EXPECT_EQ(projection.modules.count, 0u);
  EXPECT_EQ(projection.modules.values, nullptr);
  EXPECT_EQ(projection.symbols.count, 0u);
  EXPECT_EQ(projection.symbols.values, nullptr);
}

TEST_F(LinkPlanProjectionTest, MergeProjectsSymbolEmptyInputModules) {
  loom_module_t* metadata = Parse(IREE_SV("test.module_metadata\n"));
  ModuleIndexPtr index = CreateIndex();
  AddModule(index.get(), metadata, IREE_SV("metadata"),
            LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddModule(index.get(), metadata, IREE_SV("library-metadata"),
            LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  LinkPlanPtr plan = BuildPlan(index.get(), /*options=*/nullptr);

  loom_link_plan_module_projection_t projection;
  IREE_ASSERT_OK(
      loom_link_plan_project_modules(plan.get(), &arena_, &projection));
  ASSERT_EQ(projection.modules.count, 1u);
  EXPECT_EQ(projection.modules.values[0].source_module,
            loom_link_module_index_module_at(index.get(), 0));
  EXPECT_EQ(projection.modules.values[0].symbols.count, 0u);
  EXPECT_EQ(projection.modules.values[0].symbols.values, nullptr);
  EXPECT_EQ(projection.symbols.count, 0u);
  EXPECT_EQ(projection.symbols.values, nullptr);
}

}  // namespace

// A kernel whose body is a code object's kernel offers a contract and a
// configuration and no implementation. A launch depends on the contract and
// the configuration, which is every facet the kernel has; that must not read
// as a complete selection, because the launch resolves against a declaration
// beside a configuration function, as it does for an ordinary definition
// beside it: projected under the launch, complete as a root, and whole again
// in a link that composes modules, which selects every facet of its
// dependencies. The device test of an external kernel checks that through
// its linked module.
TEST_F(LinkPlanProjectionTest, KernelDependencyWithoutImplementationProjects) {
  loom_module_t* library = Parse(IREE_SV(R"(
kernel.extern code_object("native/scale.co") code_symbol("scale_rows") @scale(%rows: index) {
  %one = index.constant 1 : index
  %size = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%size, %one, %one) : index
} launch(%input: buffer, %output: buffer, %rows: i32)

kernel.def @entry() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

command.def public @scale_command() launch(%input: buffer, %output: buffer) {
  %rows = index.constant 64 : index
  %count = scalar.constant 64 : i32
  kernel.launch @scale[%rows](%input, %output, %count) : [index](buffer, buffer, i32)
  command.return
}

command.def public @entry_command() launch() {
  kernel.launch @entry() : ()
  command.return
}
)"));
  ModuleIndexPtr index = CreateIndex();
  AddModule(index.get(), library, IREE_SV("library"),
            LOOM_LINK_PROVIDER_ROLE_INPUT);

  // Writes the projections of @scale and @entry in the plan built under
  // |mode| and |policy|, rooted at |root| when it is not empty; a merge has
  // no roots.
  const auto projections =
      [&](loom_link_plan_mode_t mode,
          loom_link_plan_dependency_policy_t policy, iree_string_view_t root,
          loom_link_plan_symbol_projection_t* out_scale,
          loom_link_plan_symbol_projection_t* out_entry) -> iree_status_t {
    *out_scale = LOOM_LINK_PLAN_SYMBOL_PROJECTION_UNSUPPORTED;
    *out_entry = LOOM_LINK_PLAN_SYMBOL_PROJECTION_UNSUPPORTED;
    const loom_link_plan_options_t options = {
        .mode = mode,
        .root_symbols = {.count = root.size != 0 ? 1u : 0u, .values = &root},
        .dependency_policy = policy,
    };
    LinkPlanPtr plan = BuildPlan(index.get(), &options);
    loom_link_plan_module_projection_t projection;
    IREE_RETURN_IF_ERROR(
        loom_link_plan_project_modules(plan.get(), &arena_, &projection));
    if (projection.modules.count != 1) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "expected one projected module, got %zu",
                              projection.modules.count);
    }
    const loom_link_plan_module_selection_t* module =
        &projection.modules.values[0];
    for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
      const loom_link_plan_module_symbol_t* symbol = &module->symbols.values[i];
      if (iree_string_view_equal(symbol->source_symbol->name,
                                 IREE_SV("scale"))) {
        *out_scale = symbol->projection;
      }
      if (iree_string_view_equal(symbol->source_symbol->name,
                                 IREE_SV("entry"))) {
        *out_entry = symbol->projection;
      }
    }
    return iree_ok_status();
  };

  const loom_link_plan_symbol_projection_t absent =
      LOOM_LINK_PLAN_SYMBOL_PROJECTION_UNSUPPORTED;
  struct {
    const char* name;
    loom_link_plan_mode_t mode;
    loom_link_plan_dependency_policy_t policy;
    const char* root;
    // Expected projections; |absent| when the kernel is not live.
    loom_link_plan_symbol_projection_t expected_scale;
    loom_link_plan_symbol_projection_t expected_entry;
  } cases[] = {
      // The plan of the command program that launches the external kernel.
      {"launch", LOOM_LINK_PLAN_LINK,
       LOOM_LINK_PLAN_DEPENDENCY_REQUESTED_FACETS, "@scale_command",
       LOOM_LINK_PLAN_SYMBOL_PROJECTION_KERNEL_CONFIGURATION, absent},
      // The plan of the command program that launches the ordinary kernel.
      {"launch of the ordinary kernel", LOOM_LINK_PLAN_LINK,
       LOOM_LINK_PLAN_DEPENDENCY_REQUESTED_FACETS, "@entry_command", absent,
       LOOM_LINK_PLAN_SYMBOL_PROJECTION_KERNEL_CONFIGURATION},
      // Roots with every facet selected.
      {"root", LOOM_LINK_PLAN_LINK, LOOM_LINK_PLAN_DEPENDENCY_REQUESTED_FACETS,
       "@scale", LOOM_LINK_PLAN_SYMBOL_PROJECTION_COMPLETE, absent},
      // A whole-module link selects every facet of the program's kernel and
      // keeps it whole; the device test checks the linked module end to end.
      {"link", LOOM_LINK_PLAN_LINK, LOOM_LINK_PLAN_DEPENDENCY_COMPLETE,
       "@scale_command", LOOM_LINK_PLAN_SYMBOL_PROJECTION_COMPLETE, absent},
  };
  for (const auto& item : cases) {
    loom_link_plan_symbol_projection_t scale = absent;
    loom_link_plan_symbol_projection_t entry = absent;
    IREE_ASSERT_OK(projections(item.mode, item.policy,
                               iree_make_cstring_view(item.root), &scale,
                               &entry));
    EXPECT_EQ(scale, item.expected_scale) << item.name;
    EXPECT_EQ(entry, item.expected_entry) << item.name;
  }
}

}  // namespace loom
