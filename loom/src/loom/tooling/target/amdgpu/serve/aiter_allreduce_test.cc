// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"
#include "loomc/config.h"

namespace {

constexpr iree_host_size_t kWorld = 4;

class AiterAllReduceTest : public ::testing::Test {
 protected:
  struct Shape {
    const char* name;
    iree_host_size_t elements;
    const char* root;
  };

  void SetUp() override {
    IREE_ASSERT_OK(
        loom_runtime_test_host_create(1, iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
    iree_host_size_t device_count = 0;
    iree_hal_device_info_t* infos = nullptr;
    IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
        driver_, IREE_SV("amdgpu"), iree_allocator_system(), &device_count,
        &infos));
    available_ = device_count;
    for (iree_host_size_t i = 0; i < device_count; ++i) {
      uris_.push_back("amdgpu://" +
                      std::string(infos[i].path.data, infos[i].path.size));
    }
    iree_allocator_free(iree_allocator_system(), infos);
  }

  void TearDown() override {
    for (auto* execution : executions_) {
      if (execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
      }
      loom_runtime_execution_release(execution);
    }
    for (auto* command : commands_) {
      if (command) iree_hal_command_buffer_release(command);
    }
    for (auto* buffer : buffers_) {
      if (buffer) iree_hal_buffer_release(buffer);
    }
    for (auto* jit : jits_) {
      if (jit) loom_runtime_jit_release(jit);
    }
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
    if (driver_) iree_hal_driver_release(driver_);
    if (host_) loom_runtime_host_release(host_);
  }

  iree_status_t CreateGroup(uint32_t control_bytes, uint32_t slots,
                            uint32_t stripe_bytes = 0) {
    std::vector<std::string> names(kWorld);
    std::vector<loom_runtime_device_options_t> options(kWorld);
    for (iree_host_size_t i = 0; i < kWorld; ++i) {
      names[i] = "gpu" + std::to_string(i);
      options[i] = {
          .driver = driver_,
          .uri = iree_make_cstring_view(uris_[i].c_str()),
          .name = iree_make_cstring_view(names[i].c_str()),
          .collective_control_bytes = control_bytes,
          .collective_stripe_bytes = stripe_bytes,
          .collective_slots = slots,
      };
    }
    IREE_RETURN_IF_ERROR(loom_runtime_device_group_allocate(
        host_, kWorld, options.data(), iree_allocator_system(), &group_));
    const loom_runtime_pool_options_t pool_options = {
        .elastic = false,
        .weight_slab_size = 16 * 1024 * 1024,
        .state_slab_size = 16 * 1024 * 1024,
    };
    for (iree_host_size_t i = 0; i < kWorld; ++i) {
      const std::string pool_name = "rank" + std::to_string(i);
      loom_runtime_pool_t* pool = nullptr;
      IREE_RETURN_IF_ERROR(loom_runtime_device_group_create_pool(
          group_, {iree_make_string_view(pool_name.data(), pool_name.size()),
                   UINT64_C(1) << i},
          &pool_options, &pool));
      pools_.push_back(pool);
      storages_[i] = loom_runtime_pool_storage(pool);
      loom_runtime_execution_t* execution = nullptr;
      IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
          loom_runtime_device_group_at(group_, i), pool, &execution));
      executions_.push_back(execution);
    }
    return iree_ok_status();
  }

  iree_status_t CreateArena(iree_device_size_t bytes,
                            loom_runtime_shared_arena_t** out_arena) {
    return loom_runtime_device_group_ensure_shared_arena(
        group_, (UINT64_C(1) << kWorld) - 1, bytes, out_arena);
  }

  iree_status_t Compile(loom_runtime_jit_t* jit, Shape shape,
                        iree_host_size_t rank, uint64_t arena_base,
                        iree_device_size_t arena_bytes,
                        iree_hal_command_buffer_t** out_command) {
    const std::string rank_value = std::to_string(rank);
    const std::string base_value = std::to_string(arena_base);
    const std::string bytes_value = std::to_string(arena_bytes);
    const std::string elements_value = std::to_string(shape.elements);
    const loomc_config_binding_t bindings[] = {
        {loomc_make_cstring_view("aiter.rank"),
         loomc_make_cstring_view(rank_value.c_str())},
        {loomc_make_cstring_view("aiter.arena_base"),
         loomc_make_cstring_view(base_value.c_str())},
        {loomc_make_cstring_view("aiter.arena_bytes"),
         loomc_make_cstring_view(bytes_value.c_str())},
        {loomc_make_cstring_view("aiter.elements"),
         loomc_make_cstring_view(elements_value.c_str())},
    };
    const loomc_config_options_t config = {
        bindings, IREE_ARRAYSIZE(bindings), {},
        LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    loom_runtime_jit_stage_t* stage = nullptr;
    IREE_RETURN_IF_ERROR(loom_runtime_jit_compile(jit, IREE_SV(shape.root),
                                                 &config, &stage));
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, rank);
    const iree_status_t status = loom_runtime_jit_stage_record(
        stage,
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, nullptr, nullptr, out_command);
    loom_runtime_jit_stage_free(stage);
    if (iree_status_is_ok(status)) commands_.push_back(*out_command);
    return status;
  }

  iree_status_t AllocateBuffers(iree_host_size_t rank,
                                iree_device_size_t bytes,
                                iree_hal_buffer_t** out) {
    return iree_hal_pool_allocate_buffer(
        storages_[rank],
        iree_hal_make_pool_reservation_request(bytes, 256),
        iree_infinite_timeout(), out);
  }

  iree_status_t Transfer(iree_host_size_t rank,
                         const iree_hal_transfer_operation_t& op) {
    uint64_t value = 0;
    return loom_runtime_execution_transfer(executions_[rank], 1, &op, &value);
  }

  void DrainAll() {
    for (auto* execution : executions_) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    }
  }

  iree_status_t Upload(iree_host_size_t rank, iree_hal_buffer_t* buffer,
                       const std::vector<float>& values) {
    const iree_hal_transfer_region_t region = {
        values.size() * sizeof(float), 1, 1};
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {values.data(), buffer, 0, &region},
    };
    return Transfer(rank, upload);
  }

  iree_status_t Download(iree_host_size_t rank, iree_hal_buffer_t* buffer,
                         std::vector<float>* values) {
    const iree_hal_transfer_region_t region = {
        values->size() * sizeof(float), 1, 1};
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {buffer, 0, values->data(), &region},
    };
    return Transfer(rank, download);
  }

  static std::vector<float> MakeInput(iree_host_size_t rank,
                                      iree_host_size_t elements,
                                      int iteration) {
    std::vector<float> values(elements);
    for (iree_host_size_t i = 0; i < elements; ++i) {
      values[i] = 0.25f * static_cast<float>((rank + 1) * (iteration + 1)) +
                  0.001f * static_cast<float>((i * 37) % 251) - 0.125f;
    }
    return values;
  }

  static std::vector<float> SumInputs(
      const std::array<std::vector<float>, kWorld>& inputs) {
    const iree_host_size_t elements = inputs[0].size();
    std::vector<float> expected(elements, 0.0f);
    for (iree_host_size_t i = 0; i < elements; ++i) {
      float sum = inputs[0][i];
      for (iree_host_size_t rank = 1; rank < kWorld; ++rank) {
        sum += inputs[rank][i];
      }
      expected[i] = sum;
    }
    return expected;
  }

  void CheckOutput(iree_host_size_t rank, const std::vector<float>& actual,
                   const std::vector<float>& expected) {
    iree_host_size_t mismatches = 0;
    iree_host_size_t first = 0;
    for (iree_host_size_t i = 0; i < actual.size(); ++i) {
      const float tolerance =
          1e-5f * std::max(1.0f, std::abs(expected[i]));
      if (!std::isfinite(actual[i]) ||
          std::abs(actual[i] - expected[i]) > tolerance) {
        if (!mismatches) first = i;
        ++mismatches;
      }
    }
    ASSERT_EQ(mismatches, 0u)
        << "rank " << rank << " first mismatch " << first << ": "
        << actual[first] << " expected " << expected[first];
  }

  void RunShapes(uint32_t control_bytes, uint32_t slots,
                 iree_device_size_t arena_bytes,
                 const std::vector<Shape>& shapes, bool mix_replays,
                 uint32_t stripe_bytes = 0) {
    if (available_ < kWorld) {
      GTEST_SKIP() << "requires four AMD GPU devices";
    }
    IREE_ASSERT_OK(CreateGroup(control_bytes, slots, stripe_bytes));
    loom_runtime_shared_arena_t* arena = nullptr;
    IREE_ASSERT_OK(CreateArena(arena_bytes, &arena));
    const uint64_t arena_base = loom_runtime_shared_arena_device_address(arena);
    ASSERT_NE(arena_base, 0u);
    ASSERT_GE(loom_runtime_shared_arena_byte_length(arena), arena_bytes);

    const iree_host_size_t shape_count = shapes.size();
    std::vector<std::array<iree_hal_buffer_t*, kWorld>> inputs(shape_count);
    std::vector<std::array<iree_hal_buffer_t*, kWorld>> outputs(shape_count);
    std::vector<std::array<iree_hal_command_buffer_t*, kWorld>> commands(
        shape_count);
    std::array<iree_hal_command_buffer_t*, kWorld> mixed_commands = {};
    const bool test_mixed = mix_replays && shapes[0].elements == 3072;
    for (iree_host_size_t s = 0; s < shape_count; ++s) {
      const iree_device_size_t bytes = shapes[s].elements * sizeof(float);
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        IREE_ASSERT_OK(AllocateBuffers(rank, bytes, &inputs[s][rank]));
        buffers_.push_back(inputs[s][rank]);
        IREE_ASSERT_OK(AllocateBuffers(rank, bytes, &outputs[s][rank]));
        buffers_.push_back(outputs[s][rank]);
      }
    }
    const char* srcdir = std::getenv("TEST_SRCDIR");
    const char* workspace = std::getenv("TEST_WORKSPACE");
    ASSERT_NE(srcdir, nullptr);
    ASSERT_NE(workspace, nullptr);
    const std::string directory =
        std::string(srcdir) + "/" + workspace +
        "/loom/src/loom/tooling/target/amdgpu/serve/testdata/aiter";
    const iree_string_view_t providers[] = {
        IREE_SV("allreduce.loom"),
        IREE_SV("aiter_collective.loom"),
    };
    const iree_string_view_t code_objects[] = {
        IREE_SV("aiter_allreduce_1stage_f32_w4.co"),
        IREE_SV("aiter_allreduce_2stage_f32_w4.co"),
    };
    const loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(directory.c_str()),
        .count = IREE_ARRAYSIZE(providers),
        .values = providers,
        .code_object_count = IREE_ARRAYSIZE(code_objects),
        .code_objects = code_objects,
    };
    for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
      loom_runtime_device_t* device =
          loom_runtime_device_group_at(group_, rank);
      loom_runtime_compilation_report_t report = {};
      loom_runtime_jit_t* jit = nullptr;
      IREE_ASSERT_OK(loom_runtime_device_create_jit(device, &sources, &report,
                                                    &jit));
      jits_.push_back(jit);
      for (iree_host_size_t s = 0; s < shape_count; ++s) {
        IREE_ASSERT_OK(Compile(jit, shapes[s], rank, arena_base, arena_bytes,
                               &commands[s][rank]));
      }
      if (test_mixed) {
        const Shape mixed = {"mixed", 3072, "mixed"};
        IREE_ASSERT_OK(Compile(jit, mixed, rank, arena_base, arena_bytes,
                               &mixed_commands[rank]));
      }
      EXPECT_EQ(report.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 0u);
    }
    for (auto* jit : jits_) loom_runtime_jit_release(jit);
    jits_.clear();

    // Eager dispatch, one shape at a time.
    std::vector<std::vector<float>> expected(shape_count);
    for (iree_host_size_t s = 0; s < shape_count; ++s) {
      const iree_host_size_t elements = shapes[s].elements;
      std::array<std::vector<float>, kWorld> host_inputs;
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        host_inputs[rank] = MakeInput(rank, elements, 0);
        IREE_ASSERT_OK(Upload(rank, inputs[s][rank], host_inputs[rank]));
      }
      expected[s] = SumInputs(host_inputs);
      DrainAll();
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        const iree_hal_buffer_binding_t bindings[] = {
            {inputs[s][rank], 0, elements * sizeof(float)},
            {outputs[s][rank], 0, elements * sizeof(float)},
        };
        uint64_t value = 0;
        IREE_ASSERT_OK(loom_runtime_execution_execute(
            executions_[rank], commands[s][rank],
            {IREE_ARRAYSIZE(bindings), bindings}, &value));
      }
      DrainAll();
      std::array<std::vector<float>, kWorld> actuals;
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        actuals[rank].assign(elements, -1.0f);
        IREE_ASSERT_OK(Download(rank, outputs[s][rank], &actuals[rank]));
      }
      DrainAll();
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        CheckOutput(rank, actuals[rank], expected[s]);
      }
    }

    // Replayed dispatch. Each shape has its own inputs and outputs; the queue
    // alternates shapes so the mixed block counts share signal counters.
    std::vector<std::array<std::vector<float>, kWorld>> replay_inputs(
        shape_count);
    std::vector<std::vector<float>> replay_expected(shape_count);
    for (iree_host_size_t s = 0; s < shape_count; ++s) {
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        replay_inputs[s][rank] =
            MakeInput(rank, shapes[s].elements, 1 + static_cast<int>(s));
        IREE_ASSERT_OK(Upload(rank, inputs[s][rank], replay_inputs[s][rank]));
      }
      replay_expected[s] = SumInputs(replay_inputs[s]);
    }
    DrainAll();
    const size_t replay_count = mix_replays ? 4 : 3;
    for (size_t step = 0; step < replay_count; ++step) {
      for (iree_host_size_t s = 0; s < shape_count; ++s) {
        const iree_host_size_t selected =
            mix_replays ? (s + step) % shape_count : s;
        for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
          const iree_hal_buffer_binding_t bindings[] = {
              {inputs[selected][rank], 0,
               shapes[selected].elements * sizeof(float)},
              {outputs[selected][rank], 0,
               shapes[selected].elements * sizeof(float)},
          };
          uint64_t value = 0;
          IREE_ASSERT_OK(loom_runtime_execution_execute(
              executions_[rank], commands[selected][rank],
              {IREE_ARRAYSIZE(bindings), bindings}, &value));
        }
      }
    }
    DrainAll();
    for (iree_host_size_t s = 0; s < shape_count; ++s) {
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        std::vector<float> actual(shapes[s].elements, -1.0f);
        IREE_ASSERT_OK(Download(rank, outputs[s][rank], &actual));
        DrainAll();
        CheckOutput(rank, actual, replay_expected[s]);
      }
    }

    if (test_mixed) {
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        const iree_hal_buffer_binding_t bindings[] = {
            {inputs[0][rank], 0, 3072 * sizeof(float)},
            {outputs[0][rank], 0, 3072 * sizeof(float)},
        };
        uint64_t value = 0;
        IREE_ASSERT_OK(loom_runtime_execution_execute(
            executions_[rank], mixed_commands[rank],
            {IREE_ARRAYSIZE(bindings), bindings}, &value));
      }
      DrainAll();
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        std::vector<float> actual(3072, -1.0f);
        IREE_ASSERT_OK(Download(rank, outputs[0][rank], &actual));
        DrainAll();
        CheckOutput(rank, actual, replay_expected[0]);
      }
    }

    // Latency of one four-rank call, queued then drained. Reuses the recorded
    // commands, bindings and buffers without allocation.
    for (iree_host_size_t s = 0; s < shape_count; ++s) {
      constexpr int kBatch = 8;
      std::vector<double> samples;
      for (int iteration = 0; iteration < 12; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < kBatch; ++repeat) {
          for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
            const iree_hal_buffer_binding_t bindings[] = {
                {inputs[s][rank], 0, shapes[s].elements * sizeof(float)},
                {outputs[s][rank], 0, shapes[s].elements * sizeof(float)},
            };
            uint64_t value = 0;
            IREE_ASSERT_OK(loom_runtime_execution_execute(
                executions_[rank], commands[s][rank],
                {IREE_ARRAYSIZE(bindings), bindings}, &value));
          }
        }
        DrainAll();
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(end - start)
                              .count() /
                          kBatch);
      }
      std::sort(samples.begin(), samples.end());
      const double median = samples[samples.size() / 2];
      RecordProperty(std::string(shapes[s].name) + "_median_us",
                     static_cast<int>(median * 1000));
      std::cout << shapes[s].name << " elements=" << shapes[s].elements
                << " placed=" << (control_bytes ? "yes" : "no")
                << " batched_us=" << median << std::endl;
    }
  }

  loom_runtime_host_t* host_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
  std::vector<loom_runtime_pool_t*> pools_;
  std::array<iree_hal_pool_t*, kWorld> storages_ = {};
  iree_host_size_t available_ = 0;
  std::vector<std::string> uris_;
  std::vector<loom_runtime_execution_t*> executions_;
  std::vector<iree_hal_command_buffer_t*> commands_;
  std::vector<iree_hal_buffer_t*> buffers_;
  std::vector<loom_runtime_jit_t*> jits_;
};

TEST_F(AiterAllReduceTest, ShapesOnPlacedArena) {
  RunShapes(131072, 2, 16 * 1024 * 1024,
            {{"small", 3072, "small"}, {"large", 393216, "large"}}, true);
}

TEST_F(AiterAllReduceTest, ShapesOnCoherentArena) {
  RunShapes(0, 0, 16 * 1024 * 1024,
            {{"small", 3072, "small"}, {"large", 393216, "large"}}, true);
}

TEST_F(AiterAllReduceTest, ShapesOnStripedArena) {
  RunShapes(2 * 1024 * 1024, 1, 16 * 1024 * 1024,
            {{"small", 3072, "small"}, {"large", 393216, "large"}}, true,
            2 * 1024 * 1024);
}

TEST_F(AiterAllReduceTest, MicrobenchmarkSizes) {
  RunShapes(2 * 1024 * 1024, 1, 16 * 1024 * 1024,
            {{"m16384", 16384, "shape"},
             {"m16388", 16388, "shape"},
             {"m18432", 18432, "shape"},
             {"m24576", 24576, "shape"},
             {"m61440", 61440, "shape"},
             {"m122880", 122880, "shape"},
             {"m245760", 245760, "shape"},
             {"m393216", 393216, "shape"}},
            false, 2 * 1024 * 1024);
}

TEST_F(AiterAllReduceTest, FullChunkStriped64MiB) {
  RunShapes(2 * 1024 * 1024, 1, 64 * 1024 * 1024,
            {{"full", 1572864, "full"}}, false, 8 * 1024 * 1024);
}

TEST_F(AiterAllReduceTest, FullChunkIn64MiB) {
  RunShapes(131072, 2, 64 * 1024 * 1024, {{"full", 1572864, "full"}}, false);
}

}  // namespace
