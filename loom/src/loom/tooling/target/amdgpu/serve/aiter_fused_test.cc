// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
constexpr iree_host_size_t kHidden = 3072;
constexpr iree_host_size_t kGroup = 128;
constexpr iree_host_size_t kMaxRows = 512;
constexpr iree_host_size_t kGroups = kHidden / kGroup;
constexpr float kEpsilon = 1e-5f;

float HalfToFloat(uint16_t bits) {
  const uint32_t sign = (bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1fu;
  const uint32_t mantissa = bits & 0x3ffu;
  uint32_t result = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      result = sign;
    } else {
      uint32_t normalized = mantissa;
      int shift = 0;
      while ((normalized & 0x400u) == 0) {
        normalized <<= 1;
        ++shift;
      }
      normalized &= 0x3ffu;
      const uint32_t exponent32 = 127 - 15 - shift + 1;
      result = sign | (exponent32 << 23) | (normalized << 13);
    }
  } else if (exponent == 0x1fu) {
    result = sign | 0x7f800000u | (mantissa << 13);
  } else {
    result = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &result, sizeof(value));
  return value;
}

class AiterFusedTest : public ::testing::Test {
 protected:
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

  iree_status_t CreateGroup() {
    std::vector<std::string> names(kWorld);
    std::vector<loom_runtime_device_options_t> options(kWorld);
    for (iree_host_size_t i = 0; i < kWorld; ++i) {
      names[i] = "gpu" + std::to_string(i);
      options[i] = {
          .driver = driver_,
          .uri = iree_make_cstring_view(uris_[i].c_str()),
          .name = iree_make_cstring_view(names[i].c_str()),
          .collective_control_bytes = 131072,
          .collective_slots = 2,
      };
    }
    IREE_RETURN_IF_ERROR(loom_runtime_device_group_allocate(
        host_, kWorld, options.data(), iree_allocator_system(), &group_));
    const loom_runtime_pool_options_t pool_options = {
        .elastic = false,
        .weight_slab_size = 16 * 1024 * 1024,
        .state_slab_size = 16 * 1024 * 1024,
        .coherent_system_atomics = true,
    };
    loom_runtime_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(loom_runtime_device_group_create_pool(
        group_, {IREE_SV("shared"), (UINT64_C(1) << kWorld) - 1},
        &pool_options, &pool));
    storage_ = loom_runtime_pool_storage(pool);
    for (iree_host_size_t i = 0; i < kWorld; ++i) {
      loom_runtime_execution_t* execution = nullptr;
      IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
          loom_runtime_device_group_at(group_, i), pool, &execution));
      executions_.push_back(execution);
    }
    return iree_ok_status();
  }

  iree_status_t Allocate(iree_device_size_t bytes, iree_hal_buffer_t** out) {
    IREE_RETURN_IF_ERROR(iree_hal_pool_allocate_buffer(
        storage_, iree_hal_make_pool_reservation_request(bytes, 256),
        iree_infinite_timeout(), out));
    buffers_.push_back(*out);
    return iree_ok_status();
  }

  iree_status_t Compile(loom_runtime_jit_t* jit, iree_host_size_t rows,
                        iree_host_size_t rank, uint64_t arena_base,
                        iree_hal_command_buffer_t** out_command) {
    const std::string rank_value = std::to_string(rank);
    const std::string rows_value = std::to_string(rows);
    const std::string base_value = std::to_string(arena_base);
    const loomc_config_binding_t bindings[] = {
        {loomc_make_cstring_view("fused.rows"),
         loomc_make_cstring_view(rows_value.c_str())},
        {loomc_make_cstring_view("fused.hidden"),
         loomc_make_cstring_view("3072")},
        {loomc_make_cstring_view("fused.group"),
         loomc_make_cstring_view("128")},
        {loomc_make_cstring_view("fused.rank"),
         loomc_make_cstring_view(rank_value.c_str())},
        {loomc_make_cstring_view("fused.world"), loomc_make_cstring_view("4")},
        {loomc_make_cstring_view("fused.epsilon"),
         loomc_make_cstring_view("0.00001")},
        {loomc_make_cstring_view("fused.arena_base"),
         loomc_make_cstring_view(base_value.c_str())},
        {loomc_make_cstring_view("fused.arena_bytes"),
         loomc_make_cstring_view("67108864")},
        {loomc_make_cstring_view("fused.input_offset"),
         loomc_make_cstring_view("0")},
    };
    const loomc_config_options_t config = {
        bindings, IREE_ARRAYSIZE(bindings), {},
        LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    loom_runtime_jit_stage_t* stage = nullptr;
    IREE_RETURN_IF_ERROR(
        loom_runtime_jit_compile(jit, IREE_SV("fused"), &config, &stage));
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, rank);
    const iree_status_t status = loom_runtime_jit_stage_record(
        stage,
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, nullptr, nullptr, out_command);
    loom_runtime_jit_stage_free(stage);
    if (iree_status_is_ok(status)) commands_.push_back(*out_command);
    return status;
  }

  iree_status_t Transfer(iree_host_size_t rank,
                         const iree_hal_transfer_operation_t& op) {
    uint64_t value = 0;
    return loom_runtime_execution_transfer(executions_[rank], 1, &op, &value);
  }

  iree_status_t Upload(iree_host_size_t rank, iree_hal_buffer_t* buffer,
                       const void* data, iree_device_size_t bytes) {
    const iree_hal_transfer_region_t region = {bytes, 1, 1};
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {data, buffer, 0, &region},
    };
    return Transfer(rank, upload);
  }

  iree_status_t Download(iree_host_size_t rank, iree_hal_buffer_t* buffer,
                         void* data, iree_device_size_t bytes) {
    const iree_hal_transfer_region_t region = {bytes, 1, 1};
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {buffer, 0, data, &region},
    };
    return Transfer(rank, download);
  }

  void DrainAll() {
    for (auto* execution : executions_) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    }
  }

  static void MakeInputs(iree_host_size_t rank, iree_host_size_t rows,
                         int seed, std::vector<float>* partial,
                         std::vector<float>* residual) {
    const iree_host_size_t elements = rows * kHidden;
    partial->resize(elements);
    residual->resize(elements);
    for (iree_host_size_t i = 0; i < elements; ++i) {
      const int p =
          static_cast<int>((i * 13 + rank * 17 + seed * 7) % 251) - 125;
      const int r =
          static_cast<int>((i * 29 + rank * 31 + seed * 3) % 197) - 98;
      (*partial)[i] = 0.0125f * static_cast<float>(p);
      (*residual)[i] = 0.01f * static_cast<float>(r);
    }
  }

  static void MakeGamma(std::vector<float>* gamma) {
    gamma->resize(kHidden);
    for (iree_host_size_t i = 0; i < kHidden; ++i) {
      (*gamma)[i] = 0.5f + 0.001f * static_cast<float>(i % 257);
    }
  }

  void CheckRows(const iree_host_size_t rows, iree_host_size_t rank,
                 const std::vector<float>& residual_out,
                 const std::vector<int8_t>& quantized,
                 const std::vector<uint16_t>& scale_bits,
                 const std::array<std::vector<float>, kWorld>& partials,
                 const std::vector<float>& residual,
                 const std::vector<float>& gamma, double* kld_sum,
                 double* kld_max, double* max_scale_rel,
                 iree_host_size_t* max_code_diff) {
    std::vector<float> reduced(rows * kHidden);
    for (iree_host_size_t i = 0; i < rows * kHidden; ++i) {
      float sum = partials[0][i];
      for (iree_host_size_t r = 1; r < kWorld; ++r) sum += partials[r][i];
      reduced[i] = sum;
    }
    for (iree_host_size_t row = 0; row < rows; ++row) {
      const iree_host_size_t base = row * kHidden;
      double square_sum = 0.0;
      for (iree_host_size_t col = 0; col < kHidden; ++col) {
        const float expected = reduced[base + col] + residual[base + col];
        ASSERT_NEAR(residual_out[base + col], expected,
                    1e-5f * std::max(1.0f, std::abs(expected)))
            << "rank " << rank << " row " << row << " col " << col;
        const double x = residual_out[base + col];
        square_sum += x * x;
      }
      const double mean_square =
          square_sum / static_cast<double>(kHidden) + kEpsilon;
      const double factor = 1.0 / std::sqrt(mean_square);
      std::vector<double> normed(kHidden);
      for (iree_host_size_t col = 0; col < kHidden; ++col) {
        normed[col] = static_cast<double>(residual_out[base + col]) * factor *
                      static_cast<double>(gamma[col]);
      }
      for (iree_host_size_t group = 0; group < kGroups; ++group) {
        double largest = 0.0;
        for (iree_host_size_t k = 0; k < kGroup; ++k) {
          largest = std::max(largest, std::abs(normed[group * kGroup + k]));
        }
        const double scale = largest == 0.0 ? 1.0 : largest / 127.0;
        const float actual_scale =
            HalfToFloat(scale_bits[row * kGroups + group]);
        *max_scale_rel =
            std::max(*max_scale_rel,
                     std::abs(static_cast<double>(actual_scale) - scale) /
                         std::max(std::abs(scale), 1e-7));
        for (iree_host_size_t k = 0; k < kGroup; ++k) {
          const iree_host_size_t col = group * kGroup + k;
          const double quotient = normed[col] / scale;
          const double expected =
              std::max(-128.0, std::min(127.0, std::nearbyint(quotient)));
          const int diff = static_cast<int>(
              std::abs(static_cast<double>(quantized[base + col]) - expected));
          *max_code_diff = std::max(*max_code_diff,
                                    static_cast<iree_host_size_t>(diff));
        }
      }
      // Activation distribution divergence of the dequantized int8 row from
      // the unquantized normed row.
      std::vector<double> p(kHidden), q(kHidden);
      double p_max = -1e300;
      double q_max = -1e300;
      for (iree_host_size_t col = 0; col < kHidden; ++col) {
        p[col] = normed[col];
        const auto group = col / kGroup;
        const float scale = HalfToFloat(scale_bits[row * kGroups + group]);
        q[col] = static_cast<double>(quantized[base + col]) *
                 static_cast<double>(scale);
        p_max = std::max(p_max, p[col]);
        q_max = std::max(q_max, q[col]);
      }
      double p_sum = 0.0;
      double q_sum = 0.0;
      for (iree_host_size_t col = 0; col < kHidden; ++col) {
        p[col] = std::exp(p[col] - p_max);
        q[col] = std::exp(q[col] - q_max);
        p_sum += p[col];
        q_sum += q[col];
      }
      double kl = 0.0;
      for (iree_host_size_t col = 0; col < kHidden; ++col) {
        const double pn = p[col] / p_sum;
        const double qn = q[col] / q_sum;
        if (pn > 0.0) kl += pn * std::log(pn / qn);
      }
      *kld_sum += kl;
      *kld_max = std::max(*kld_max, kl);
    }
  }

  loom_runtime_host_t* host_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
  iree_hal_pool_t* storage_ = nullptr;
  iree_host_size_t available_ = 0;
  std::vector<std::string> uris_;
  std::vector<loom_runtime_execution_t*> executions_;
  std::vector<iree_hal_command_buffer_t*> commands_;
  std::vector<iree_hal_buffer_t*> buffers_;
  std::vector<loom_runtime_jit_t*> jits_;
};

TEST_F(AiterFusedTest, FourGpuAccuracyAndKld) {
  if (available_ < kWorld) {
    GTEST_SKIP() << "requires four AMD GPU devices";
  }
  IREE_ASSERT_OK(CreateGroup());
  const iree_device_size_t arena_bytes = 64 * 1024 * 1024;
  loom_runtime_shared_arena_t* arena = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_ensure_shared_arena(
      group_, (UINT64_C(1) << kWorld) - 1, arena_bytes, &arena));
  const uint64_t arena_base = loom_runtime_shared_arena_device_address(arena);
  ASSERT_NE(arena_base, 0u);

  const std::vector<iree_host_size_t> row_values = {1, 32, 512};
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> partial_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> residual_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> residual_out_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> gamma_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> quantized_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_buffer_t*, kWorld>> scale_buffers(
      row_values.size());
  std::vector<std::array<iree_hal_command_buffer_t*, kWorld>> commands(
      row_values.size());
  for (iree_host_size_t s = 0; s < row_values.size(); ++s) {
    const iree_device_size_t elements = row_values[s] * kHidden;
    for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
      IREE_ASSERT_OK(Allocate(elements * sizeof(float),
                              &partial_buffers[s][rank]));
      IREE_ASSERT_OK(Allocate(elements * sizeof(float),
                              &residual_buffers[s][rank]));
      IREE_ASSERT_OK(Allocate(elements * sizeof(float),
                              &residual_out_buffers[s][rank]));
      IREE_ASSERT_OK(Allocate(kHidden * sizeof(float),
                              &gamma_buffers[s][rank]));
      IREE_ASSERT_OK(Allocate(elements, &quantized_buffers[s][rank]));
      IREE_ASSERT_OK(Allocate(row_values[s] * kGroups * sizeof(uint16_t),
                              &scale_buffers[s][rank]));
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
      IREE_SV("fused.loom"),
  };
  const iree_string_view_t code_objects[] = {
      IREE_SV("aiter_fused_ar_norm_int8_g128_f32_w4.co"),
      IREE_SV("aiter_fused_ar_norm_int8_g128_f32_w4_h768.co"),
  };
  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_cstring_view(directory.c_str()),
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
      .code_object_count = IREE_ARRAYSIZE(code_objects),
      .code_objects = code_objects,
  };
  for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
    loom_runtime_device_t* device = loom_runtime_device_group_at(group_, rank);
    loom_runtime_compilation_report_t report = {};
    loom_runtime_jit_t* jit = nullptr;
    IREE_ASSERT_OK(
        loom_runtime_device_create_jit(device, &sources, &report, &jit));
    jits_.push_back(jit);
    for (iree_host_size_t s = 0; s < row_values.size(); ++s) {
      IREE_ASSERT_OK(Compile(jit, row_values[s], rank, arena_base,
                             &commands[s][rank]));
    }
    EXPECT_EQ(report.severities[LOOMC_DIAGNOSTIC_SEVERITY_ERROR], 0u);
  }
  for (auto* jit : jits_) loom_runtime_jit_release(jit);
  jits_.clear();

  double kld_sum = 0.0;
  double kld_max = 0.0;
  double max_scale_rel = 0.0;
  iree_host_size_t max_code_diff = 0;
  iree_host_size_t checked_rows = 0;
  std::vector<float> gamma;
  MakeGamma(&gamma);
  for (iree_host_size_t s = 0; s < row_values.size(); ++s) {
    const iree_host_size_t rows = row_values[s];
    const iree_host_size_t elements = rows * kHidden;
    std::array<std::vector<float>, kWorld> partials;
    std::array<std::vector<float>, kWorld> residuals;
    for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
      MakeInputs(rank, rows, static_cast<int>(s), &partials[rank],
                 &residuals[rank]);
      IREE_ASSERT_OK(Upload(rank, partial_buffers[s][rank],
                            partials[rank].data(), elements * sizeof(float)));
      IREE_ASSERT_OK(Upload(rank, residual_buffers[s][rank],
                            residuals[rank].data(), elements * sizeof(float)));
      IREE_ASSERT_OK(Upload(rank, gamma_buffers[s][rank], gamma.data(),
                            kHidden * sizeof(float)));
    }
    DrainAll();
    for (int repeat = 0; repeat < 2; ++repeat) {
      for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
        const iree_hal_buffer_binding_t bindings[] = {
            {partial_buffers[s][rank], 0, elements * sizeof(float)},
            {residual_buffers[s][rank], 0, elements * sizeof(float)},
            {residual_out_buffers[s][rank], 0, elements * sizeof(float)},
            {gamma_buffers[s][rank], 0, kHidden * sizeof(float)},
            {quantized_buffers[s][rank], 0, elements},
            {scale_buffers[s][rank], 0, rows * kGroups * sizeof(uint16_t)},
        };
        uint64_t value = 0;
        IREE_ASSERT_OK(loom_runtime_execution_execute(
            executions_[rank], commands[s][rank],
            {IREE_ARRAYSIZE(bindings), bindings}, &value));
      }
      DrainAll();
    }
    for (iree_host_size_t rank = 0; rank < kWorld; ++rank) {
      std::vector<float> residual_out(elements);
      std::vector<int8_t> quantized(elements);
      std::vector<uint16_t> scales(rows * kGroups);
      IREE_ASSERT_OK(Download(rank, residual_out_buffers[s][rank],
                              residual_out.data(), elements * sizeof(float)));
      IREE_ASSERT_OK(Download(rank, quantized_buffers[s][rank],
                              quantized.data(), elements));
      IREE_ASSERT_OK(Download(rank, scale_buffers[s][rank], scales.data(),
                              rows * kGroups * sizeof(uint16_t)));
      DrainAll();
      CheckRows(rows, rank, residual_out, quantized, scales, partials,
                residuals[rank], gamma, &kld_sum, &kld_max, &max_scale_rel,
                &max_code_diff);
      checked_rows += rows;
    }
  }
  const double mean_kld = kld_sum / static_cast<double>(checked_rows);
  RecordProperty("max_code_diff", static_cast<int>(max_code_diff));
  RecordProperty("max_scale_rel", static_cast<int>(max_scale_rel * 1e9));
  RecordProperty("mean_activation_kld", static_cast<int>(mean_kld * 1e9));
  RecordProperty("max_activation_kld", static_cast<int>(kld_max * 1e9));
  std::cout << "fused ranked rows=" << checked_rows
            << " max_code_diff=" << max_code_diff
            << " max_scale_rel=" << max_scale_rel
            << " mean_activation_kld=" << mean_kld
            << " max_activation_kld=" << kld_max << std::endl;
  EXPECT_LE(max_code_diff, 1u);
  EXPECT_LE(max_scale_rel, 2e-3);
}

}  // namespace
