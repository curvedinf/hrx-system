// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Invoke the external AITER packed Q8_0 kernel with its GS128 arithmetic.
// The original Q8_0 dot and the requantized dot have separate CPU oracles.
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int launch_packed(const int8_t*, const float*, const uint8_t*,
                             const uint8_t*, const float*, const float*,
                             const uint8_t*, float*, int, int, int, int, int,
                             int, int, int, int, hipStream_t);
extern "C" int launch_gemm_a8w8_m16(const void*, const void*, const float*,
                                    const float*, void*, void*, int, int, int,
                                    int, int, int, void*);

#define HIP_CHECK(call)                                             \
  do {                                                              \
    hipError_t error = static_cast<hipError_t>(call);               \
    if (error != hipSuccess) {                                      \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error)); \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

namespace {
struct Block {
  __half scale;
  int8_t codes[32];
};
static_assert(sizeof(Block) == 34);

template <typename T>
T* upload(const std::vector<T>& data, int copies = 1) {
  T* result;
  const auto bytes = data.size() * sizeof(T);
  HIP_CHECK(hipMalloc(&result, bytes * copies));
  for (int i = 0; i < copies; ++i) {
    HIP_CHECK(hipMemcpy(result + i * data.size(), data.data(), bytes,
                        hipMemcpyHostToDevice));
  }
  return result;
}

void measure(int m, int n, int k, int split) {
  // The first activation and every packed block match q8_reference.hip.
  // Alternate signs for additional rows. All input scales are dyadic fractions.
  const int groups = k / 128;
  const int mt = m <= 16 || n <= 512 ? 1 : 2;
  const float sx = 1.0f / 8;
  const float sw = 1.0f / 32;
  std::vector<int8_t> x(m * k);
  std::vector<Block> weights(n * (k / 32));
  std::vector<int8_t> shuffled(split ? n * k : 0);
  std::vector<float> expected(n);
  for (int r = 0; r < m; ++r) {
    for (int i = 0; i < k; ++i) {
      x[r * k + i] = (i * 17 % 15 - 7) * (r % 2 ? -1 : 1);
    }
  }
  double squared = 0, worst = 0, signal = 0;
  for (int r = 0; r < n; ++r) {
    double original = 0;
    int sum = 0;
    for (int i = 0; i < k / 32; ++i) {
      Block& block = weights[r * (k / 32) + i];
      const float scale = (1 + ((r + i) % 4)) / 128.0f;
      block.scale = __float2half(scale);
      for (int j = 0; j < 32; ++j) {
        int v = ((r * 31 + i * 13 + j * 73) % 256) - 128;
        block.codes[j] = v;
        int activation = x[32 * i + j];
        original += double(activation) * sx * v * scale;
        // Round nearest, ties to even. Four consecutive 32-weight blocks
        // share the largest of their four scales after requantization.
        const int rounded = static_cast<int>(std::nearbyint(v * scale / sw));
        if (split) {
          // Store each group of four bytes in the lane that consumes its
          // MFMA B fragment. Preshuffling is outside the timed interval.
          const int col = 32 * i + j;
          const int tile = (r / 16) * (k / 16) + col / 16;
          const int lane = (col % 16) / 4 * 16 + r % 16;
          shuffled[(tile * 64 + lane) * 4 + col % 4] = rounded;
        }
        sum += activation * rounded;
      }
    }
    expected[r] = sum * sx * sw;
    if (split) {
      expected[r] = static_cast<float>(hip_bfloat16(expected[r]));
    }
    double error = expected[r] - original;
    squared += error * error;
    signal += original * original;
    worst = std::max(worst, std::abs(error));
  }
  const int ring =
      std::min<size_t>(64, 1 + (128u << 20) / (weights.size() * sizeof(Block)));
  auto* w = split ? nullptr : upload(weights, ring);
  auto* wp = split ? upload(shuffled, ring) : nullptr;
  auto* xdev = upload(x);
  auto* xs = upload(std::vector<float>(m * groups, sx));
  auto* ws = upload(std::vector<float>(n * groups, sw));
  float* y;
  HIP_CHECK(hipMalloc(&y, m * n * sizeof(float)));
  hip_bfloat16* y16 = nullptr;
  if (split) {
    HIP_CHECK(hipMalloc(&y16, m * n * sizeof(hip_bfloat16)));
  }
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  auto launch = [&](int copy) {
    if (split) {
      HIP_CHECK(launch_gemm_a8w8_m16(xdev, wp + copy * shuffled.size(), xs, ws,
                                     y16, y, m, n, k, 16, split == 1 ? 32 : 64,
                                     split, nullptr));
      return;
    }
    auto* packed = reinterpret_cast<uint8_t*>(w + copy * weights.size());
    HIP_CHECK(launch_packed(xdev, xs, packed, nullptr, nullptr, ws, nullptr, y,
                            m, n, k, 0, k, 0, 1, mt, 1, nullptr));
  };
  auto verify = [&]() {
    std::vector<float> out(m * n);
    if (split) {
      std::vector<hip_bfloat16> rounded(m * n);
      HIP_CHECK(hipMemcpy(rounded.data(), y16, m * n * sizeof(hip_bfloat16),
                          hipMemcpyDeviceToHost));
      for (int i = 0; i < m * n; ++i) {
        out[i] = static_cast<float>(rounded[i]);
      }
    } else {
      HIP_CHECK(hipMemcpy(out.data(), y, m * n * sizeof(float),
                          hipMemcpyDeviceToHost));
    }
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        float ref = (r % 2 ? -1 : 1) * expected[c];
        if (out[r * n + c] != ref) {
          fprintf(stderr,
                  "M=%d N=%d K=%d element %d,%d got %.9g expected %.9g\n", m, n,
                  k, r, c, out[r * n + c], ref);
          std::exit(2);
        }
      }
    }
  };
  for (int copies : {1, ring}) {
    HIP_CHECK(hipMemset(y, 0xff, m * n * sizeof(float)));
    if (split) {
      HIP_CHECK(hipMemset(y16, 0xff, m * n * sizeof(hip_bfloat16)));
    }
    launch(0);
    verify();
    const int batch = m == 1 ? 64 : 8;
    std::vector<float> elapsed;
    for (int t = 0; t < 13; ++t) {
      HIP_CHECK(hipEventRecord(start));
      for (int i = 0; i < batch; ++i) {
        launch((t * batch + i) % copies);
      }
      HIP_CHECK(hipEventRecord(stop));
      HIP_CHECK(hipEventSynchronize(stop));
      float ms;
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      if (t) {
        elapsed.push_back(ms * 1000 / batch);
      }
    }
    verify();
    std::sort(elapsed.begin(), elapsed.end());
    printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.9g,%.9g\n",
           split ? "preshuffled-bf16" : "packed-f32", m, k, n,
           split ? 16 : 16 * mt, split ? (split == 1 ? 32 : 64) : 128,
           split ? split : 1, copies, batch, 0.5 * (elapsed[5] + elapsed[6]),
           worst, std::sqrt(squared / signal));
    fflush(stdout);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(y));
  if (split) {
    HIP_CHECK(hipFree(wp));
    HIP_CHECK(hipFree(y16));
  } else {
    HIP_CHECK(hipFree(w));
  }
  HIP_CHECK(hipFree(xdev));
  HIP_CHECK(hipFree(xs));
  HIP_CHECK(hipFree(ws));
}
}  // namespace

int main() {
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  fprintf(stderr, "%s %s\n", props.name, props.gcnArchName);
  printf(
      "implementation,M,K,N,tile_m,tile_n,split_k,matrices,batch,median_us,max_"
      "abs_vs_q8,relative_l2_vs_q8\n");
  for (auto [k, n] : {std::pair{5120, 5},
                      {3072, 24},
                      {3072, 768},
                      {768, 3072},
                      {3072, 4096},
                      {4096, 3072},
                      {3072, 12288},
                      {12288, 3072}}) {
    for (int m : {1, 16, 512}) {
      if (m > 1 && !(k == 3072 && (n == 768 || n == 4096))) {
        continue;
      }
      measure(m, n, k, 0);
      if (n % 32 == 0) {
        measure(m, n, k, 1);
      }
      if (n % 64 == 0 && k % 512 == 0) {
        measure(m, n, k, 4);
      }
    }
  }
}
