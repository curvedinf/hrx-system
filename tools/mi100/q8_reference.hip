// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Standalone HIP reference for packed blocks of 32 signed bytes with a
// little-endian binary16 scale. One activation vector serves all output rows.
// A ring of matrices distinguishes weight streaming from repeated execution.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                              \
  do {                                                               \
    hipError_t error = (call);                                       \
    if (error != hipSuccess) {                                       \
      fprintf(stderr, "%s failed at %d\n", hipGetErrorString(error), \
              __LINE__);                                             \
      exit(1);                                                       \
    }                                                                \
  } while (0)

struct Block {
  __half scale;
  signed char codes[32];
};
static_assert(sizeof(Block) == 34);

template <int Rows, int Waves>
__global__ void project(const Block* __restrict__ weights,
                        const float4* __restrict__ x, float* __restrict__ out,
                        int blocks, int columns) {
  const int row = blockIdx.x * Rows;
  const int lane = threadIdx.x % 64;
  const int wave = threadIdx.x / 64;
  float sums[Rows] = {};
  for (int i = threadIdx.x; i < blocks * 8; i += 64 * Waves) {
    float4 v = x[i];
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      if (row + j >= columns) {
        continue;
      }
      const Block& b = weights[(row + j) * blocks + i / 8];
      const signed char* p = b.codes + (i % 8) * 4;
      float value = p[0] * v.x;
      value = fmaf(p[1], v.y, value);
      value = fmaf(p[2], v.z, value);
      value = fmaf(p[3], v.w, value);
      sums[j] += value * __half2float(b.scale);
    }
  }
  __shared__ float partial[Waves][Rows];
#pragma unroll
  for (int j = 0; j < Rows; ++j) {
    for (int d = 32; d > 0; d /= 2) {
      sums[j] += __shfl_xor(sums[j], d, 64);
    }
    if constexpr (Waves == 1) {
      if (!lane && row + j < columns) {
        out[row + j] = sums[j];
      }
    } else if (!lane) {
      partial[wave][j] = sums[j];
    }
  }
  if constexpr (Waves > 1) {
    __syncthreads();
    if (threadIdx.x < Rows && row + threadIdx.x < columns) {
      float result = 0;
      for (int i = 0; i < Waves; ++i) {
        result += partial[i][threadIdx.x];
      }
      out[row + threadIdx.x] = result;
    }
  }
}

template <typename Launch>
double time_projection(Launch launch, float* y, int k, int n,
                       const std::vector<float>& oracle) {
  HIP_CHECK(hipMemset(y, 0xff, size_t(n) * sizeof(float)));
  launch(0);
  HIP_CHECK(hipGetLastError());
  std::vector<float> results(n);
  auto verify = [&]() {
    HIP_CHECK(
        hipMemcpy(results.data(), y, n * sizeof(float), hipMemcpyDeviceToHost));
    if (memcmp(results.data(), oracle.data(), n * sizeof(float))) {
      fprintf(stderr, "Q8 oracle mismatch, K=%d N=%d\n", k, n);
      exit(2);
    }
  };
  verify();
  hipEvent_t start, end;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&end));
  std::vector<float> durations;
  for (int trial = 0; trial < 13; ++trial) {
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < 64; ++i) {
      launch(i);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(end));
    HIP_CHECK(hipEventSynchronize(end));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, start, end));
    if (trial) {
      durations.push_back(ms * 1000 / 64);
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(end));
  verify();
  std::sort(durations.begin(), durations.end());
  return (durations[5] + durations[6]) / 2;
}

template <int Rows, int Waves>
void measure(const Block* w, const float4* x, float* y, int k, int n, int ring,
             const std::vector<float>& oracle, bool compare) {
  const size_t blocks = size_t(k / 32) * n;
  auto launch = [&](int i) {
    project<Rows, Waves><<<(n + Rows - 1) / Rows, 64 * Waves>>>(
        w + (i % ring) * blocks, x, y, k / 32, n);
  };
  const double us = time_projection(launch, y, k, n, oracle);
  if (compare) {
    printf("hip,0,");
  }
  printf("%d,%d,%d,%d,%d,%.3f,%.2f\n", k, n, Rows, Waves, ring, us,
         blocks * sizeof(Block) / (us * 1000));
}

// q8_products.py checks the bindings, required launch dimensions, and
// argument layout before emitting the two launch lists.
struct Product {
  hipModule_t module;
  hipFunction_t function;
  int grid;

  void load(std::ifstream& launches, const char* directory, int k, int n) {
    std::string name;
    int width, columns;
    if (!(launches >> width >> columns >> grid >> name) || width != k ||
        columns != n || grid < 1 || grid > n) {
      fprintf(stderr, "invalid Q8 launch list for K=%d N=%d\n", k, n);
      exit(3);
    }
    const auto path = std::string(directory) + "/k" + std::to_string(k) + "_n" +
                      std::to_string(n) + ".hsaco";
    HIP_CHECK(hipModuleLoad(&module, path.c_str()));
    HIP_CHECK(hipModuleGetFunction(&function, module, name.c_str()));
  }

  void measure(int leg, Block* w, float4* x, float* y, int* count, int k, int n,
               int ring, const std::vector<float>& oracle) const {
    const int blocks = k / 32 * n;
    int bytes = blocks * sizeof(Block);
    auto launch = [&](int i) {
      Block* window = w + (i % ring) * blocks;
      void* args[] = {&k, &n, &bytes, &count, &x, &window, &y};
      HIP_CHECK(hipModuleLaunchKernel(function, grid, 1, 1, 256, 1, 1, 0,
                                      nullptr, args, nullptr));
    };
    const double us = time_projection(launch, y, k, n, oracle);
    // The Loom grid may have a partial tail. Retain grid_x in resources.csv.
    printf("%s,%d,%d,%d,,4,%d,%.3f,%.2f\n",
           leg == 0 || leg == 3 ? "control" : "candidate", leg, k, n, ring, us,
           bytes / (us * 1000));
  }
};

int main(int argc, char** argv) {
  if (argc != 1 && argc != 3) {
    fprintf(stderr, "usage: q8-reference [control_dir candidate_dir]\n");
    return 1;
  }
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  if (props.warpSize != 64) {
    return 1;
  }
  fprintf(stderr, "%s %s\n", props.name, props.gcnArchName);
  const bool compare = argc == 3;
  std::ifstream launches[2];
  int* count = nullptr;
  if (compare) {
    for (int arm = 0; arm < 2; ++arm) {
      launches[arm].open(std::string(argv[1 + arm]) + "/launches.txt");
    }
    int control[3] = {1, 0, 0};
    HIP_CHECK(hipMalloc(&count, sizeof(control)));
    HIP_CHECK(
        hipMemcpy(count, control, sizeof(control), hipMemcpyHostToDevice));
    printf("implementation,leg,");
  }
  printf("K,N,rows,waves,matrices,median_us,weight_GB_s\n");
  for (auto [k, n] : {std::pair{5120, 5},
                      {3072, 24},
                      {3072, 768},
                      {768, 3072},
                      {3072, 4096},
                      {4096, 3072},
                      {3072, 12288},
                      {12288, 3072}}) {
    std::vector<Block> w(size_t(k / 32) * n);
    std::vector<float> x(k), oracle(n);
    // Dyadic data makes every partial sum exactly representable for these
    // dimensions. The host uses scalar double and reads the encoded scale.
    for (int i = 0; i < k; ++i) {
      x[i] = float((i * 17 % 15) - 7) / 8;
    }
    for (int r = 0; r < n; ++r) {
      double sum = 0;
      for (int i = 0; i < k / 32; ++i) {
        Block& b = w[r * (k / 32) + i];
        b.scale = __float2half((1 + ((r + i) % 4)) / 128.0f);
        for (int j = 0; j < 32; ++j) {
          b.codes[j] = ((r * 31 + i * 13 + j * 73) % 256) - 128;
          sum += double(x[i * 32 + j]) * b.codes[j] * __half2float(b.scale);
        }
      }
      oracle[r] = float(sum);
    }
    Block* weights;
    float4* activation;
    float* output;
    const size_t bytes = w.size() * sizeof(Block);
    const int ring = std::min<size_t>(64, 1 + (128u << 20) / bytes);
    HIP_CHECK(hipMalloc(&weights, ring * bytes));
    HIP_CHECK(hipMalloc(&activation, k * sizeof(float)));
    HIP_CHECK(hipMalloc(&output, n * sizeof(float)));
    HIP_CHECK(hipMemcpy(activation, x.data(), k * sizeof(float),
                        hipMemcpyHostToDevice));
    for (int i = 0; i < ring; ++i) {
      HIP_CHECK(hipMemcpy(weights + i * w.size(), w.data(), bytes,
                          hipMemcpyHostToDevice));
    }
    Product products[2];
    if (compare) {
      for (int arm = 0; arm < 2; ++arm) {
        products[arm].load(launches[arm], argv[1 + arm], k, n);
      }
    }
    for (int copies : {1, ring}) {
      measure<1, 1>(weights, activation, output, k, n, copies, oracle, compare);
      measure<2, 1>(weights, activation, output, k, n, copies, oracle, compare);
      measure<4, 1>(weights, activation, output, k, n, copies, oracle, compare);
      measure<1, 4>(weights, activation, output, k, n, copies, oracle, compare);
      measure<4, 4>(weights, activation, output, k, n, copies, oracle, compare);
      if (compare) {
        for (int leg = 0; leg < 4; ++leg) {
          const int arm = leg == 1 || leg == 2;
          products[arm].measure(leg, weights, activation, output, count, k, n,
                                copies, oracle);
        }
      }
    }
    if (compare) {
      for (Product& product : products) {
        HIP_CHECK(hipModuleUnload(product.module));
      }
    }
    HIP_CHECK(hipFree(weights));
    HIP_CHECK(hipFree(activation));
    HIP_CHECK(hipFree(output));
  }
  if (compare) {
    HIP_CHECK(hipFree(count));
  }
}
