// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Standalone TP4 reference. Include the external project's HIPified headers
// from its build tree. No vLLM kernel code is compiled into Loom.
#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "custom_all_reduce_hip.cuh"

#define HIP_CHECK(call)                                             \
  do {                                                              \
    hipError_t error = (call);                                      \
    if (error != hipSuccess) {                                      \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error)); \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

namespace {
constexpr int kRanks = 4;
constexpr int kThreads = 512;
constexpr int kBatches = 12;
constexpr int kCalls = 8;
constexpr int kCapacity = 393216;
constexpr size_t kArenaBytes = 16u << 20;
constexpr int kPack = vllm::packed_t<float>::P::size;
static_assert(kPack == 4);

struct Rank {
  hipStream_t stream;
  hipEvent_t start, stop;
  vllm::RankData* bindings;
  vllm::Signal* signal;
  float *input, *output;
  hipModule_t module[2];
  hipFunction_t kernel[2];
  void* arena;
  std::array<float, kBatches> us;
};

void allocate(int rank, Rank& r) {
  HIP_CHECK(hipSetDevice(rank));
  for (int peer = 0; peer < kRanks; ++peer) {
    if (peer == rank) {
      continue;
    }
    int available = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&available, rank, peer));
    if (!available) {
      std::exit(2);
    }
    HIP_CHECK(hipDeviceEnablePeerAccess(peer, 0));
  }
  HIP_CHECK(hipStreamCreateWithFlags(&r.stream, hipStreamNonBlocking));
  HIP_CHECK(hipEventCreate(&r.start));
  HIP_CHECK(hipEventCreate(&r.stop));
  HIP_CHECK(hipMalloc(&r.bindings, sizeof(vllm::RankData)));
  HIP_CHECK(
      hipExtMallocWithFlags(reinterpret_cast<void**>(&r.signal),
                            sizeof(vllm::Signal) + kCapacity * sizeof(float),
                            hipDeviceMallocUncached));
  HIP_CHECK(hipMalloc(&r.input, kCapacity * sizeof(float)));
  HIP_CHECK(hipMalloc(&r.output, kCapacity * sizeof(float)));
}

// Dyadic values keep every intermediate exact. Change the input on every
// batch to distinguish stale publications from numerically correct results.
float value(int rank, int i, int trial) {
  return ((i * (13 + rank * 2) + 31 * trial + 47 * rank) % 251 - 125) / 32.0f;
}

enum class Algorithm { OneStage, TwoStage, Loom };

void run(Rank& r, int rank, int n, Algorithm algorithm, int blocks, int threads,
         vllm::RankSignals peers, std::barrier<>& ready) {
  HIP_CHECK(hipSetDevice(rank));
  std::vector<float> input(n), output(n);
  HIP_CHECK(hipMemsetAsync(r.signal, 0, sizeof(vllm::Signal), r.stream));
  for (int trial = 0; trial < kBatches + 3; ++trial) {
    for (int i = 0; i < n; ++i) {
      input[i] = value(rank, i, trial);
    }
    HIP_CHECK(hipMemcpyAsync(r.input, input.data(), n * sizeof(float),
                             hipMemcpyHostToDevice, r.stream));
    HIP_CHECK(hipMemsetAsync(r.output, 0xff, n * sizeof(float), r.stream));
    HIP_CHECK(hipStreamSynchronize(r.stream));
    ready.arrive_and_wait();
    HIP_CHECK(hipEventRecord(r.start, r.stream));
    for (int i = 0; i < kCalls; ++i) {
      if (algorithm == Algorithm::Loom) {
        int world = kRanks;
        uint64_t bytes = kArenaBytes, offset = 0;
        void* args[] = {&n,       &rank,  &world,  &r.input, &r.output,
                        &r.arena, &bytes, &offset, &offset};
        HIP_CHECK(hipModuleLaunchKernel(r.kernel[n > 3072], blocks, 1, 1,
                                        threads, 1, 1, 0, r.stream, args,
                                        nullptr));
      } else if (algorithm == Algorithm::TwoStage) {
        vllm::cross_device_reduce_2stage<float, kRanks>
            <<<blocks, kThreads, 0, r.stream>>>(r.bindings, peers, r.signal,
                                                r.output, rank, n / kPack);
      } else {
        vllm::cross_device_reduce_1stage<float, kRanks>
            <<<blocks, kThreads, 0, r.stream>>>(r.bindings, peers, r.signal,
                                                r.output, rank, n / kPack);
      }
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(r.stop, r.stream));
    HIP_CHECK(hipEventSynchronize(r.stop));
    if (trial >= 3) {
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, r.start, r.stop));
      r.us[trial - 3] = ms * 1000 / kCalls;
    }
    HIP_CHECK(hipMemcpy(output.data(), r.output, n * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      double expected = 0;
      for (int peer = 0; peer < kRanks; ++peer) {
        expected += value(peer, i, trial);
      }
      if (output[i] != expected) {
        fprintf(stderr, "rank=%d trial=%d i=%d %.9g expected %.9g\n", rank,
                trial, i, output[i], expected);
        std::exit(3);
      }
    }
    // All ranks must finish gathering before inputs are overwritten.
    ready.arrive_and_wait();
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(
        stderr,
        "usage: collective-reference allreduce.hsaco allreduce_large.hsaco\n");
    return 1;
  }
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  if (count != kRanks) {
    return 1;
  }
  Rank ranks[kRanks] = {};
  void* arena = nullptr;
  HIP_CHECK(hipHostMalloc(
      &arena, kArenaBytes,
      hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
  vllm::RankData buffers = {};
  vllm::RankSignals pointers = {};
  for (int i = 0; i < kRanks; ++i) {
    allocate(i, ranks[i]);
    buffers.ptrs[i] = ranks[i].input;
    pointers.signals[i] = ranks[i].signal;
  }
  for (int i = 0; i < kRanks; ++i) {
    HIP_CHECK(hipSetDevice(i));
    HIP_CHECK(hipHostGetDevicePointer(&ranks[i].arena, arena, 0));
    for (int j = 0; j < 2; ++j) {
      HIP_CHECK(hipModuleLoad(&ranks[i].module[j], argv[j + 1]));
      HIP_CHECK(hipModuleGetFunction(
          &ranks[i].kernel[j], ranks[i].module[j],
          j ? "llm.collective.allreduce_large" : "llm.collective.allreduce"));
    }
    HIP_CHECK(hipMemcpy(ranks[i].bindings, &buffers, sizeof(buffers),
                        hipMemcpyHostToDevice));
  }
  printf(
      "elements,implementation,leg,blocks,threads,batch,rank0_us,rank1_us,"
      "rank2_us,rank3_"
      "us,slowest_us\n");
  std::barrier ready(kRanks);
  for (int n : {3072, 49152, 393216}) {
    constexpr Algorithm order[] = {Algorithm::OneStage, Algorithm::TwoStage,
                                   Algorithm::Loom,     Algorithm::Loom,
                                   Algorithm::TwoStage, Algorithm::OneStage};
    int leg = 0;
    for (Algorithm algorithm : order) {
      const bool loom = algorithm == Algorithm::Loom;
      const char* label = loom                               ? "loom-coherent"
                          : algorithm == Algorithm::OneStage ? "vllm-one"
                                                             : "vllm-two";
      int blocks = loom ? (n == 3072 ? 1 : 64)
                        : std::min(vllm::defaultBlockLimit,
                                   (n / kPack + kThreads - 1) / kThreads);
      int threads = loom ? (n == 3072 ? 1024 : 256) : kThreads;
      memset(arena, 0, kArenaBytes);
      std::thread workers[kRanks];
      for (int i = 0; i < kRanks; ++i) {
        workers[i] = std::thread(run, std::ref(ranks[i]), i, n, algorithm,
                                 blocks, threads, pointers, std::ref(ready));
      }
      for (auto& worker : workers) {
        worker.join();
      }
      for (int b = 0; b < kBatches; ++b) {
        float slowest = 0;
        printf("%d,%s,%d,%d,%d,%d", n, label, leg, blocks, threads, b);
        for (const auto& rank : ranks) {
          slowest = std::max(slowest, rank.us[b]);
          printf(",%.4f", rank.us[b]);
        }
        printf(",%.4f\n", slowest);
      }
      fflush(stdout);
      ++leg;
    }
  }
  for (int i = 0; i < kRanks; ++i) {
    HIP_CHECK(hipSetDevice(i));
    Rank& r = ranks[i];
    for (auto module : r.module) {
      HIP_CHECK(hipModuleUnload(module));
    }
    HIP_CHECK(hipFree(r.output));
    HIP_CHECK(hipFree(r.input));
    HIP_CHECK(hipFree(r.signal));
    HIP_CHECK(hipFree(r.bindings));
    HIP_CHECK(hipEventDestroy(r.start));
    HIP_CHECK(hipEventDestroy(r.stop));
    HIP_CHECK(hipStreamDestroy(r.stream));
  }
  HIP_CHECK(hipHostFree(arena));
}
