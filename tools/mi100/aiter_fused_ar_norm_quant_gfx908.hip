// Copyright 2026 The IREE Authors
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Loom-ABI adapter for int8-aiter's fused all-reduce, residual add, RMSNorm
// and per-group INT8 quantization (group 128), for FP32 hidden rows of 3,072
// elements on gfx908. The Signal layout, system-scope start/end barriers and
// packed reduction order follow int8-aiter at c196c597f7
// (csrc/include/custom_all_reduce.cuh). Inputs are staged into the shared
// collective arena at 2 MiB, two-stage partials follow, and the coherent
// signal tail lives at align_up(arena_bytes, 4096).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxBlocks = 80;
constexpr int kWorld = 4;
constexpr int kHidden = 3072;
constexpr int kPacksPerRow = kHidden / 4;
constexpr int kSegmentPacks = kPacksPerRow / kWorld;
constexpr int kGroups = kHidden / 128;
constexpr int kThreadsPerGroup = 128 / 4;
constexpr int kThreads = kPacksPerRow;
constexpr uint64_t kSignalAlignment = 4096;
constexpr uint64_t kInputOffset = 2ull * 1024 * 1024;
constexpr uint64_t kTmpFloor = 10ull * 1024 * 1024;

struct alignas(128) Signal {
  alignas(128) uint32_t start[kMaxBlocks][8];
  alignas(128) uint32_t end[kMaxBlocks][8];
  alignas(128) uint32_t flag[kMaxBlocks];
};

struct alignas(16) RankSignals {
  Signal* signals[8];
};

struct alignas(16) Pack4 {
  float value[4];
};

struct alignas(16) Pack4i8 {
  int8_t value[4];
};

__device__ __forceinline__ uint32_t load_acquire_system(
    const uint32_t* addr) {
  return __scoped_atomic_load_n(addr, __ATOMIC_ACQUIRE,
                                __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void store_release_system(uint32_t* addr,
                                                     uint32_t value) {
  __scoped_atomic_store_n(addr, value, __ATOMIC_RELEASE,
                          __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void store_relaxed_system(uint32_t* addr,
                                                     uint32_t value) {
  __scoped_atomic_store_n(addr, value, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
}

template <int kRanks>
__device__ __forceinline__ void start_sync(const RankSignals& signals,
                                           Signal* self, int rank) {
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < kRanks) {
    store_release_system(&signals.signals[threadIdx.x]->start[blockIdx.x][rank],
                         flag);
    while (__scoped_atomic_load_n(&self->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_DEVICE) < flag) {
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self->flag[blockIdx.x] = flag;
  }
}

template <int kRanks, bool kFinal = false>
__device__ __forceinline__ void end_sync(const RankSignals& signals,
                                         Signal* self, int rank) {
  __syncthreads();
  if constexpr (!kFinal) {
    __threadfence_system();
  }
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < kRanks) {
    if constexpr (kFinal) {
      store_relaxed_system(&signals.signals[threadIdx.x]->end[blockIdx.x][rank],
                           flag);
      while (__scoped_atomic_load_n(&self->end[blockIdx.x][threadIdx.x],
                                    __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_DEVICE) < flag) {
      }
    } else {
      store_release_system(&signals.signals[threadIdx.x]->end[blockIdx.x][rank],
                           flag);
      while (__scoped_atomic_load_n(&self->end[blockIdx.x][threadIdx.x],
                                    __ATOMIC_ACQUIRE,
                                    __MEMORY_SCOPE_DEVICE) < flag) {
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self->flag[blockIdx.x] = flag;
  }
}

__device__ __forceinline__ Signal* signal_base(uint64_t arena_base,
                                               uint64_t arena_bytes) {
  const uint64_t offset =
      (arena_bytes + kSignalAlignment - 1) & ~(kSignalAlignment - 1);
  return reinterpret_cast<Signal*>(arena_base + offset);
}

__device__ __forceinline__ RankSignals make_signals(Signal* base) {
  RankSignals signals;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    signals.signals[r] = base + r;
  }
  return signals;
}

extern __shared__ float warp_sums[];

__device__ __forceinline__ float block_sum(float value) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset, 32);
  }
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    float total = lane < (kThreads / 32) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total += __shfl_xor(total, offset, 32);
    }
    if (lane == 0) {
      warp_sums[0] = total;
    }
  }
  __syncthreads();
  const float result = warp_sums[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ float group_absmax(float value) {
#pragma unroll
  for (int offset = kThreadsPerGroup / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor(value, offset, kThreadsPerGroup);
    value = value > other ? value : other;
  }
  return value;
}

}  // namespace

extern "C" __global__ __launch_bounds__(768, 1)
void aiter_fused_ar_norm_int8_g128_f32_w4(
    const float* __restrict__ input, const float* __restrict__ residual_in,
    float* __restrict__ residual_out, const float* __restrict__ gamma,
    int8_t* __restrict__ quantized, __half* __restrict__ scales,
    uint64_t arena_base, uint64_t arena_bytes, uint64_t input_offset,
    int64_t elements, float epsilon, int64_t rank_arg) {
  const int64_t packs = elements / 4;
  const int64_t part = packs / kWorld;
  const int64_t rows = elements / kHidden;
  const Pack4* source = reinterpret_cast<const Pack4*>(
      reinterpret_cast<const char*>(input) + input_offset);
  Pack4* slices = reinterpret_cast<Pack4*>(arena_base + kInputOffset);
  const uint64_t input_end =
      kInputOffset + static_cast<uint64_t>(kWorld) * packs * sizeof(Pack4);
  const uint64_t aligned_end =
      (input_end + kSignalAlignment - 1) & ~(kSignalAlignment - 1);
  const uint64_t tmp_offset =
      aligned_end > kTmpFloor ? aligned_end : kTmpFloor;
  Pack4* tmps = reinterpret_cast<Pack4*>(arena_base + tmp_offset);
  Signal* base = signal_base(arena_base, arena_bytes);
  const int rank = static_cast<int>(rank_arg);
  const RankSignals signals = make_signals(base);
  Signal* self = base + rank;
  Pack4* my_slice = slices + static_cast<uint64_t>(rank) * packs;
  Pack4* my_tmp = tmps + static_cast<uint64_t>(rank) * part;
  const int tid = static_cast<int>(threadIdx.x);
  const int block = static_cast<int>(blockIdx.x);
  const int grid = static_cast<int>(gridDim.x);

  // Every block stages the full rank slice for the rows it owns and publishes
  // the copy before any peer reads it.
  for (int64_t row = block; row < rows; row += grid) {
    my_slice[row * kPacksPerRow + tid] = source[row * kPacksPerRow + tid];
  }
  __threadfence_system();
  __syncthreads();
  start_sync<kWorld>(signals, self, rank);

  // Each rank reduces its column segment of every owned row into its own
  // partial buffer. Segment boundaries are per row, so the barrier below is
  // both sufficient and local to this block index.
  if (tid < kSegmentPacks) {
    const int64_t column = static_cast<int64_t>(rank) * kSegmentPacks + tid;
    for (int64_t row = block; row < rows; row += grid) {
      const int64_t p = row * kPacksPerRow + column;
      Pack4 reduced;
#pragma unroll
      for (int lane = 0; lane < 4; ++lane) {
        float sum = slices[p].value[lane];
#pragma unroll
        for (int r = 1; r < kWorld; ++r) {
          sum += slices[static_cast<uint64_t>(r) * packs + p].value[lane];
        }
        reduced.value[lane] = sum;
      }
      my_tmp[row * kSegmentPacks + tid] = reduced;
    }
  }
  end_sync<kWorld>(signals, self, rank);

  const int owner = tid / kSegmentPacks;
  const int lane_in_segment = tid % kSegmentPacks;
  const int group_id = tid / kThreadsPerGroup;
  const int lane_in_group = tid % kThreadsPerGroup;
  const float* gamma_pack = gamma + tid * 4;
  const float gamma0 = gamma_pack[0];
  const float gamma1 = gamma_pack[1];
  const float gamma2 = gamma_pack[2];
  const float gamma3 = gamma_pack[3];
  const bool scale_lane = lane_in_group == 0;
  const int64_t residual_column = static_cast<int64_t>(tid) * 4;

  for (int64_t row = block; row < rows; row += grid) {
    const Pack4 reduced =
        tmps[static_cast<uint64_t>(owner) * part +
             row * kSegmentPacks + lane_in_segment];
    const int64_t element = row * kHidden + residual_column;
    const float4 residual =
        *reinterpret_cast<const float4*>(residual_in + element);
    float x0 = reduced.value[0] + residual.x;
    float x1 = reduced.value[1] + residual.y;
    float x2 = reduced.value[2] + residual.z;
    float x3 = reduced.value[3] + residual.w;
    *reinterpret_cast<float4*>(residual_out + element) =
        make_float4(x0, x1, x2, x3);
    const float square_sum = block_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float factor = rsqrtf(square_sum / kHidden + epsilon);
    const float y0 = x0 * factor * gamma0;
    const float y1 = x1 * factor * gamma1;
    const float y2 = x2 * factor * gamma2;
    const float y3 = x3 * factor * gamma3;
    const float local_max =
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    const float group_max = group_absmax(local_max);
    const float scale = group_max == 0.0f ? 1.0f : group_max / 127.0f;
    Pack4i8 output;
    output.value[0] = static_cast<int8_t>(
        rintf(fminf(fmaxf(y0 / scale, -128.0f), 127.0f)));
    output.value[1] = static_cast<int8_t>(
        rintf(fminf(fmaxf(y1 / scale, -128.0f), 127.0f)));
    output.value[2] = static_cast<int8_t>(
        rintf(fminf(fmaxf(y2 / scale, -128.0f), 127.0f)));
    output.value[3] = static_cast<int8_t>(
        rintf(fminf(fmaxf(y3 / scale, -128.0f), 127.0f)));
    *reinterpret_cast<Pack4i8*>(quantized + element) = output;
    if (scale_lane) {
      scales[row * kGroups + group_id] = __float2half(scale);
    }
  }
}
