// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Loom-ABI adapters around int8-aiter's gfx908 custom all-reduce protocol.
// The Signal layout, system-scope arrival/end barriers and ascending-rank
// packed reduction order are copied from int8-aiter at c196c597f7,
// csrc/include/custom_all_reduce.cuh. One compilation selects one kernel:
//   AITER_ALLREDUCE_KERNEL=1  one-stage all-reduce with integrated staging
//   AITER_ALLREDUCE_KERNEL=2  input staging copy
//   AITER_ALLREDUCE_KERNEL=3  two-stage all-reduce over staged input
// The arena's coherent signal tail is beyond its logical byte extent:
//   signals = arena_base + align_up(arena_bytes, 4096).
// One-stage input staging stays in the coherent prefix at offset 4 KiB.
// Two-stage input staging starts at offset 2 MiB for four rank slices; the
// partial-reduction temp area starts at max(10 MiB, aligned end of staging),
// so the 16 MiB arena keeps its fixed 10 MiB temp region and a 64 MiB arena
// fits a full 512-row dense reduce in one call.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

constexpr int kMaxBlocks = 80;
constexpr int kWorld = 4;
constexpr uint64_t kSignalAlignment = 4096;
constexpr uint64_t kSmallInputOffset = 4096;
constexpr uint64_t kInputOffset = 2ull * 1024 * 1024;
constexpr uint64_t kTmpOffset = 10ull * 1024 * 1024;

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

// int8-aiter start_sync and end_sync with seq=0 (its graph-safe gfx908 legacy
// counter path). Per-block flags advance once at start and once at end.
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

__device__ __forceinline__ Pack4 packed_reduce(const Pack4* ptrs[kWorld],
                                               int index) {
  Pack4 result;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    float sum = ptrs[0][index].value[lane];
#pragma unroll
    for (int r = 1; r < kWorld; ++r) {
      sum += ptrs[r][index].value[lane];
    }
    result.value[lane] = sum;
  }
  return result;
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

}  // namespace

#if AITER_ALLREDUCE_KERNEL == 1
extern "C" __global__ __launch_bounds__(512, 1) void aiter_allreduce_1stage_f32_w4(
    const float* __restrict__ input, float* __restrict__ output,
    uint64_t arena_base, uint64_t arena_bytes, uint64_t input_offset,
    uint64_t output_offset, int64_t elements, int64_t rank_arg) {
  const int64_t packs = elements / 4;
  Pack4* slices = reinterpret_cast<Pack4*>(arena_base + kSmallInputOffset);
  const Pack4* source = reinterpret_cast<const Pack4*>(
      reinterpret_cast<const char*>(input) + input_offset);
  Pack4* target = reinterpret_cast<Pack4*>(
      reinterpret_cast<char*>(output) + output_offset);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  Pack4* my_slice = slices + static_cast<uint64_t>(rank_arg) * packs;
  for (int64_t i = tid; i < packs; i += stride) {
    my_slice[i] = source[i];
  }
  __threadfence_system();
  __syncthreads();
  Signal* base = signal_base(arena_base, arena_bytes);
  const int rank = static_cast<int>(rank_arg);
  const RankSignals signals = make_signals(base);
  Signal* self = base + rank;
  start_sync<kWorld>(signals, self, rank);
  const Pack4* ptrs[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    ptrs[r] = slices + static_cast<uint64_t>(r) * packs;
  }
  for (int64_t i = tid; i < packs; i += stride) {
    target[i] = packed_reduce(ptrs, static_cast<int>(i));
  }
  end_sync<kWorld, true>(signals, self, rank);
}
#elif AITER_ALLREDUCE_KERNEL == 2
extern "C" __global__ __launch_bounds__(512, 1) void aiter_stage_f32_w4(
    const float* __restrict__ input, uint64_t arena_base, uint64_t arena_bytes,
    uint64_t input_offset, int64_t elements, int64_t rank_arg) {
  const int64_t packs = elements / 4;
  Pack4* slices = reinterpret_cast<Pack4*>(arena_base + kInputOffset);
  const Pack4* source = reinterpret_cast<const Pack4*>(
      reinterpret_cast<const char*>(input) + input_offset);
  Pack4* my_slice = slices + static_cast<uint64_t>(rank_arg) * packs;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int64_t i = tid; i < packs; i += stride) {
    my_slice[i] = source[i];
  }
}
#elif AITER_ALLREDUCE_KERNEL == 3
extern "C" __global__ __launch_bounds__(512, 1) void aiter_allreduce_2stage_f32_w4(
    float* __restrict__ output, uint64_t arena_base, uint64_t arena_bytes,
    uint64_t output_offset, int64_t elements, int64_t rank_arg) {
  const int64_t packs = elements / 4;
  const int64_t part = packs / kWorld;
  const int64_t largest = part + (packs - part * kWorld);
  const int64_t start = static_cast<int64_t>(rank_arg) * part;
  const int64_t end = rank_arg == kWorld - 1 ? packs : start + part;
  Pack4* slices = reinterpret_cast<Pack4*>(arena_base + kInputOffset);
  const uint64_t input_end =
      kInputOffset + static_cast<uint64_t>(kWorld) * packs * sizeof(Pack4);
  const uint64_t aligned_end =
      (input_end + kSignalAlignment - 1) & ~(kSignalAlignment - 1);
  const uint64_t tmp_offset = aligned_end > kTmpOffset ? aligned_end : kTmpOffset;
  Pack4* tmps = reinterpret_cast<Pack4*>(arena_base + tmp_offset);
  Pack4* my_tmp = tmps + static_cast<uint64_t>(rank_arg) * largest;
  Pack4* target = reinterpret_cast<Pack4*>(
      reinterpret_cast<char*>(output) + output_offset);
  const Pack4* ptrs[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    ptrs[r] = slices + static_cast<uint64_t>(r) * packs;
  }
  Signal* base = signal_base(arena_base, arena_bytes);
  const int rank = static_cast<int>(rank_arg);
  const RankSignals signals = make_signals(base);
  Signal* self = base + rank;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  start_sync<kWorld>(signals, self, rank);
  for (int64_t i = start + tid; i < end; i += stride) {
    my_tmp[i - start] = packed_reduce(ptrs, static_cast<int>(i));
  }
  end_sync<kWorld>(signals, self, rank);
  Pack4* peers[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    peers[r] = tmps + static_cast<uint64_t>(r) * largest;
  }
  for (int64_t i = tid; i < largest; i += stride) {
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const int target_rank = (rank + r) % kWorld;
      if (target_rank == kWorld - 1 || i < part) {
        target[static_cast<uint64_t>(target_rank) * part + i] =
            peers[target_rank][i];
      }
    }
  }
}
#else
#error "AITER_ALLREDUCE_KERNEL must be 1, 2 or 3"
#endif
