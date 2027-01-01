// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Loom-ABI adapters around int8-aiter's gfx908 custom all-reduce protocol.
// The Signal layout, system-scope arrival/end barriers and ascending-rank
// packed reduction order are copied from int8-aiter at c196c597f7,
// csrc/include/custom_all_reduce.cuh. One compilation selects one kernel:
//   AITER_ALLREDUCE_KERNEL=1  one-stage all-reduce with integrated staging
//   AITER_ALLREDUCE_KERNEL=3  two-stage all-reduce with integrated staging
// Two-stage signals and the one-stage generation control live at the start
// of each rank's device-local payload stripe, in uncached VRAM so peer
// atomics travel over XGMI instead of the PCIe-attached coherent GTT tail:
//   rank r signal = arena_base + 2 MiB + r * (arena_bytes / 8).
// The two-stage payload starts after a 2 KiB signal region in that stripe.
// One-stage stages two world-sized slots in the coherent prefix at 4 KiB,
// after the 256-byte control words used by the reference collectives, and
// uses one 1024-lane program per rank with a VRAM generation barrier.
// Two-stage device-local payload stripes start at 2 MiB: rank r owns
// [2 MiB + r * (arena_bytes / 8), region end), stages its full input there
// and puts partials immediately after the slice. With the striped 16 MiB
// arena each rank stages and reduces from its own device; the full 512-row
// dense reduce also fits its 8 MiB stripe in the 64 MiB arena.

#include <hip/hip_runtime.h>

#include <cstdint>

#ifndef AITER_THREADS
#define AITER_THREADS 512
#endif

namespace {

constexpr int kMaxBlocks = 16;
constexpr int kWorld = 4;
constexpr uint64_t kInputOffset = 2ull * 1024 * 1024;
constexpr uint64_t kSmallDataOffset = 4096;
constexpr uint64_t kSignalRegionBytes = 2048;

struct alignas(128) TailControl {
  uint32_t arrive;
  uint32_t generation;
};

struct alignas(128) Signal {
  alignas(128) uint32_t start[kMaxBlocks][8];
  alignas(128) uint32_t end[kMaxBlocks][8];
  alignas(128) uint32_t flag[kMaxBlocks];
};

struct alignas(16) Pack4 {
  float value[4];
};

static_assert(sizeof(Signal) <= kSignalRegionBytes);
static_assert(sizeof(Signal) + sizeof(TailControl) <= kSignalRegionBytes);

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

__device__ __forceinline__ uint32_t load_relaxed_system(const uint32_t* addr) {
  return __scoped_atomic_load_n(addr, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
}

// int8-aiter start_sync and end_sync with seq=0 (its graph-safe gfx908 legacy
// counter path). Per-block flags advance once at start and once at end.
__device__ __forceinline__ char* rank_region_base(uint64_t arena_base,
                                                  uint64_t arena_bytes,
                                                  int rank) {
  return reinterpret_cast<char*>(arena_base + kInputOffset) +
         static_cast<uint64_t>(rank) * (arena_bytes / 8);
}

__device__ __forceinline__ Signal* signal_region(uint64_t arena_base,
                                                 uint64_t arena_bytes,
                                                 int rank) {
  return reinterpret_cast<Signal*>(rank_region_base(arena_base, arena_bytes,
                                                    rank));
}

__device__ __forceinline__ char* rank_data(uint64_t arena_base,
                                           uint64_t arena_bytes, int rank) {
  return rank_region_base(arena_base, arena_bytes, rank) +
         kSignalRegionBytes;
}

template <int kRankCount>
__device__ __forceinline__ void start_sync(uint64_t arena_base,
                                           uint64_t arena_bytes, int rank) {
  Signal* self = signal_region(arena_base, arena_bytes, rank);
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < kRankCount) {
    Signal* peer = signal_region(arena_base, arena_bytes, threadIdx.x);
    store_release_system(&peer->start[blockIdx.x][rank], flag);
    while (load_relaxed_system(&self->start[blockIdx.x][threadIdx.x]) < flag) {
    }
    __threadfence_system();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self->flag[blockIdx.x] = flag;
  }
}

template <int kRankCount, bool kFinal = false>
__device__ __forceinline__ void end_sync(uint64_t arena_base,
                                         uint64_t arena_bytes, int rank) {
  Signal* self = signal_region(arena_base, arena_bytes, rank);
  __syncthreads();
  if constexpr (!kFinal) {
    __threadfence_system();
  }
  const uint32_t flag = self->flag[blockIdx.x] + 1;
  if (threadIdx.x < kRankCount) {
    Signal* peer = signal_region(arena_base, arena_bytes, threadIdx.x);
    if constexpr (kFinal) {
      store_relaxed_system(&peer->end[blockIdx.x][rank], flag);
      while (load_relaxed_system(&self->end[blockIdx.x][threadIdx.x]) < flag) {
      }
    } else {
      store_release_system(&peer->end[blockIdx.x][rank], flag);
      while (load_relaxed_system(&self->end[blockIdx.x][threadIdx.x]) < flag) {
      }
      __threadfence_system();
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self->flag[blockIdx.x] = flag;
  }
}

__device__ __forceinline__ Pack4 packed_reduce4(
    const Pack4* __restrict__ p0, const Pack4* __restrict__ p1,
    const Pack4* __restrict__ p2, const Pack4* __restrict__ p3, int index) {
  __uint128_t r0, r1, r2, r3;
  const uint64_t a0 = reinterpret_cast<uint64_t>(p0 + index);
  const uint64_t a1 = reinterpret_cast<uint64_t>(p1 + index);
  const uint64_t a2 = reinterpret_cast<uint64_t>(p2 + index);
  const uint64_t a3 = reinterpret_cast<uint64_t>(p3 + index);
  asm volatile(
      "flat_load_dwordx4 %0, %4\n\t"
      "flat_load_dwordx4 %1, %5\n\t"
      "flat_load_dwordx4 %2, %6\n\t"
      "flat_load_dwordx4 %3, %7\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
      : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
      : "memory");
  const Pack4 a = __builtin_bit_cast(Pack4, r0);
  const Pack4 b = __builtin_bit_cast(Pack4, r1);
  const Pack4 c = __builtin_bit_cast(Pack4, r2);
  const Pack4 d = __builtin_bit_cast(Pack4, r3);
  Pack4 result;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const float s01 = a.value[lane] + b.value[lane];
    const float s012 = s01 + c.value[lane];
    result.value[lane] = s012 + d.value[lane];
  }
  return result;
}

__device__ __forceinline__ Pack4 packed_reduce(const Pack4* ptrs[kWorld],
                                               int index) {
  return packed_reduce4(ptrs[0], ptrs[1], ptrs[2], ptrs[3], index);
}

__device__ __forceinline__ void gather_four(
    const Pack4* __restrict__ s0, const Pack4* __restrict__ s1,
    const Pack4* __restrict__ s2, const Pack4* __restrict__ s3,
    Pack4* __restrict__ d0, Pack4* __restrict__ d1,
    Pack4* __restrict__ d2, Pack4* __restrict__ d3, int i) {
  __uint128_t r0, r1, r2, r3;
  const uint64_t a0 = reinterpret_cast<uint64_t>(s0 + i);
  const uint64_t a1 = reinterpret_cast<uint64_t>(s1 + i);
  const uint64_t a2 = reinterpret_cast<uint64_t>(s2 + i);
  const uint64_t a3 = reinterpret_cast<uint64_t>(s3 + i);
  asm volatile(
      "flat_load_dwordx4 %0, %4\n\t"
      "flat_load_dwordx4 %1, %5\n\t"
      "flat_load_dwordx4 %2, %6\n\t"
      "flat_load_dwordx4 %3, %7\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
      : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
      : "memory");
  d0[i] = __builtin_bit_cast(Pack4, r0);
  d1[i] = __builtin_bit_cast(Pack4, r1);
  d2[i] = __builtin_bit_cast(Pack4, r2);
  d3[i] = __builtin_bit_cast(Pack4, r3);
}

__device__ __forceinline__ TailControl* tail_control(uint64_t arena_base,
                                                     uint64_t arena_bytes) {
  char* region = rank_region_base(arena_base, arena_bytes, 0);
  return reinterpret_cast<TailControl*>(region + sizeof(Signal));
}

}  // namespace

#if AITER_ALLREDUCE_KERNEL == 1
extern "C" __global__ __launch_bounds__(AITER_THREADS, 1) void aiter_allreduce_1stage_f32_w4(
    const float* __restrict__ input, float* __restrict__ output,
    uint64_t arena_base, uint64_t arena_bytes, uint64_t input_offset,
    uint64_t output_offset, int64_t elements, int64_t rank_arg) {
  const int packs = static_cast<int>(elements / 4);
  const int rank = static_cast<int>(rank_arg);
  const uint64_t slice_bytes = static_cast<uint64_t>(packs) * sizeof(Pack4);
  // Small messages keep their world-sized slots in the coherent prefix.
  // The shared generation in VRAM selects alternating slots so an arrival-
  // only barrier is sufficient without a per-rank flag load/store.
  const uint64_t slot_bytes = static_cast<uint64_t>(kWorld) * slice_bytes;
  TailControl* control = tail_control(arena_base, arena_bytes);
  const int slot = static_cast<int>(load_relaxed_system(&control->generation) &
                                    1u);
  const uint64_t slot_base =
      kSmallDataOffset + static_cast<uint64_t>(slot) * slot_bytes;
  const uint64_t my_offset =
      slot_base + static_cast<uint64_t>(rank) * slice_bytes;
  const Pack4* source = reinterpret_cast<const Pack4*>(
      reinterpret_cast<const char*>(input) + input_offset);
  Pack4* target = reinterpret_cast<Pack4*>(
      reinterpret_cast<char*>(output) + output_offset);
  Pack4* my_slice = reinterpret_cast<Pack4*>(arena_base + my_offset);
  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  for (int i = tid; i < packs; i += stride) {
    my_slice[i] = source[i];
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    const uint32_t old = __scoped_atomic_fetch_add(
        &control->arrive, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM);
    const uint32_t target = old / kWorld + 1;
    if (old % kWorld == kWorld - 1) {
      __scoped_atomic_store_n(&control->generation, target,
                              __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    while (load_relaxed_system(&control->generation) < target) {
    }
  }
  __syncthreads();
  __threadfence_system();
  const Pack4* peer0 = reinterpret_cast<const Pack4*>(arena_base + slot_base);
  const Pack4* peer1 = reinterpret_cast<const Pack4*>(
      arena_base + slot_base + slice_bytes);
  const Pack4* peer2 = reinterpret_cast<const Pack4*>(
      arena_base + slot_base + 2 * slice_bytes);
  const Pack4* peer3 = reinterpret_cast<const Pack4*>(
      arena_base + slot_base + 3 * slice_bytes);
  const Pack4* s0 = rank == 0 ? source : peer0;
  const Pack4* s1 = rank == 1 ? source : peer1;
  const Pack4* s2 = rank == 2 ? source : peer2;
  const Pack4* s3 = rank == 3 ? source : peer3;
  for (int i = tid; i < packs; i += stride) {
    target[i] = packed_reduce4(s0, s1, s2, s3, i);
  }
}
#elif AITER_ALLREDUCE_KERNEL == 3
extern "C" __global__ __launch_bounds__(AITER_THREADS, 1) void aiter_allreduce_2stage_f32_w4(
    const float* __restrict__ input, float* __restrict__ output,
    uint64_t arena_base, uint64_t arena_bytes, uint64_t input_offset,
    uint64_t output_offset, int64_t elements, int64_t rank_arg) {
  const int packs = static_cast<int>(elements / 4);
  const int part = packs / kWorld;
  const int largest = part + (packs - part * kWorld);
  const int rank = static_cast<int>(rank_arg);
  const int start = rank * part;
  const int end = rank == kWorld - 1 ? packs : start + part;
  const Pack4* source = reinterpret_cast<const Pack4*>(
      reinterpret_cast<const char*>(input) + input_offset);
  const uint64_t slice_bytes = static_cast<uint64_t>(packs) * sizeof(Pack4);
  Pack4* my_slice = reinterpret_cast<Pack4*>(
      rank_data(arena_base, arena_bytes, rank));
  Pack4* my_tmp = reinterpret_cast<Pack4*>(
      reinterpret_cast<char*>(my_slice) + slice_bytes);
  Pack4* target = reinterpret_cast<Pack4*>(
      reinterpret_cast<char*>(output) + output_offset);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int pos = tid; pos < packs; pos += stride) {
    my_slice[pos] = source[pos];
  }
  __threadfence_system();
  __syncthreads();
  const Pack4* ptrs[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    ptrs[r] = reinterpret_cast<const Pack4*>(
        rank_data(arena_base, arena_bytes, r));
  }
  start_sync<kWorld>(arena_base, arena_bytes, rank);
  for (int i = start + tid; i < end; i += stride) {
    my_tmp[i - start] = packed_reduce(ptrs, i);
  }
  end_sync<kWorld>(arena_base, arena_bytes, rank);
  Pack4* peers[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    peers[r] = reinterpret_cast<Pack4*>(
        rank_data(arena_base, arena_bytes, r) + slice_bytes);
  }
  if (part * kWorld == packs) {
    for (int i = tid; i < part; i += stride) {
      gather_four(peers[0], peers[1], peers[2], peers[3], target,
                  target + part, target + 2 * part, target + 3 * part, i);
    }
  } else {
    for (int i = tid; i < largest; i += stride) {
      Pack4 values[kWorld];
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const int target_rank = (rank + r) % kWorld;
        if (target_rank == kWorld - 1 || i < part) {
          values[r] = peers[target_rank][i];
        }
      }
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const int target_rank = (rank + r) % kWorld;
        if (target_rank == kWorld - 1 || i < part) {
          target[target_rank * part + i] = values[r];
        }
      }
    }
  }
}
#else
#error "AITER_ALLREDUCE_KERNEL must be 1 or 3"
#endif
