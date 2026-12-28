// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Standalone paged attention reference for gfx908. The external AITER source
// supplies all three timed kernels. The independent host path evaluates
// causal softmax and accumulation without intermediate requantization.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" int launch_pack_q(const void*, void*, void*, int64_t, void*);
extern "C" int launch_paged_attn_decode_int8(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*, void*,
    void*, void*, int, int, int, int, int, int, int, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, float, void*);
extern "C" int launch_reduce_segments(const void*, const void*, const void*,
                                      void*, int64_t, int, int, int, void*);

namespace {
constexpr int kDim = 128;
constexpr int kPage = 64;
constexpr int kKvHeads = 4;
constexpr int kMaxSegments = 64;
constexpr int kBatch = 8;

void checked(int status, int line) {
  if (status != 0) {
    fprintf(stderr, "HIP or launch failure %d on line %d\n", status, line);
    std::exit(1);
  }
}
#define CHECK(call) checked((call), __LINE__)

template <typename T>
struct Device {
  T* ptr;
  explicit Device(size_t n) { CHECK(hipMalloc(&ptr, n * sizeof(T))); }
  explicit Device(const std::vector<T>& src) : Device(src.size()) {
    CHECK(hipMemcpy(ptr, src.data(), src.size() * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { CHECK(hipFree(ptr)); }
};

struct Problem {
  const int length;
  const int queries;
  const int group;
  const int heads = group * kKvHeads;
  const int rows = queries * heads;
  const int pages = (length + kPage - 1) / kPage;
  const int slots = pages * kPage * kKvHeads;
  std::vector<int> table;
  std::vector<hip_bfloat16> q;
  std::vector<int8_t> k, v;
  std::vector<float> ks, vs;

  Problem(int length, int queries, int group)
      : length(length),
        queries(queries),
        group(group),
        table(pages),
        q(rows * kDim),
        k(slots * kDim),
        v(slots * kDim),
        ks(slots),
        vs(slots) {
    // Reverse pages and vary per-token-head scales. The maximum magnitude
    // fixes the query scale at exactly 1/64 even when packing on the GPU.
    std::mt19937 random(908);
    for (int i = 0; i < pages; ++i) {
      table[i] = pages - 1 - i;
    }
    for (int i = 0; i < rows * kDim; ++i) {
      int code = i % kDim == 0 ? 127 : static_cast<int>(random() % 255) - 127;
      q[i] = hip_bfloat16(code / 64.0f);
    }
    for (int i = 0; i < slots; ++i) {
      ks[i] = (1 + random() % 3) / 256.0f;
      vs[i] = (1 + random() % 3) / 256.0f;
      for (int d = 0; d < kDim; ++d) {
        k[i * kDim + d] = static_cast<int>(random() % 255) - 127;
        v[i * kDim + d] = static_cast<int>(random() % 255) - 127;
      }
    }
  }

  std::vector<double> reference() const {
    std::vector<double> result(rows * kDim);
    std::vector<double> scores(length);
    for (int r = 0; r < rows; ++r) {
      const int live = length - queries + r / heads + 1;
      auto slot = [&](int t) {
        return (table[t / kPage] * kPage + t % kPage) * kKvHeads +
               (r % heads) / group;
      };
      std::array<double, kDim> query;
      for (int d = 0; d < kDim; ++d) {
        query[d] = static_cast<float>(q[r * kDim + d]);
      }
      for (int t = 0; t < live; ++t) {
        const int i = slot(t);
        double dot = 0;
        for (int d = 0; d < kDim; ++d) {
          dot += query[d] * k[i * kDim + d];
        }
        scores[t] = dot * ks[i] / std::sqrt(double(kDim));
      }
      const double high =
          *std::max_element(scores.begin(), scores.begin() + live);
      double sum = 0;
      for (int t = 0; t < live; ++t) {
        const int i = slot(t);
        const double p = std::exp(scores[t] - high);
        sum += p;
        for (int d = 0; d < kDim; ++d) {
          result[r * kDim + d] += (p * vs[i]) * v[i * kDim + d];
        }
      }
      for (int d = 0; d < kDim; ++d) {
        result[r * kDim + d] /= sum;
      }
    }
    return result;
  }
};

bool measure(const Problem& p) {
  bool valid = true;
  const auto reference = p.reference();
  Device<int> table(p.table), length(std::vector<int>{p.length}),
      cu(std::vector<int>{0, p.queries});
  Device<int8_t> k(p.k), v(p.v), q8(p.q.size());
  Device<float> ks(p.ks), vs(p.vs), qs(p.rows);
  Device<hip_bfloat16> q(p.q), result(p.q.size());
  Device<float> partial(p.q.size() * kMaxSegments), high(p.rows * kMaxSegments),
      sum(p.rows * kMaxSegments);
  hipEvent_t start, stop;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&stop));
  for (int segments : {1, 4, 8, 16, 32, kMaxSegments}) {
    auto launch = [&] {
      constexpr int stride = kKvHeads * kDim;
      CHECK(launch_pack_q(q.ptr, q8.ptr, qs.ptr, p.rows, nullptr));
      CHECK(launch_paged_attn_decode_int8(
          q8.ptr, qs.ptr, k.ptr, v.ptr, ks.ptr, vs.ptr, table.ptr, length.ptr,
          cu.ptr, nullptr, partial.ptr, high.ptr, sum.ptr, 1, segments,
          kKvHeads, p.heads, p.group, kPage, p.pages, kPage * stride, stride,
          kDim, kPage * stride, stride, kDim, kPage * kKvHeads, kKvHeads, 1,
          kPage * kKvHeads, kKvHeads, 1,
          std::log2(std::exp(1.0)) / std::sqrt(double(kDim)), nullptr));
      CHECK(launch_reduce_segments(partial.ptr, high.ptr, sum.ptr, result.ptr,
                                   p.rows, 1, p.heads, segments, nullptr));
    };
    auto read = [&] {
      std::vector<hip_bfloat16> out(p.q.size());
      CHECK(hipMemcpy(out.data(), result.ptr, out.size() * sizeof(out[0]),
                      hipMemcpyDeviceToHost));
      return out;
    };
    CHECK(hipMemset(result.ptr, 0xff, p.q.size() * sizeof(hip_bfloat16)));
    launch();
    const auto first = read();
    std::vector<float> elapsed;
    for (int t = 0; t < 13; ++t) {
      CHECK(hipEventRecord(start));
      for (int i = 0; i < kBatch; ++i) {
        launch();
      }
      CHECK(hipEventRecord(stop));
      CHECK(hipEventSynchronize(stop));
      float ms;
      CHECK(hipEventElapsedTime(&ms, start, stop));
      if (t) {
        elapsed.push_back(ms * 1000.0f / kBatch);
      }
    }
    std::sort(elapsed.begin(), elapsed.end());
    const auto out = read();
    double energy = 0, squared = 0, maximum = 0;
    size_t nonfinite = 0, unstable = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      const float value = static_cast<float>(out[i]);
      const float previous = static_cast<float>(first[i]);
      if (!std::isfinite(value) || !std::isfinite(previous)) {
        ++nonfinite;
        continue;
      }
      unstable += value != previous;
      double error = value - reference[i];
      maximum = std::max(maximum, std::abs(error));
      squared += error * error;
      energy += reference[i] * reference[i];
    }
    printf("%d,%d,%d,%d,%d,%d,%d,%zu,%zu,", p.length, p.queries, kKvHeads,
           p.heads, kDim, segments, kBatch, nonfinite, unstable);
    if (nonfinite || unstable) {
      // Finish the shape sweep for diagnosis. Do not publish a latency or
      // accuracy estimate for any shape that failed the output checks.
      puts(",,,");
      valid = false;
    } else {
      printf("%.3f,%.9g,%.9g,%.9g\n", 0.5 * (elapsed[5] + elapsed[6]), maximum,
             std::sqrt(squared / out.size()), std::sqrt(squared / energy));
    }
    fflush(stdout);
  }
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(stop));
  return valid;
}
}  // namespace

int main() {
  if (getenv("INT8_ATTN_NT") || getenv("INT8_ATTN_KDBG") ||
      getenv("INT8_ATTN_DEBUG")) {
    fprintf(stderr,
            "Clear INT8_ATTN overrides to reproduce the default kernels.\n");
    return 1;
  }
  hipDeviceProp_t props;
  CHECK(hipGetDeviceProperties(&props, 0));
  fprintf(stderr, "%s %s\n", props.name, props.gcnArchName);
  puts(
      "context,query_tokens,kv_heads,q_heads,head_dim,segments,batch,"
      "nonfinite,unstable,median_us,max_abs,rms,relative_l2");
  bool valid = true;
  for (int context : {65, 76, 77, 84, 512, 3240, 17501}) {
    for (int queries : {1, 8}) {
      for (int group : {4, 8}) {
        valid &= measure(Problem(context, queries, group));
      }
    }
  }
  return valid ? 0 : 2;
}
