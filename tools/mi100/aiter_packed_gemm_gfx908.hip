// Copyright 2026 The IREE Authors
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Loom code-object adapter for int8-aiter's packed Q8_0 -> GS128 GEMM kernel
// (csrc/kernels/gemm_packed_g128_gfx908.hip). Only the Q8_0 CODEC=1 template
// is instantiated (MT=1 and MT=2) so the checked-in code object is small.
// SPDX-License-Identifier: Apache-2.0
// Register-local packed-weight to GS128 INT8 conversion and gfx908 MFMA.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <hip/hip_fp16.h>
using I4 = int __attribute__((ext_vector_type(4)));
enum PackedCodec
{
    NVFP4,
    Q8_0,
    IQ2_XXS,
    AFFINE_W4,
    SIGNED_W8,
    WAVE_W4,
    WAVE_W8,
    VECTOR_W4,
    VECTOR_W8,
    OVERLAP_W4
};

template <int Codec>
constexpr bool is_vector = Codec == VECTOR_W4 || Codec == VECTOR_W8;
template <int Codec>
constexpr bool is_w4 = Codec == AFFINE_W4 || Codec == WAVE_W4 || Codec == VECTOR_W4;
template <int Codec>
constexpr bool is_w8 = Codec == SIGNED_W8 || Codec == WAVE_W8 || Codec == VECTOR_W8;
template <int Codec>
constexpr bool is_wave = Codec == WAVE_W4 || Codec == WAVE_W8 || is_vector<Codec>;

template <int Codec>
__device__ __forceinline__ int64_t weight_group_index(int channel, int groups, int group)
{
    if constexpr(is_wave<Codec>)
        return (static_cast<int64_t>(channel / 16) * groups + group) * 16 + channel % 16;
    return static_cast<int64_t>(channel) * groups + group;
}

// One word holds four weights consumed by one lane of an MFMA. Its 64 lanes
// read adjacent words from a prepacked N16 by K16 microtile in wave order.
template <int Codec>
__device__ __forceinline__ int64_t weight_word_index(int channel, int width, int column)
{
    const int64_t output_tile = channel / 16;
    const int channel_lane    = channel % 16;
    const int input_lane      = (column % 16) / 4;
    if constexpr(is_vector<Codec>)
    {
        const int64_t group = output_tile * (width / 128) + column / 128;
        const int64_t lane  = (group * 4 + input_lane) * 16 + channel_lane;
        return lane * 8 + (column % 128) / 16;
    }
    if constexpr(is_wave<Codec>)
    {
        const int64_t tile = output_tile * (width / 16) + column / 16;
        return (tile * 4 + input_lane) * 16 + channel_lane;
    }
    return (static_cast<int64_t>(channel) * width + column) / 4;
}

template <int CODEC>
__device__ __forceinline__ float group_scale(const float* gs, const uint8_t* ws, int64_t index)
{
    if constexpr(is_w4<CODEC> || is_w8<CODEC>)
        return __half2float(reinterpret_cast<const __half*>(ws)[index]);
    else
        return gs[index];
}

template <int CODEC>
__device__ __forceinline__ float affine_dot(int dot,
                                            const int32_t* sums,
                                            int64_t activation_group,
                                            const uint8_t* zeros,
                                            int64_t weight_group)
{
    if constexpr(is_w4<CODEC>)
        return float(dot) - __half2float(reinterpret_cast<const __half*>(zeros)[weight_group]) *
                                float(sums[activation_group]);
    else
        return float(dot);
}
__device__ __forceinline__ float fp4(int v) {
 int m=v&7;
 float x=m<2?m*0.5f:__uint_as_float(((m/2+126)<<23)|((m&1)<<22));
 return (v&8)?-x:x;
}
__device__ __forceinline__ float fp8(int v) {
 int e=(v>>3)&15,m=v&7;
 float x=e?__uint_as_float(((e+120)<<23)|(m<<20)):m*(1.0f/512);
 return (v&128)?-x:x;
}
__device__ __forceinline__ uint32_t expand_four_nibbles(uint16_t nibble)
{
    uint32_t pair = (nibble & 0xffu) | ((uint32_t(nibble) & 0xff00u) << 8);
    return (pair & 0x000f000fu) | ((pair & 0x00f000f0u) << 4);
}
using FourBitGroup  = uint16_t __attribute__((ext_vector_type(8)));
using EightBitGroup = uint32_t __attribute__((ext_vector_type(8)));
template <int Codec>
struct LaneGroup
{
    FourBitGroup w4;
    EightBitGroup w8;
    __device__ __forceinline__ void load(const uint8_t* w, int row, int k, int col)
    {
        const auto word = weight_word_index<Codec>(row, k, col);
        if constexpr(Codec == VECTOR_W4)
            w4 = *reinterpret_cast<const FourBitGroup*>(w + 2 * word);
        if constexpr(Codec == VECTOR_W8)
            w8 = *reinterpret_cast<const EightBitGroup*>(w + 4 * word);
    }
    __device__ __forceinline__ uint32_t get(int sub) const
    {
        if constexpr(Codec == VECTOR_W4)
            return expand_four_nibbles(w4[sub]);
        if constexpr(Codec == VECTOR_W8)
            return w8[sub];
        return 0;
    }
};

template<int CODEC,bool HINT=false>
__device__ __forceinline__ uint32_t decode4(const uint8_t* W,const uint8_t* WS,
 const uint8_t* GRID,int n,int K,uint32_t k,float wg,float inv,float d_hint=0.f){
 uint32_t result=0;
 if constexpr(CODEC==0){
  uint16_t packed=*reinterpret_cast<const uint16_t*>(W+(int64_t)n*(K/2)+k/2);
  float scale=fp8(WS[(int64_t)n*(K/16)+k/16]);
  #pragma unroll
  for(int j=0;j<4;++j){
   float v=(fp4((packed>>(j*4))&15)*scale)*wg;
   result|=(uint32_t)(uint8_t)(int8_t)__float2int_rn(v*inv)<<(j*8);
  }
 }else if constexpr(CODEC==1){
  const uint8_t* base=W+(int64_t)n*(K/32)*34+(k/32)*34;
  float scale=__half2float(*reinterpret_cast<const __half*>(base));
  uint32_t packed;__builtin_memcpy(&packed,base+2+k%32,4);
  #pragma unroll
  for(int j=0;j<4;++j){
   float v=(float)(int8_t)(packed>>(j*8))*scale;
   result|=(uint32_t)(uint8_t)(int8_t)__float2int_rn(v*inv)<<(j*8);
  }
 }
 else if constexpr(is_w4<CODEC>)
 {
     uint16_t nibble;
     __builtin_memcpy(&nibble, W + 2 * weight_word_index<CODEC>(n, K, k), sizeof(nibble));
     result = expand_four_nibbles(nibble);
 }
 else if constexpr(is_w8<CODEC>)
 {
     __builtin_memcpy(&result, W + 4 * weight_word_index<CODEC>(n, K, k), sizeof(result));
 }
 else
 {
     const uint8_t* base = W + (int64_t)n * (K / 256) * 66 + (k / 256) * 66;
     float d             = HINT ? d_hint : __half2float(*reinterpret_cast<const __half*>(base));
     int sub = (k % 256) / 32, lane = (k % 32) / 8, j0 = k % 8;
     int code = base[2 + sub * 8 + lane];
     uint32_t bits;
     __builtin_memcpy(&bits, base + 6 + sub * 8, 4);
     int sign7 = (bits >> (7 * lane)) & 127, signs = sign7 | ((__popc(sign7) & 1) << 7);
     float scale = (d * (0.5f + (float)(bits >> 28))) * 0.25f;
     uint32_t values;
     __builtin_memcpy(&values, GRID + code * 8 + j0, 4);
  #pragma unroll
  for(int j=0;j<4;++j){
   float v=scale*(float)((values>>(j*8))&255);
   if((signs>>(j0+j))&1)v=-v;
   result|=(uint32_t)(uint8_t)(int8_t)__float2int_rn(v*inv)<<(j*8);
  }
 }
 return result;
}
template <int MT, int CODEC>
__global__ void packed_all(const int8_t* X,
                           const float* XS,
                           const uint8_t* W,
                           const uint8_t* WS,
                           const float* WG,
                           const float* GS,
                           const uint8_t* GRID,
                           float* Y,
                           int M,
                           int N,
                           int K,
                           int start,
                           int L,
                           int per_row,
                           int split,
                           const int32_t* sums = nullptr)
{
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int n              = blockIdx.y * 128 + wave * 16 + lane % 16;
    int m0             = blockIdx.x * (16 * MT);
    float accum[MT][4] = {};
    int ng = (L + 127) / 128, span = (ng + split - 1) / split;
    int begin = blockIdx.z * span, end = min(begin + span, ng);
    for(int g = begin; g < end; ++g)
    {
        int64_t wgroup = weight_group_index<CODEC>(n, ng, g);
        float sw       = n < N ? group_scale<CODEC>(GS, WS, wgroup) : 1.f;
        float inv      = 1.f / sw;
        float wg       = (CODEC == 0 && n < N) ? WG[per_row ? n : 0] : 0.f;
        LaneGroup<CODEC> words{};
        if constexpr(is_vector<CODEC>)
            if(n < N)
                words.load(W, n, K, start + g * 128 + (lane / 16) * 4);
        I4 acc[MT] = {};
#pragma unroll
        for(int sub = 0; sub < 8; ++sub)
        {
            int lk = g * 128 + sub * 16 + (lane / 16) * 4, k = start + lk;
            uint32_t b = 0;
            if constexpr(is_vector<CODEC>)
                b = words.get(sub);
            else if(n < N && lk < L)
            {
                b = decode4<CODEC>(W, WS, GRID, n, K, k, wg, inv);
            }
#pragma unroll
   for(int t=0;t<MT;++t){
    int m=m0+t*16+lane%16;
    int a=(m<M&&lk<L)?*reinterpret_cast<const int*>(X+(int64_t)m*L+lk):0;
    acc[t]=__builtin_amdgcn_mfma_i32_16x16x16i8(a,(int)b,acc[t],0,0,0);
   }
  }
  #pragma unroll
  for(int t=0;t<MT;++t){
   #pragma unroll
   for(int j=0;j<4;++j){
    int m=m0+t*16+(lane/16)*4+j;
    float sx=m<M?XS[m*ng+g]:0.f;
    float dot = acc[t][j];
    if constexpr(is_w4<CODEC>)
        if(m < M && n < N)
            dot = affine_dot<CODEC>(acc[t][j], sums, (int64_t)m * ng + g, GRID, wgroup);
    accum[t][j] += (dot * sx) * sw;
   }
  }
 }
 #pragma unroll
 for(int t=0;t<MT;++t){
  #pragma unroll
  for(int j=0;j<4;++j){
   int m=m0+t*16+(lane/16)*4+j;
   if(m<M&&n<N)Y[(int64_t)blockIdx.z*M*N+(int64_t)m*N+n]=accum[t][j];
  }
 }
}

template __global__ void packed_all<1, 1>(
    const int8_t*, const float*, const uint8_t*, const uint8_t*,
    const float*, const float*, const uint8_t*, float*,
    int, int, int, int, int, int, int, const int32_t*);
template __global__ void packed_all<2, 1>(
    const int8_t*, const float*, const uint8_t*, const uint8_t*,
    const float*, const float*, const uint8_t*, float*,
    int, int, int, int, int, int, int, const int32_t*);
