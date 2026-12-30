// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An external kernel in OpenCL C: each workgroup of 256 lanes doubles one row
// of 256 columns. It stands for a kernel of a code object compiled outside
// Loom, compiled as the int8-aiter kernels for gfx908 are: launched with an
// explicit size, so the code object declares none. Its name is the entry a
// kernel.extern names and its argument order is that kernel's launch
// signature. The build stamps the required workgroup size the kernel.extern
// declares into the code object, as packaging does for a foreign kernel; a
// dispatch that carries no workgroup size takes the size from that metadata.

__kernel void scale_rows(
    __global const float* input, __global float* output, int rows) {
  const int row = __builtin_amdgcn_workgroup_id_x();
  const int column = __builtin_amdgcn_workitem_id_x();
  if (row < rows) {
    output[row * 256 + column] = input[row * 256 + column] * 2.0f;
  }
}
