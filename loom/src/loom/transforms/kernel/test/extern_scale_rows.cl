// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// An external kernel in OpenCL C: each workgroup of 256 lanes doubles one row
// of 256 columns. It stands for a kernel of a code object compiled outside
// Loom. Its name is the entry a kernel.extern names, its argument order is
// that kernel's launch signature, and its required workgroup size is the size
// the kernel's configuration region declares. A dispatch that carries no
// workgroup size takes the size from this metadata.

__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void scale_rows(
    __global const float* input, __global float* output, int rows) {
  const int row = __builtin_amdgcn_workgroup_id_x();
  const int column = __builtin_amdgcn_workitem_id_x();
  if (row < rows) {
    output[row * 256 + column] = input[row * 256 + column] * 2.0f;
  }
}
