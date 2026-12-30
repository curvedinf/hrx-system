// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A HIP kernel that stages its row through dynamic workgroup storage, as the
// fork's Triton kernels do: each workgroup of 256 lanes reads its row into
// shared memory and doubles the neighbour's value, so the result depends on
// the storage a dispatch provides. HIP cannot declare a required workgroup
// size, so the build stamps in the size the kernel.extern declares, and the
// kernel.extern declares the storage too: 256 floats of dynamic local memory.

extern "C" __attribute__((global)) void scale_rows_shared(const float* input,
                                                          float* output,
                                                          int rows) {
  extern __attribute__((shared, aligned(16))) float stage[];
  const int row = __builtin_amdgcn_workgroup_id_x();
  const int column = __builtin_amdgcn_workitem_id_x();
  if (row < rows) {
    stage[column] = input[row * 256 + column];
    __builtin_amdgcn_s_barrier();
    const float neighbour = stage[(column + 1) & 255];
    output[row * 256 + column] = neighbour * 2.0f;
  }
}
