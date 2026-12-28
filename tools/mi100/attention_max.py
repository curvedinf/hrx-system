# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Build a diagnostic variant in a new file, leaving AITER untouched."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "8b9fb565e013d4002b4026ee2dd4a852eed28514cc6977b93d09bf0dae4070ac"

REDUCTION = """__device__ __forceinline__ float reference_quad_max(float value) {
  value = fmaxf(value, __shfl_xor_sync(0xffffffffffffffffULL, value, 16));
  return fmaxf(value, __shfl_xor_sync(0xffffffffffffffffULL, value, 32));
}

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    original = args.source.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        parser.error("expected paged_attn_decode_int8_pthead_gfx908.hip at c196c597f7")
    text = original.decode()
    # The normalization denominator still needs a sum. The score maximum
    # and the probability scaling maximum both need max across lane groups.
    at = text.index("__device__ __forceinline__ float block_xor16_32(")
    text = text[:at] + REDUCTION + text[at:]
    with args.destination.open("x") as stream:
        stream.write(text.replace("block_xor16_32(mx)", "reference_quad_max(mx)"))


if __name__ == "__main__":
    main()
