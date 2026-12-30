# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Build the gfx908 code objects for the int8-aiter all-reduce adapters.

The one-stage and two-stage kernels in aiter_allreduce_gfx908.hip are
compiled separately so each code object holds one entry, then stamped with the
512-lane workgroup the kernel.extern declarations provide. The one-stage entry uses 1024-lane
workgroups and the two-stage entry uses 512-lane workgroups. The record names
the fork revision, compiler and explicit ABI; run on the host, no GPU needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tools.mi100 import stamp_code_object

FORK_REVISION = "c196c597f7"
KERNELS = (
    ("1stage", "aiter_allreduce_1stage_f32_w4", 1, 1024),
    ("2stage", "aiter_allreduce_2stage_f32_w4", 3, 512),
)


def _run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stderr[-2000:]}")


def _metadata_arguments(image: bytes) -> tuple[str, list[dict[str, object]]]:
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    kernel = kernels[0]
    arguments = []
    for index, argument in enumerate(kernel.get(".args", [])):
        kind = argument.get(".value_kind")
        if isinstance(kind, str) and kind.startswith("hidden_"):
            continue
        arguments.append(
            {
                "index": index,
                "kind": kind,
                "size": argument[".size"],
                "offset": argument[".offset"],
            }
        )
    return metadata["amdhsa.target"], arguments


def build(source: Path, output: Path, rocm: Path) -> dict[str, object]:
    clang = rocm / "llvm" / "bin" / "clang"
    bundler = rocm / "llvm" / "bin" / "clang-offload-bundler"
    source_bytes = source.read_bytes()
    records = []
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for label, name, part, threads in KERNELS:
            bundle = work / f"{label}.bundle"
            compiled = work / f"{label}.co"
            _run(
                [
                    str(clang),
                    "--cuda-device-only",
                    "-x",
                    "hip",
                    f"--rocm-device-lib-path={rocm / 'amdgcn' / 'bitcode'}",
                    "--offload-arch=gfx908",
                    f"-DAITER_ALLREDUCE_KERNEL={part}",
                    f"-DAITER_THREADS={threads}",
                    f"-I{rocm / 'include'}",
                    "-fno-gpu-rdc",
                    "-fno-ident",
                    "-O3",
                    "-std=c++17",
                    str(source),
                    "-o",
                    str(bundle),
                ]
            )
            _run(
                [
                    str(bundler),
                    "--unbundle",
                    "--type=o",
                    "--targets=hipv4-amdgcn-amd-amdhsa--gfx908",
                    f"--input={bundle}",
                    f"--output={compiled}",
                ]
            )
            image, _ = stamp_code_object.stamp(
                compiled.read_bytes(), name, (threads, 1, 1)
            )
            stamped = work / f"{label}.stamped.co"
            stamped.write_bytes(image)
            target, args = _metadata_arguments(image)
            destination = output / f"{name}.co"
            destination.write_bytes(image)
            records.append(
                {
                    "kernel": name,
                    "code_object": destination.name,
                    "target": target,
                    "arguments": args,
                    "workgroup_size": [threads, 1, 1],
                    "sha256": hashlib.sha256(image).hexdigest(),
                }
            )
    record = {
        "recipe": "aiter_allreduce_f32_w4",
        "fork_revision": FORK_REVISION,
        "source": source.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "compiler": str(clang),
        "kernels": records,
    }
    (output / "aiter_allreduce_f32_w4.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).with_name("aiter_allreduce_gfx908.hip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "testdata" / "aiter",
    )
    parser.add_argument(
        "--rocm",
        type=Path,
        default=Path(os.environ.get("ROCM_PATH", "/opt/rocm")),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    record = build(args.source, args.output, args.rocm)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
