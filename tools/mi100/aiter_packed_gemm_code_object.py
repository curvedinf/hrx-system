# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Build the gfx908 packed Q8_0 to GS128 GEMM code object.

The adapter source copies the fork's Q8_0 packed_all template and instantiates
MT=1 and MT=2 for CODEC=1. The compiled code object is stamped with the
512-lane workgroup and recorded with its explicit argument layout and proven-
ance. No GPU is needed.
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

KERNELS = (
    "_Z10packed_allILi1ELi1EEvPKaPKfPKhS5_S3_S3_S5_PfiiiiiiiPKi",
    "_Z10packed_allILi2ELi1EEvPKaPKfPKhS5_S3_S3_S5_PfiiiiiiiPKi",
)
WORKGROUP_SIZE = (512, 1, 1)
FORK_SOURCE = "csrc/kernels/gemm_packed_g128_gfx908.hip"
ARGUMENT_NAMES = (
    "x",
    "xs",
    "weight",
    "ws",
    "wg",
    "gs",
    "grid",
    "y",
    "M",
    "N",
    "K",
    "start",
    "length",
    "per_row",
    "split",
    "sums",
)


def _run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stderr[-2000:]}")


def metadata_arguments(image: bytes, kernel: str) -> list[dict[str, object]]:
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    entries = metadata["amdhsa.kernels"]
    selected = [entry for entry in entries if entry.get(".name") == kernel]
    if len(selected) != 1:
        raise RuntimeError(f"expected one kernel named {kernel!r}")
    arguments = []
    for index, argument in enumerate(selected[0].get(".args", [])):
        kind = argument.get(".value_kind")
        if isinstance(kind, str) and kind.startswith("hidden_"):
            continue
        name = (
            ARGUMENT_NAMES[len(arguments)]
            if len(arguments) < len(ARGUMENT_NAMES)
            else ""
        )
        arguments.append(
            {
                "index": index,
                "kind": kind,
                "size": argument[".size"],
                "offset": argument[".offset"],
                "name": name,
            }
        )
    return arguments


def _fork_revision(fork: Path) -> str:
    revision = subprocess.run(
        ["git", "-C", str(fork), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(fork), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return revision + ("+dirty" if status else "")


def build(source: Path, output: Path, rocm: Path, fork: Path) -> dict[str, object]:
    clang = rocm / "llvm" / "bin" / "clang"
    bundler = rocm / "llvm" / "bin" / "clang-offload-bundler"
    source_bytes = source.read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        bundle = work / "packed.bundle"
        compiled = work / "packed.co"
        _run(
            [
                str(clang),
                "--cuda-device-only",
                "-x",
                "hip",
                f"--rocm-device-lib-path={rocm / 'amdgcn' / 'bitcode'}",
                "--offload-arch=gfx908",
                f"-I{rocm / 'include'}",
                "-fno-gpu-rdc",
                "-fno-ident",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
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
        image = compiled.read_bytes()
        destination = output / "aiter_packed_gemm_gfx908.co"
        for kernel in KERNELS:
            image, _ = stamp_code_object.stamp(image, kernel, WORKGROUP_SIZE)
        output.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(image)
        records = []
        for kernel in KERNELS:
            arguments = metadata_arguments(image, kernel)
            if len(arguments) != len(ARGUMENT_NAMES):
                raise RuntimeError(
                    f"{kernel}: expected {len(ARGUMENT_NAMES)} arguments, "
                    f"found {len(arguments)}"
                )
            records.append(
                {
                    "kernel": kernel,
                    "code_object": destination.name,
                    "target": "amdgcn-amd-amdhsa--gfx908",
                    "arguments": arguments,
                    "workgroup_size": list(WORKGROUP_SIZE),
                    "workgroup_storage_bytes": 0,
                    "sha256": hashlib.sha256(image).hexdigest(),
                }
            )
    record = {
        "recipe": "aiter_packed_gemm_gfx908",
        "source": source.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "fork_source": FORK_SOURCE,
        "fork_source_sha256": hashlib.sha256(
            (fork / FORK_SOURCE).read_bytes()
        ).hexdigest(),
        "fork_revision": _fork_revision(fork),
        "compiler": str(clang),
        "kernels": records,
    }
    (output / "aiter_packed_gemm_gfx908.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).with_name("aiter_packed_gemm_gfx908.hip"),
    )
    parser.add_argument(
        "--fork",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "int8-aiter",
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
    record = build(args.source.resolve(), args.output, args.rocm, args.fork.resolve())
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
