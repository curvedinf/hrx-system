# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the int8-aiter gfx908 dense Q8_0 projection code objects.

The FlyDSL kernels in the int8-aiter fork are compiled for gfx908 and their
HSACO images are extracted from the MLIR modules. The images are checked
against their explicit argument layouts, stamped with the workgroup sizes the
provider declares, and written beside a record naming the fork revision, the
compiler, the argument layouts and the launch facts. Run under the GPU lease
with the fork on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


def _load_stamper():
    spec = importlib.util.spec_from_file_location(
        "stamp_code_object", Path(__file__).with_name("stamp_code_object.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stamp_code_object = _load_stamper()

SOURCE = "aiter/ops/flydsl/kernels/gfx908_q8_dense.py"
RECIPE = "aiter_q8_dense_gfx908"
RECORD = "aiter_q8_dense_gfx908.json"
GEMM_KERNEL = "aiter_q8_gemm_gfx908"
REDUCE_KERNEL = "aiter_q8_reduce_gfx908"
GEMM_GROUP_SEGMENT_FIXED_SIZE = 36864
REDUCE_GROUP_SEGMENT_FIXED_SIZE = 0

GEMM_ARGUMENTS = (
    ("count", "global_buffer", 8),
    ("input", "global_buffer", 8),
    ("weight", "global_buffer", 8),
    ("dst", "global_buffer", 8),
    ("M", "by_value", 4),
    ("K", "by_value", 4),
    ("N", "by_value", 4),
    ("stride", "by_value", 4),
    ("splits", "by_value", 4),
)
REDUCE_ARGUMENTS = (
    ("count", "global_buffer", 8),
    ("partial", "global_buffer", 8),
    ("output", "global_buffer", 8),
    ("M", "by_value", 4),
    ("N", "by_value", 4),
    ("splits", "by_value", 4),
)


def _expected_arguments(names):
    arguments = []
    offset = 0
    for index, (name, kind, size) in enumerate(names):
        arguments.append(
            {
                "index": index,
                "kind": kind,
                "size": size,
                "offset": offset,
                "name": name,
            }
        )
        offset += size
    return arguments


def _kernel_metadata(image: bytes, kernel: str) -> tuple[str, dict[str, object]]:
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    entry = kernels[0]
    if entry.get(".name") != kernel:
        raise RuntimeError(f"expected kernel {kernel!r}, got {entry.get('.name')!r}")
    target = metadata["amdhsa.target"]
    if "gfx908" not in target:
        raise RuntimeError(f"expected gfx908 target, got {target!r}")
    return target, entry


def metadata_arguments(image: bytes, kernel: str) -> list[dict[str, object]]:
    _, entry = _kernel_metadata(image, kernel)
    arguments = []
    for index, argument in enumerate(entry.get(".args", [])):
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


def _module_blob(compiled) -> bytes:
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu

    ir_text = compiled._keepalive._ir_text
    blob = None
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(ir_text)
        for op in module.body.operations:
            if op.operation.name != "gpu.binary":
                continue
            objects = ir.ArrayAttr(op.attributes["objects"])
            blob = bytes(gpu.ObjectAttr(objects[0]).object)
            break
    if not blob:
        raise RuntimeError("FlyDSL module carries no GPU code object")
    return blob


def _compile(fork: Path) -> tuple[dict[str, bytes], str]:
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels import gfx908_q8_dense

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    count = torch.tensor([32], dtype=torch.int32, device=device)
    x = torch.zeros((32, 128), dtype=torch.float32, device=device)
    weight = torch.zeros((4096 + 128 * 4 * 34,), dtype=torch.uint8, device=device)
    out = torch.zeros((64, 128), dtype=torch.float32, device=device)
    partial = torch.zeros((2 * 64 * 128,), dtype=torch.float32, device=device)
    gemm_ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, out.data_ptr(), assumed_align=4),
    ]
    gemm = flyc.compile(
        gfx908_q8_dense._gemm_kernel(),
        *gemm_ptrs,
        32,
        128,
        128,
        136,
        1,
        1,
        1,
        1,
        stream,
    )
    reduce_ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float32, partial.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float32, out.data_ptr(), assumed_align=4),
    ]
    reduce = flyc.compile(
        gfx908_q8_dense._reduce_kernel(),
        *reduce_ptrs,
        32,
        128,
        1,
        1,
        stream,
    )
    torch.cuda.synchronize()
    compiler = (
        f"FlyDSL {getattr(flydsl, '__version__', 'unknown')} / "
        f"torch {torch.__version__}"
    )
    return {
        GEMM_KERNEL: _module_blob(gemm),
        REDUCE_KERNEL: _module_blob(reduce),
    }, compiler


def _stamp_kernel(
    blob: bytes,
    kernel: str,
    workgroup_size: tuple[int, int, int],
    expected_arguments: list[dict[str, object]],
    fixed_size: int,
    destination: Path,
) -> dict[str, object]:
    image, _ = stamp_code_object.stamp(blob, kernel, workgroup_size)
    target, metadata = _kernel_metadata(image, kernel)
    arguments = metadata_arguments(image, kernel)
    for argument, expected in zip(arguments, expected_arguments):
        argument["name"] = expected["name"]
    if arguments != expected_arguments:
        raise RuntimeError(
            "the compiled kernel arguments differ from the layout:\n"
            f"  compiled: {arguments}\n  expected: {expected_arguments}"
        )
    if list(metadata.get(".reqd_workgroup_size", [])) != list(workgroup_size):
        raise RuntimeError("workgroup size was not stamped")
    if metadata.get(".group_segment_fixed_size") != fixed_size:
        raise RuntimeError(
            "unexpected fixed workgroup storage: "
            f"{metadata.get('.group_segment_fixed_size')}"
        )
    if metadata.get(".wavefront_size") != 64:
        raise RuntimeError("expected wave64 metadata")
    destination.write_bytes(image)
    return {
        "kernel": kernel,
        "code_object": destination.name,
        "target": target,
        "arguments": arguments,
        "workgroup_size": list(workgroup_size),
        "workgroup_storage_bytes": 0,
        "group_segment_fixed_size": fixed_size,
        "wavefront_size": 64,
        "sha256": hashlib.sha256(image).hexdigest(),
    }


def build(fork: Path, output: Path) -> dict[str, object]:
    source = fork / SOURCE
    source_bytes = source.read_bytes()
    blobs, compiler = _compile(fork)
    output.mkdir(parents=True, exist_ok=True)
    gemm = _stamp_kernel(
        blobs[GEMM_KERNEL],
        GEMM_KERNEL,
        (1024, 1, 1),
        _expected_arguments(GEMM_ARGUMENTS),
        GEMM_GROUP_SEGMENT_FIXED_SIZE,
        output / f"{GEMM_KERNEL}.co",
    )
    reduce = _stamp_kernel(
        blobs[REDUCE_KERNEL],
        REDUCE_KERNEL,
        (256, 1, 1),
        _expected_arguments(REDUCE_ARGUMENTS),
        REDUCE_GROUP_SEGMENT_FIXED_SIZE,
        output / f"{REDUCE_KERNEL}.co",
    )
    record = {
        "recipe": RECIPE,
        "source": SOURCE,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "fork_revision": _fork_revision(fork),
        "compiler": compiler,
        "kernels": [gemm, reduce],
    }
    (output / RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    record = build(args.fork.resolve(), args.output)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
