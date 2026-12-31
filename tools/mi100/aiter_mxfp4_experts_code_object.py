# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the int8-aiter gfx908 grouped MXFP4 expert code object.

The FlyDSL kernel in the int8-aiter fork is compiled for gfx908 and its
HSACO image is extracted from the MLIR module. The image is checked against
the explicit grouped-projection ABI, stamped with the 256-thread workgroup
it declares, and written beside a record naming the fork revision, the
compiler and the argument layout. Run under the GPU lease with the fork on
PYTHONPATH.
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

KERNEL = "aiter_mxfp4_experts_gfx908"
SOURCE = "aiter/ops/flydsl/kernels/gfx908_mxfp4_experts.py"
WORKGROUP_SIZE = (256, 1, 1)
# One 256-thread 64-row x 64-column workgroup: 18,176 bytes of LDS for the
# staged activation and weight tiles, packed row metadata and replay state.
GROUP_SEGMENT_FIXED_SIZE = 18176
ARGUMENT_NAMES = (
    "count",
    "occupied",
    "tiles",
    "map",
    "input",
    "factors",
    "weight",
    "output",
    "kind",
    "G",
    "M",
    "K",
    "N",
    "X",
    "T",
    "minimum",
    "clip",
)
ARGUMENT_LAYOUT = (("global_buffer", 8),) * 8 + (("by_value", 4),) * 9
EXPECTED_ARGUMENTS = [
    {
        "index": index,
        "name": name,
        "kind": kind,
        "size": size,
        "offset": index * 8 if index < 8 else 64 + (index - 8) * 4,
    }
    for index, (name, (kind, size)) in enumerate(zip(ARGUMENT_NAMES, ARGUMENT_LAYOUT))
]


def _kernel_metadata(image: bytes) -> tuple[str, dict[str, object]]:
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    kernel = kernels[0]
    if kernel.get(".name") != KERNEL:
        raise RuntimeError(f"expected kernel {KERNEL!r}, got {kernel.get('.name')!r}")
    target = metadata["amdhsa.target"]
    if "gfx908" not in target:
        raise RuntimeError(f"expected gfx908 target, got {target!r}")
    return target, kernel


def metadata_arguments(image: bytes) -> list[dict[str, object]]:
    _, kernel = _kernel_metadata(image)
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
    for argument, expected in zip(arguments, EXPECTED_ARGUMENTS):
        argument["name"] = expected["name"]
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


def _compile_hsaco(fork: Path) -> tuple[bytes, str]:
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels import gfx908_mxfp4_experts
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu

    device = torch.device("cuda")
    count = torch.tensor([32, 0, 0], dtype=torch.int32, device=device)
    occupied = torch.tensor([64], dtype=torch.int32, device=device)
    tiles = torch.tensor([0], dtype=torch.int32, device=device)
    mapping = torch.arange(64, dtype=torch.int32, device=device)
    x = torch.zeros((32, 128), dtype=torch.float16, device=device)
    factors = torch.ones((32, 2), dtype=torch.float32, device=device)
    weight = torch.zeros((2 * 64 * 4 * 17,), dtype=torch.uint8, device=device)
    out = torch.zeros((64, 64), dtype=torch.float32, device=device)
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, occupied.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, tiles.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, mapping.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float16, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Float32, factors.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, out.data_ptr(), assumed_align=4),
    ]
    stream = fx.Stream(torch.cuda.current_stream(device))
    compiled = flyc.compile(
        gfx908_mxfp4_experts._kernel(),
        *ptrs,
        5,
        64,
        32,
        128,
        64,
        2,
        2,
        16,
        1,
        1,
        1,
        stream,
    )
    torch.cuda.synchronize()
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
    compiler = (
        f"FlyDSL {getattr(flydsl, '__version__', 'unknown')} / "
        f"torch {torch.__version__}"
    )
    return blob, compiler


def build(fork: Path, output: Path) -> dict[str, object]:
    source = fork / SOURCE
    source_bytes = source.read_bytes()
    blob, compiler = _compile_hsaco(fork)
    image, _ = stamp_code_object.stamp(blob, KERNEL, WORKGROUP_SIZE)
    _, kernel = _kernel_metadata(image)
    arguments = metadata_arguments(image)
    if arguments != EXPECTED_ARGUMENTS:
        raise RuntimeError(
            "the compiled kernel arguments differ from the layout:\n"
            f"  compiled: {arguments}\n  expected: {EXPECTED_ARGUMENTS}"
        )
    if list(kernel.get(".reqd_workgroup_size", [])) != list(WORKGROUP_SIZE):
        raise RuntimeError("workgroup size was not stamped")
    if kernel.get(".group_segment_fixed_size") != GROUP_SEGMENT_FIXED_SIZE:
        raise RuntimeError(
            "unexpected fixed workgroup storage: "
            f"{kernel.get('.group_segment_fixed_size')}"
        )
    if kernel.get(".wavefront_size") != 64:
        raise RuntimeError("expected wave64 metadata")
    target, _ = _kernel_metadata(image)
    destination = output / f"{KERNEL}.co"
    destination.write_bytes(image)
    record = {
        "recipe": "aiter_mxfp4_experts_gfx908",
        "kernel": KERNEL,
        "code_object": destination.name,
        "target": target,
        "arguments": arguments,
        "workgroup_size": list(WORKGROUP_SIZE),
        "workgroup_storage_bytes": 0,
        "group_segment_fixed_size": GROUP_SEGMENT_FIXED_SIZE,
        "wavefront_size": 64,
        "source": SOURCE,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "fork_revision": _fork_revision(fork),
        "compiler": compiler,
        "sha256": hashlib.sha256(image).hexdigest(),
    }
    (output / f"{KERNEL}.json").write_text(json.dumps(record, indent=2) + "\n")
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
