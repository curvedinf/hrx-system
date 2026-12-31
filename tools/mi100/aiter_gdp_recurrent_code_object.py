# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the int8-aiter gfx908 GDN decode recurrence object.

The FlyDSL kernel in the int8-aiter fork is compiled for gfx908 and its HSACO
image is taken from the MLIR module. The image is checked against its explicit
argument layout, stamped with the provider's 64-lane workgroup size, and
written beside a record naming the fork revision, compiler, argument layout
and launch facts. Run under the GPU lease with the fork on PYTHONPATH.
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

SOURCE = "aiter/ops/flydsl/kernels/gfx908_gdp_recurrent.py"
RECIPE = "aiter_gdp_recurrent_gfx908"
RECORD = "aiter_gdp_recurrent_gfx908.json"
KERNEL = "aiter_gdp_recurrent_gfx908"
WORKGROUP_SIZE = (64, 1, 1)
ARGUMENTS = (
    ("epoch", "global_buffer", 8, 4),
    ("rows", "global_buffer", 8, 8),
    ("query", "global_buffer", 8, 4),
    ("key", "global_buffer", 8, 4),
    ("value", "global_buffer", 8, 4),
    ("decays", "global_buffer", 8, 4),
    ("betas", "global_buffer", 8, 4),
    ("state", "global_buffer", 8, 4),
    ("output", "global_buffer", 8, 4),
    ("layer", "by_value", 8, 0),
)


def _expected_arguments():
    arguments = []
    offset = 0
    for index, (name, kind, size, _) in enumerate(ARGUMENTS):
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


def _kernel_metadata(image: bytes) -> tuple[str, dict[str, object]]:
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    entry = kernels[0]
    if entry.get(".name") != KERNEL:
        raise RuntimeError(
            f"expected kernel {KERNEL!r}, got {entry.get('.name')!r}"
        )
    target = metadata["amdhsa.target"]
    if "gfx908" not in target:
        raise RuntimeError(f"expected gfx908 target, got {target!r}")
    return target, entry


def metadata_arguments(image: bytes) -> list[dict[str, object]]:
    _, entry = _kernel_metadata(image)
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


def _compile(fork: Path) -> tuple[bytes, str]:
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels import gfx908_gdp_recurrent

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    buf = torch.zeros(256, dtype=torch.uint8, device=device)
    epoch = torch.zeros(64, dtype=torch.int32, device=device)
    rows = torch.zeros(64, dtype=torch.int64, device=device)
    args = [
        (fx.Uint8, epoch, 4),
        (fx.Uint8, rows, 8),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
        (fx.Uint8, buf, 16),
    ]
    ptrs = [
        flyc.from_c_void_p(kind, tensor.data_ptr(), assumed_align=align)
        for kind, tensor, align in args
    ]
    compiled = flyc.compile(
        gfx908_gdp_recurrent.recurrent_kernel(),
        *ptrs,
        0,
        1,
        stream,
    )
    torch.cuda.synchronize()
    compiler = (
        f"FlyDSL {getattr(flydsl, '__version__', 'unknown')} / "
        f"torch {torch.__version__}"
    )
    return _module_blob(compiled), compiler


def build(fork: Path, output: Path) -> dict[str, object]:
    source = fork / SOURCE
    source_bytes = source.read_bytes()
    blob, compiler = _compile(fork)
    output.mkdir(parents=True, exist_ok=True)
    image, _ = stamp_code_object.stamp(blob, KERNEL, WORKGROUP_SIZE)
    target, metadata = _kernel_metadata(image)
    arguments = metadata_arguments(image)
    expected = _expected_arguments()
    if arguments != expected:
        raise RuntimeError(
            "compiled kernel arguments differ from the layout:\n"
            f"  compiled: {arguments}\n  expected: {expected}"
        )
    if list(metadata.get(".reqd_workgroup_size", [])) != [64, 1, 1]:
        raise RuntimeError("workgroup size was not stamped")
    if metadata.get(".group_segment_fixed_size") != 0:
        raise RuntimeError(
            "unexpected fixed workgroup storage: "
            f"{metadata.get('.group_segment_fixed_size')}"
        )
    if metadata.get(".wavefront_size") != 64:
        raise RuntimeError("expected wave64 metadata")
    destination = output / f"{KERNEL}.co"
    destination.write_bytes(image)
    record = {
        "recipe": RECIPE,
        "source": SOURCE,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "fork_revision": _fork_revision(fork),
        "compiler": compiler,
        "kernels": [
            {
                "kernel": KERNEL,
                "code_object": destination.name,
                "target": target,
                "arguments": arguments,
                "workgroup_size": list(WORKGROUP_SIZE),
                "workgroup_storage_bytes": 0,
                "group_segment_fixed_size": 0,
                "wavefront_size": 64,
                "sha256": hashlib.sha256(image).hexdigest(),
            }
        ],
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
