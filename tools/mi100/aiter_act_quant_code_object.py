# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the int8-aiter gfx908 G128 activation quantization code object."""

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

SOURCE = "aiter/ops/flydsl/kernels/gfx908_act_quant.py"
RECIPE = "aiter_act_quant_gfx908"
RECORD = "aiter_act_quant_gfx908.json"
KERNEL = "aiter_act_quant_g128_gfx908"
WORKGROUP_SIZE = (256, 1, 1)


def _entry(image: bytes):
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    return metadata["amdhsa.target"], kernels[0]


def metadata_arguments(image: bytes):
    _, entry = _entry(image)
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
    from aiter.ops.flydsl.kernels import gfx908_act_quant as act_quant

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    x = torch.zeros((4, 128), dtype=torch.float16, device=device)
    q = torch.zeros((4, 128), dtype=torch.int8, device=device)
    s = torch.zeros((4, 1), dtype=torch.float32, device=device)
    sums = torch.zeros((1,), dtype=torch.int32, device=device)
    ptrs = [
        flyc.from_c_void_p(fx.Float16, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Int8, q.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Float32, s.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, sums.data_ptr(), assumed_align=4),
    ]
    compiled = flyc.compile(act_quant._kernel(False), *ptrs, 128, 4, 1, stream)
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
    target, entry = _entry(image)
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
                "arguments": metadata_arguments(image),
                "workgroup_size": list(WORKGROUP_SIZE),
                "group_segment_fixed_size": entry.get(".group_segment_fixed_size"),
                "wavefront_size": entry.get(".wavefront_size"),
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
    record = build(args.fork.resolve(), args.output)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
