# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the gfx908 G128 consumer preparation code objects.

The fork's FlyDSL Q8_0-to-GS128 weight scale kernel and fp16-to-fp32 scale
cast kernel are compiled and stamped with their 256-lane workgroups. Run under
the GPU lease with the fork on PYTHONPATH.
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

SOURCE = "aiter/ops/flydsl/kernels/gfx908_g128_consumer_prep.py"
RECIPE = "aiter_g128_consumer_prep_gfx908"
RECORD = "aiter_g128_consumer_prep_gfx908.json"
WORKGROUP_SIZE = (256, 1, 1)
KERNELS = {
    "scales": "aiter_q8_g128_scales_gfx908",
    "cast": "aiter_g128_scale_cast_gfx908",
}


def _kernel_entry(image: bytes, kernel: str):
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    entries = [
        entry for entry in metadata["amdhsa.kernels"] if entry.get(".name") == kernel
    ]
    if len(entries) != 1:
        raise RuntimeError(f"expected one kernel named {kernel!r}")
    target = metadata["amdhsa.target"]
    if "gfx908" not in target:
        raise RuntimeError(f"expected gfx908 target, got {target!r}")
    return target, entries[0]


def metadata_arguments(image: bytes, kernel: str):
    _, entry = _kernel_entry(image, kernel)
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
    from aiter.ops.flydsl.kernels import gfx908_g128_consumer_prep as prep

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    weight = torch.zeros((16, 128), dtype=torch.int8, device=device)
    scales = torch.zeros((4, 4), dtype=torch.float32, device=device)
    scales_compiled = flyc.compile(
        prep._scales_kernel(),
        flyc.from_c_void_p(fx.Int8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, scales.data_ptr(), assumed_align=4),
        4,
        4,
        1,
        1,
        256,
        stream,
    )
    source = torch.zeros((16,), dtype=torch.float16, device=device)
    target = torch.zeros((16,), dtype=torch.float32, device=device)
    cast_compiled = flyc.compile(
        prep._cast_kernel(),
        flyc.from_c_void_p(fx.Float16, source.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float32, target.data_ptr(), assumed_align=4),
        16,
        1,
        256,
        stream,
    )
    torch.cuda.synchronize()
    compiler = (
        f"FlyDSL {getattr(flydsl, '__version__', 'unknown')} / "
        f"torch {torch.__version__}"
    )
    return {
        "scales": _module_blob(scales_compiled),
        "cast": _module_blob(cast_compiled),
    }, compiler


def build(fork: Path, output: Path) -> dict[str, object]:
    source_bytes = (fork / SOURCE).read_bytes()
    blobs, compiler = _compile(fork)
    output.mkdir(parents=True, exist_ok=True)
    kernels = []
    for label, kernel in KERNELS.items():
        image, _ = stamp_code_object.stamp(blobs[label], kernel, WORKGROUP_SIZE)
        target, entry = _kernel_entry(image, kernel)
        arguments = metadata_arguments(image, kernel)
        if list(entry.get(".reqd_workgroup_size", [])) != list(WORKGROUP_SIZE):
            raise RuntimeError(f"{label}: workgroup size was not stamped")
        if entry.get(".wavefront_size") != 64:
            raise RuntimeError(f"{label}: expected wave64 metadata")
        destination = output / f"{kernel}.co"
        destination.write_bytes(image)
        kernels.append(
            {
                "label": label,
                "kernel": kernel,
                "code_object": destination.name,
                "target": target,
                "arguments": arguments,
                "workgroup_size": list(WORKGROUP_SIZE),
                "group_segment_fixed_size": entry.get(".group_segment_fixed_size"),
                "wavefront_size": 64,
                "sha256": hashlib.sha256(image).hexdigest(),
            }
        )
    record = {
        "recipe": RECIPE,
        "source": SOURCE,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "fork_revision": _fork_revision(fork),
        "compiler": compiler,
        "kernels": kernels,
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
