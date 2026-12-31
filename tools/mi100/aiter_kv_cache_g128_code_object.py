# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the int8-aiter gfx908 G128 paged KV-cache writer code object.

The fork's FlyDSL writer compiles for gfx908 with one 64-lane wave per
(token, head, 128-channel group). Its HSACO image is taken from the MLIR
module, stamped with the provider's required workgroup size, checked against
the explicit argument layout, and written beside a record naming the fork
revision, compiler, ABI and launch facts. Run under the GPU lease with the
fork on PYTHONPATH.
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

SOURCE = "aiter/ops/flydsl/kernels/gfx908_kv_cache_g128.py"
RECIPE = "aiter_kv_cache_g128_gfx908"
RECORD = "aiter_kv_cache_g128_gfx908.json"
# FlyDSL names the nested kernel function `write`; the generated symbol for
# the head-dim 256 specialization is `write_0`.
KERNEL = "write_0"
WORKGROUP_SIZE = (64, 1, 1)
ARGUMENTS = (
    ("cache", "global_buffer", 8),
    ("cache16", "global_buffer", 8),
    ("key", "global_buffer", 8),
    ("value", "global_buffer", 8),
    ("slots", "global_buffer", 8),
    ("head_count", "by_value", 4),
    ("block_size", "by_value", 4),
    ("half", "by_value", 4),
    ("stride_key_tok", "by_value", 8),
    ("stride_key_head", "by_value", 8),
    ("stride_val_tok", "by_value", 8),
    ("stride_val_head", "by_value", 8),
)


def _expected_arguments():
    arguments = []
    offset = 0
    for index, (name, kind, size) in enumerate(ARGUMENTS):
        align = 8 if kind == "global_buffer" else size
        offset = (offset + align - 1) // align * align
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
        raise RuntimeError(f"expected kernel {KERNEL!r}, got {entry.get('.name')!r}")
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
    from aiter.ops.flydsl.kernels import gfx908_kv_cache_g128 as writer

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    tokens, heads, dim, block_size = 1, 2, 256, 16
    half = ((dim + (dim // 128) * 2 + 15) // 16) * 16
    cache = torch.zeros(
        (2, heads, block_size, 2 * half), dtype=torch.int8, device=device
    )
    key = torch.zeros((tokens, heads, dim), dtype=torch.float16, device=device)
    value = torch.zeros((tokens, heads, dim), dtype=torch.float16, device=device)
    slots = torch.zeros((tokens,), dtype=torch.int64, device=device)
    compiled = flyc.compile(
        writer._kernel(dim),
        flyc.from_c_void_p(fx.Int8, cache.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Float16, cache.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float16, key.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float16, value.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Int64, slots.data_ptr(), assumed_align=8),
        heads,
        block_size,
        half,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        tokens,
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
    if len(arguments) != len(expected):
        raise RuntimeError(
            f"compiled kernel has {len(arguments)} arguments, expected {len(expected)}"
        )
    for argument, want in zip(arguments, expected):
        argument["name"] = want["name"]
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
    destination = output / f"aiter_kv_cache_g128_gfx908.co"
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
