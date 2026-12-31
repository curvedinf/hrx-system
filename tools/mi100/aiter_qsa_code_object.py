# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract the three int8-aiter gfx908 QSA code objects.

The fork's FlyDSL indexer scorer, union planner and union attention kernels
are compiled for gfx908; each HSACO image is taken from its MLIR module and
stamped with the 256-lane workgroup its provider declares. The record names
the fork revision, compiler, explicit ABI and launch facts. Run under the GPU
lease with the fork on PYTHONPATH.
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

RECIPE = "aiter_qsa_gfx908"
RECORD = "aiter_qsa_gfx908.json"
WORKGROUP_SIZE = (256, 1, 1)
PLAN_WIDTH = 2048

INDEXER_ARGUMENTS = (
    ("q", "global_buffer", 8),
    ("k_cache", "global_buffer", 8),
    ("page_table", "global_buffer", 8),
    ("token_to_req", "global_buffer", 8),
    ("positions", "global_buffer", 8),
    ("seq_lens", "global_buffer", 8),
    ("logits", "global_buffer", 8),
    ("visible_out", "global_buffer", 8),
    ("stride_q_row", "by_value", 8),
    ("stride_q_head", "by_value", 8),
    ("stride_q_dim", "by_value", 8),
    ("stride_cache_block", "by_value", 8),
    ("stride_cache_token", "by_value", 8),
    ("stride_cache_dim", "by_value", 8),
    ("stride_table_req", "by_value", 8),
    ("stride_table_page", "by_value", 8),
    ("stride_logits_row", "by_value", 8),
    ("rows", "by_value", 4),
    ("columns", "by_value", 4),
    ("num_pages", "by_value", 4),
    ("num_requests", "by_value", 4),
    ("table_width", "by_value", 4),
    ("page_size", "by_value", 4),
    ("ratio", "by_value", 4),
    ("divisor", "by_value", 4),
    ("tile_groups", "by_value", 4),
)
PLAN_ARGUMENTS = (
    ("indices", "global_buffer", 8),
    ("pages", "global_buffer", 8),
    ("masks", "global_buffer", 8),
    ("counts", "global_buffer", 8),
    ("token_to_req", "global_buffer", 8),
    ("block_table", "global_buffer", 8),
    ("table_width", "by_value", 4),
    ("page_tokens", "by_value", 4),
    ("num_pages", "by_value", 4),
    ("rows", "by_value", 4),
)
ATTN_ARGUMENTS = (
    ("q", "global_buffer", 8),
    ("q_row_stride", "by_value", 8),
    ("q_head_stride", "by_value", 8),
    ("cache", "global_buffer", 8),
    ("cache_page_stride", "by_value", 8),
    ("cache_token_stride", "by_value", 8),
    ("page_tokens", "by_value", 4),
    ("half", "by_value", 4),
    ("pages", "global_buffer", 8),
    ("masks", "global_buffer", 8),
    ("counts", "global_buffer", 8),
    ("cap", "by_value", 4),
    ("out", "global_buffer", 8),
    ("o_row_stride", "by_value", 8),
    ("o_head_stride", "by_value", 8),
    ("num_rows", "by_value", 4),
    ("scale_log2", "by_value", 4),
)
EXPECTED = {
    "indexer": ("aiter_qsa_indexer_score_gfx908", INDEXER_ARGUMENTS, 17664),
    "plan": ("aiter_qsa_union_plan_gfx908", PLAN_ARGUMENTS, 50180),
    "attn": ("aiter_qsa_union_attn_gfx908", ATTN_ARGUMENTS, 40960),
}


def _expected_arguments(names):
    arguments = []
    offset = 0
    for index, (name, kind, size) in enumerate(names):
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


def _kernel_entry(image: bytes):
    _, offset, size = stamp_code_object._note_section(image)
    metadata = stamp_code_object._parse_note(image[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise RuntimeError(f"expected one kernel, found {len(kernels)}")
    target = metadata["amdhsa.target"]
    if "gfx908" not in target:
        raise RuntimeError(f"expected gfx908 target, got {target!r}")
    return target, kernels[0]


def metadata_arguments(image: bytes):
    _, entry = _kernel_entry(image)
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


def _ptr(kind, tensor, align):
    import flydsl.compiler as flyc

    return flyc.from_c_void_p(kind, tensor.data_ptr(), assumed_align=align)


def _compile(fork: Path) -> tuple[dict[str, bytes], str]:
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl.kernels import (
        gfx908_qsa_indexer_score as indexer,
        gfx908_qsa_union_attn as attn,
        gfx908_qsa_union_plan as plan,
    )

    device = torch.device("cuda")
    stream = fx.Stream(torch.cuda.current_stream(device))
    blobs: dict[str, bytes] = {}

    # Indexer scorer: sixteen rows, two requests, eight-column table.
    q = torch.zeros((16, 4, 128), dtype=torch.float16, device=device)
    k_cache = torch.zeros((2, 16, 1, 128), dtype=torch.float16, device=device)
    page_table = torch.zeros((2, 2), dtype=torch.int32, device=device)
    token_to_req = torch.zeros((16,), dtype=torch.int32, device=device)
    positions = torch.zeros((16,), dtype=torch.int32, device=device)
    seq_lens = torch.full((2,), 8, dtype=torch.int32, device=device)
    logits = torch.zeros((16, 8), dtype=torch.int64, device=device)
    visible = torch.zeros((16,), dtype=torch.int32, device=device)
    score = flyc.compile(
        indexer._kernel(),
        _ptr(fx.Float16, q, 16),
        _ptr(fx.Float16, k_cache, 16),
        _ptr(fx.Int32, page_table, 4),
        _ptr(fx.Int32, token_to_req, 4),
        _ptr(fx.Int32, positions, 4),
        _ptr(fx.Int32, seq_lens, 4),
        _ptr(fx.Int64, logits, 8),
        _ptr(fx.Int32, visible, 4),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        16,
        8,
        2,
        2,
        2,
        16,
        4,
        128.0**0.5,
        4,
        stream,
    )
    # Union planner: one group of sixteen rows with an all-zero selection.
    indices = torch.full((16, PLAN_WIDTH), -1, dtype=torch.int32, device=device)
    pages = torch.zeros((1, 4096), dtype=torch.int32, device=device)
    masks = torch.zeros((1, 2, 4096), dtype=torch.int32, device=device)
    counts = torch.zeros((1,), dtype=torch.int32, device=device)
    block_table = torch.zeros((2, 2), dtype=torch.int32, device=device)
    plan_compiled = flyc.compile(
        plan._kernel(PLAN_WIDTH),
        _ptr(fx.Int32, indices, 4),
        _ptr(fx.Int32, pages, 4),
        _ptr(fx.Int32, masks, 4),
        _ptr(fx.Int32, counts, 4),
        _ptr(fx.Int32, token_to_req, 4),
        _ptr(fx.Int32, block_table, 4),
        2,
        16,
        2,
        16,
        stream,
    )
    blobs["plan"] = _module_blob(plan_compiled)
    # Union attention: one empty group (no selected blocks).
    cache = torch.zeros((1, 1, 16, 544), dtype=torch.int8, device=device)
    q_attn = torch.zeros((16, 4, 256), dtype=torch.float16, device=device)
    out = torch.zeros((16, 4, 256), dtype=torch.float16, device=device)
    attn_compiled = flyc.compile(
        attn._kernel(0),
        _ptr(fx.Float16, q_attn, 8),
        q_attn.stride(0),
        q_attn.stride(1),
        _ptr(fx.Int8, cache, 16),
        cache.stride(0),
        cache.stride(2),
        16,
        272,
        _ptr(fx.Int32, pages, 4),
        _ptr(fx.Int32, masks, 4),
        _ptr(fx.Int32, counts, 4),
        4096,
        _ptr(fx.Float16, out, 8),
        out.stride(0),
        out.stride(1),
        16,
        0.04332169878499658,
        stream,
    )
    blobs["indexer"] = _module_blob(score)
    blobs["attn"] = _module_blob(attn_compiled)
    torch.cuda.synchronize()
    compiler = (
        f"FlyDSL {getattr(flydsl, '__version__', 'unknown')} / "
        f"torch {torch.__version__}"
    )
    return blobs, compiler


def build(fork: Path, output: Path) -> dict[str, object]:
    sources = {
        "indexer": "aiter/ops/flydsl/kernels/gfx908_qsa_indexer_score.py",
        "plan": "aiter/ops/flydsl/kernels/gfx908_qsa_union_plan.py",
        "attn": "aiter/ops/flydsl/kernels/gfx908_qsa_union_attn.py",
    }
    blobs, compiler = _compile(fork)
    output.mkdir(parents=True, exist_ok=True)
    kernels = []
    for label, blob in blobs.items():
        kernel_name, layout, fixed_size = EXPECTED[label]
        code_name = f"aiter_qsa_{label}_gfx908"
        destination = output / f"{code_name}.co"
        image, _ = stamp_code_object.stamp(blob, kernel_name, WORKGROUP_SIZE)
        target, entry = _kernel_entry(image)
        arguments = metadata_arguments(image)
        expected = _expected_arguments(layout)
        for argument, want in zip(arguments, expected):
            argument["name"] = want["name"]
        if arguments != expected:
            raise RuntimeError(
                f"{label}: compiled kernel arguments differ from layout:\n"
                f"  compiled: {arguments}\n  expected: {expected}"
            )
        if list(entry.get(".reqd_workgroup_size", [])) != list(WORKGROUP_SIZE):
            raise RuntimeError(f"{label}: workgroup size was not stamped")
        if entry.get(".wavefront_size") != 64:
            raise RuntimeError(f"{label}: expected wave64 metadata")
        if entry.get(".group_segment_fixed_size") != fixed_size:
            raise RuntimeError(
                f"{label}: unexpected fixed shared storage "
                f"{entry.get('.group_segment_fixed_size')} != {fixed_size}"
            )
        destination.write_bytes(image)
        source = sources[label]
        kernels.append(
            {
                "label": label,
                "kernel": kernel_name,
                "code_object": destination.name,
                "target": target,
                "source": source,
                "source_sha256": hashlib.sha256(
                    (fork / source).read_bytes()
                ).hexdigest(),
                "arguments": arguments,
                "workgroup_size": list(WORKGROUP_SIZE),
                "group_segment_fixed_size": fixed_size,
                "wavefront_size": 64,
                "sha256": hashlib.sha256(image).hexdigest(),
            }
        )
    record = {
        "recipe": RECIPE,
        "fork_revision": _fork_revision(fork),
        "compiler": compiler,
        "plan_width": PLAN_WIDTH,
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
    args.output.mkdir(parents=True, exist_ok=True)
    record = build(args.fork.resolve(), args.output)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
