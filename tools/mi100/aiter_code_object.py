# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Extract a compiled int8-aiter Triton kernel as a gfx908 code object.

Runs on the node: the fork's kernel is compiled by Triton with an isolated
cache, the code object's ABI is checked against the recipe, and the code
object is written beside a provenance record naming the fork revision, the
compiler and the ABI. The int8-vllm environment provides torch, Triton and
the fork itself; run it under the GPU lease.

The code object declares no required workgroup size, as Triton kernels do
not. ``stamp_code_object.py`` writes in the size the kernel was compiled for
before Loom dispatches it, and the Triton kernel's shared memory is the
``workgroup_storage_bytes`` a ``kernel.extern`` declares.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RECIPE = "rms_norm_g128_fp32"


# The fork's ``_rms_norm_g128``: six pointers, the two row strides and the
# row count as 32-bit integers, epsilon as a 32-bit float, then the two
# scratch pointers Triton appends. The column count, the block size and the
# program count are constants of the compiled kernel.
RMS_NORM_G128_ABI = [
    ("input", "global_buffer", 8),
    ("output", "global_buffer", 8),
    ("weight", "global_buffer", 8),
    ("rsigma", "global_buffer", 8),
    ("q", "global_buffer", 8),
    ("scales", "global_buffer", 8),
    ("input_row_stride", "by_value", 4),
    ("output_row_stride", "by_value", 4),
    ("n_rows", "by_value", 4),
    ("epsilon", "by_value", 4),
    ("global_scratch", "global_buffer", 8),
    ("profile_scratch", "global_buffer", 8),
]


def kernel_metadata(code_object):
    """Reads the target and the one kernel's AMDGPU metadata of a code object.

    A code object with other than one kernel is refused: the recipe names
    one.
    """
    # The stamper is loaded by path. Invoked by path, this script cannot
    # import a sibling through the repository: a regular package named tools
    # elsewhere on the path would shadow it.
    spec = importlib.util.spec_from_file_location(
        "stamp_code_object", Path(__file__).with_name("stamp_code_object.py")
    )
    stamp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stamp)

    _, offset, size = stamp._note_section(code_object)
    metadata = stamp._parse_note(code_object[offset : offset + size])
    kernels = metadata["amdhsa.kernels"]
    if len(kernels) != 1:
        raise SystemExit(f"expected one kernel, found {len(kernels)}")
    return metadata["amdhsa.target"], kernels[0]


def metadata_arguments(code_object):
    """Reads the kernel's arguments and the launch facts its metadata reflects."""
    target, kernel = kernel_metadata(code_object)
    return {
        "name": kernel[".name"],
        "target": target,
        "args": [(arg.get(".value_kind"), arg[".size"]) for arg in kernel[".args"]],
        "reqd_workgroup_size": kernel.get(".reqd_workgroup_size"),
        "max_flat_workgroup_size": kernel.get(".max_flat_workgroup_size"),
        "group_segment_fixed_size": kernel.get(".group_segment_fixed_size"),
        "wavefront_size": kernel[".wavefront_size"],
    }


def compile_rms_norm_g128_fp32(cache_dir):
    """Compiles the fork's FP32 ``rms_norm_g128`` once and returns its files."""
    import torch
    from aiter.ops.triton.normalization import rmsnorm_g128

    x = torch.zeros((256, 4096), device="cuda", dtype=torch.float32)
    weight = torch.ones((4096,), device="cuda", dtype=torch.float32)
    rmsnorm_g128.rms_norm_g128(x, weight, 1e-6)
    torch.cuda.synchronize()
    objects = sorted(cache_dir.rglob("_rms_norm_g128.hsaco"))
    if len(objects) != 1:
        raise SystemExit(
            f"expected one compiled kernel in the isolated cache, found {len(objects)}"
        )
    # Triton records the launch beside the code object.
    record = json.loads(objects[0].with_suffix(".json").read_text())
    return objects[0].read_bytes(), record["shared"], record["num_warps"]


def fork_revision():
    from aiter.ops.triton.normalization import rmsnorm_g128

    fork = Path(rmsnorm_g128.__file__).resolve().parents[4]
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
    return str(fork), revision, status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path, help="code object to write")
    parser.add_argument(
        "--recipe", default=RECIPE, choices=[RECIPE], help="kernel to compile"
    )
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="loom-aiter-triton-") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        code_object, shared, num_warps = compile_rms_norm_g128_fp32(Path(cache))
    import triton

    facts = metadata_arguments(code_object)
    expected = [(kind, size) for _, kind, size in RMS_NORM_G128_ABI]
    if facts["args"] != expected:
        raise SystemExit(
            "the compiled kernel's arguments differ from the recipe:\n"
            f"  compiled: {facts['args']}\n"
            f"  recipe:   {expected}"
        )
    fork, revision, status = fork_revision()
    record = {
        "recipe": args.recipe,
        "kernel": facts["name"],
        "target": facts["target"],
        "arguments": [
            {"name": name, "kind": kind, "size": size}
            for name, kind, size in RMS_NORM_G128_ABI
        ],
        "num_warps": num_warps,
        "workgroup_size": [num_warps * facts["wavefront_size"], 1, 1],
        "max_flat_workgroup_size": facts["max_flat_workgroup_size"],
        "group_segment_fixed_size": facts["group_segment_fixed_size"],
        "shared_memory_bytes": shared,
        "compiler": f"triton {triton.__version__}",
        "fork": fork,
        "fork_revision": revision,
        "fork_tracked_changes": status,
        "sha256": hashlib.sha256(code_object).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(code_object)
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
