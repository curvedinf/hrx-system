# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Extract the actual one-dispatch Q8 specializations for q8_reference.hip."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

SHAPES = (
    (5120, 5),
    (3072, 24),
    (3072, 768),
    (768, 3072),
    (3072, 4096),
    (4096, 3072),
    (3072, 12288),
    (12288, 3072),
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands():
    """Instantiate the public projection template without changing providers."""
    text = """template.decl @llm.projection.matrix(%rows: index, %K: index,
  %N: index, %tag: index, %B: index, %count: buffer, %input: buffer,
  %weight: view<[%B]xi8>, %output: buffer)
"""
    for k, n in SHAPES:
        text += f"""
command.def public @bench_k{k}_n{n}.actual() launch(
    %count: buffer, %x: buffer, %w: buffer, %y: buffer) {{
  %m = index.constant 1 : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %q8 = index.constant 8 : index
  %bytes = index.constant {k // 32 * 34 * n} : index
  %origin = index.constant 0 : offset
  %weights = buffer.view %w[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(
      %m, %k, %n, %q8, %bytes, %count, %x, %weights, %y) :
      (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)
  command.return
}}
"""
    return text


def projection(text, k, n):
    """Require a direct grid, three scalars and four unshifted bindings."""
    command, product = text.split("\n}\n", 1)
    constants = dict(re.findall(r"(%\w+) = cmd.constant\.\w+ (-?\d+)", command))
    bindings = re.findall(
        r"(%\w+) = resource<command_input> \{index = (\d+), source_type = buffer\}",
        command,
    )
    require([p[1] for p in bindings] == list("0123"), "unexpected Q8 bindings")
    require(command.count("cmd.dispatch.") == 1, "expected exactly one dispatch")
    (dispatch,) = re.findall(
        r"cmd.dispatch.direct<[^>]+>\[([^\]]+)\]\(([^)]+)\)", command
    )
    grid, args = [s.split(", ") for s in dispatch]
    x, y, z = [int(constants[v]) for v in grid]
    require(
        0 < x <= n and y == z == 1 and len(args) == 15, "unexpected launch geometry"
    )
    size = k // 32 * 34 * n
    require(
        [int(constants[v]) for v in args[:3]] == [k, n, size],
        "projection dimensions differ",
    )
    lengths = [12, k * 4, size, n * 4]
    for i, (binding, _) in enumerate(bindings):
        index = 3 + 3 * i
        require(
            args[index] == binding and constants[args[index + 1]] == "0",
            "reordered binding or nonzero offset",
        )
        require(
            int(constants[args[index + 2]]) in (-1, lengths[i]),
            "unexpected buffer extent",
        )
    require(
        product.count("kernel.def ") == 1 and "amdgpu.target<gfx908>" in product,
        "expected one gfx908 kernel",
    )
    return x, product


def metadata(text, name):
    """Validate the exact kernarg ABI consumed by the HIP module launcher."""

    def fields(key):
        return re.findall(rf"(?m)^\s*(?:- )?\.{key}:\s+(\S+)", text)

    require(
        fields("kernarg_segment_size") == ["48"]
        and fields("offset") == ["0", "4", "8", "16", "24", "32", "40"]
        and fields("size") == ["4"] * 3 + ["8"] * 4
        and fields("value_kind") == ["by_value"] * 3 + ["global_buffer"] * 4
        and fields("name")[-1:] == [name]
        and fields("private_segment_fixed_size") == ["0"]
        and fields("wavefront_size") == ["64"]
        and re.search(r"amdhsa\.target:\s+amdgcn-amd-amdhsa--gfx908\b", text)
        and re.search(r"\.reqd_workgroup_size:\s+- 256\s+- 1\s+- 1\s", text),
        "unexpected projection ABI or workgroup size",
    )
    return {
        key: int(fields(key)[0])
        for key in ("vgpr_count", "sgpr_count", "group_segment_fixed_size")
    }


def build(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    original = args.library or args.source
    source_hash = digest(original)
    module_path = original
    if args.library:
        fixture = out / "commands.loom"
        fixture.write_text(commands())
        module_path = out / "merged.loom"
        subprocess.run(
            [
                args.link,
                fixture,
                args.library,
                "--mode=merge",
                "--to=text",
                f"--output={module_path}",
            ],
            check=True,
        )
    source = module_path.read_text()
    tools = [
        Path(args.prefix + suffix).resolve(strict=True)
        for suffix in ("loom-check", "loom-compile")
    ]
    check, compiler = tools
    hashes = [digest(path) for path in tools]
    rows = []
    for k, n in SHAPES:
        tag = f"k{k}_n{n}"
        entry = f"bench_{tag}.actual"
        test = out / "capture.loom-test"
        # Generate an empty expectation in a private copy. loom-check
        # returns the product as a structured edit for that expectation.
        test.write_text(
            f"// RUN: emit command-program @{entry} kernels\n"
            + source
            + "\n// ----\ncapture\n"
        )
        result = subprocess.run([check, "--json=all", test], capture_output=True)
        require(result.returncode == 1, f"unexpected checker result for {entry}")
        (case,) = json.loads(result.stdout)["cases"]
        require(
            not case["diagnostics"]
            and case["update_edit"]["kind"] == "replace_expected_output",
            f"could not extract {entry}",
        )
        x, body = projection(case["update_edit"]["text"], k, n)
        test.unlink()
        module = out / f"{tag}.loom"
        module.write_text(body)
        artifact = out / f"{tag}.hsaco"
        report = out / f"{tag}.json"
        subprocess.run(
            [
                compiler,
                module,
                "--target=amdgpu:gfx908",
                f"--output={artifact}",
                "--compile-report=details",
                f"--compile-report-output={report}",
            ],
            check=True,
        )
        (row,) = json.loads(report.read_text())["entries"]["rows"]
        symbol = row["function"]
        info = subprocess.check_output([args.readobj, "--notes", artifact], text=True)
        record = dict(
            K=k,
            N=n,
            grid_x=x,
            function=symbol,
            **metadata(info, symbol),
            instructions=row["instruction_count"],
            spill_stores=row["allocation_materialized_spill_store_count"],
            occupancy_percent=row["target_resources"]["occupancy_percent"],
            code_sha256=digest(artifact),
            module_sha256=digest(module),
            source_sha256=source_hash,
            check_sha256=hashes[0],
            compiler_sha256=hashes[1],
        )
        print(k, n, symbol, x, flush=True)
        rows.append(record)
    require(
        digest(original) == source_hash and hashes == [digest(path) for path in tools],
        "input or tools changed during compilation",
    )
    with (out / "resources.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "launches.txt").write_text(
        "".join("{K} {N} {grid_x} {function}\n".format(**row) for row in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="premerged benchmark module")
    inputs.add_argument("--library", type=Path, help="gemv_q8_checks_bc.loombc")
    parser.add_argument("--link", default="loom-link")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix", required=True, help="prefix of loom-check and loom-compile"
    )
    parser.add_argument("--readobj", default="llvm-readobj")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
