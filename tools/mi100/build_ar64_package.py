#!/usr/bin/env python3
"""Build an opt-in 64 MiB collective-arena package variant.

The variant keeps the source package's programs and weights, changes only the
model's ``loom_collective_bytes`` option, and gives each rank a distinct model
name. Serve it with an 8 MiB payload stripe so the kernel's per-rank 8 MiB
regions match the runtime layout. Existing directories are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/home/curved/models/NemoChonk-UD-Q4_K_XL"),
    )
    parser.add_argument("--source-package", default="ep4loopar")
    parser.add_argument("--package", default="ep4loopar64")
    parser.add_argument("--collective-bytes", type=int, default=67108864)
    parser.add_argument(
        "--program-cap",
        type=int,
        default=16,
        help="Maximum two-stage workgroups per rank (16, 48, 64, or 80).",
    )
    parser.add_argument(
        "--full-cap",
        type=int,
        help="Optional workgroup cap for the full 512-row chunk; defaults to program-cap.",
    )
    args = parser.parse_args()
    if args.collective_bytes <= 0 or args.collective_bytes % (8 * 1024 * 1024):
        raise SystemExit("collective bytes must be a positive multiple of 8 MiB")
    if args.program_cap not in (16, 48, 64, 80):
        raise SystemExit("program cap must be one of 16, 48, 64, or 80")
    if args.full_cap is not None and args.full_cap not in (16, 48, 64, 80):
        raise SystemExit("full cap must be one of 16, 48, 64, or 80")
    for rank in range(4):
        source = args.root / f"{args.source_package}-rank{rank}"
        destination = args.root / f"{args.package}-rank{rank}"
        if destination.exists():
            raise SystemExit(f"refusing to overwrite {destination}")
        destination.mkdir(parents=True)
        for entry in source.iterdir():
            if entry.name == "model.json":
                continue
            if entry.name == "aiter_collective.loom" and (
                args.program_cap != 16 or args.full_cap is not None
            ):
                text = entry.read_text()
                if args.full_cap is None or args.full_cap == args.program_cap:
                    text = text.replace(
                        "  %c16 = index.constant 16 : index",
                        f"  %c{args.program_cap} = index.constant {args.program_cap} : index",
                        1,
                    )
                    text = text.replace(
                        "%programs = index.min %positive, %c16 : index",
                        f"%programs = index.min %positive, %c{args.program_cap} : index",
                        1,
                    )
                else:
                    old = """  %positive = index.max %blocks, %c1 : index
  %programs = index.min %positive, %c16 : index"""
                    new = f"""  %positive = index.max %blocks, %c1 : index
  %c2048 = index.constant 2048 : index
  %part_blocks = index.div %packs, %c2048 : index
  %c192 = index.constant 192 : index
  %is_full = index.cmp eq, %part_blocks, %c192 : index
  %c{args.full_cap} = index.constant {args.full_cap} : index
  %c{args.program_cap} = index.constant {args.program_cap} : index
  %cap = scf.select %is_full, %c{args.full_cap}, %c{args.program_cap} : index
  %programs = index.min %positive, %cap : index"""
                    assert old in text
                    text = text.replace(old, new, 1)
                (destination / entry.name).write_text(text)
            else:
                os.symlink(entry, destination / entry.name)
        model = json.loads((source / "model.json").read_text())
        model["name"] = f"nemochonk-{args.package}-r{rank}"
        model["definition"]["options"]["loom_collective_bytes"] = (
            args.collective_bytes
        )
        (destination / "model.json").write_text(
            json.dumps(model, indent=2) + "\n"
        )
        print(destination / "model.json")
    print(
        "serve with --collective_control_bytes=2097152 "
        "--collective_stripe_bytes=8388608 --collective_slots=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
