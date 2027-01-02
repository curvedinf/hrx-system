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
    args = parser.parse_args()
    if args.collective_bytes <= 0 or args.collective_bytes % (8 * 1024 * 1024):
        raise SystemExit("collective bytes must be a positive multiple of 8 MiB")
    for rank in range(4):
        source = args.root / f"{args.source_package}-rank{rank}"
        destination = args.root / f"{args.package}-rank{rank}"
        if destination.exists():
            raise SystemExit(f"refusing to overwrite {destination}")
        destination.mkdir(parents=True)
        for entry in source.iterdir():
            if entry.name == "model.json":
                continue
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
