# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run served qualification against every deployment track.

A track names a model package, a recorded tuning profile and one or more
historical baseline captures. The tool re-evaluates each track through
``served_gate`` and reports regression, target progress and overall
qualification. It does not start a server or submit GPU work; it consumes
recorded evidence so the same gate can run offline in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.mi100 import served_gate


class TrackQualificationError(ValueError):
    """Raised when a track configuration or evidence file is invalid."""


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TrackQualificationError(f"cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise TrackQualificationError(
            f"{path}:{error.lineno}:{error.colno}: invalid JSON: {error.msg}"
        ) from error


def evaluate_tracks(config: object) -> dict[str, object]:
    """Evaluates every deployment track in |config|."""
    if not isinstance(config, Mapping):
        raise TrackQualificationError("config: expected object")
    tracks_value = config.get("tracks")
    if not isinstance(tracks_value, list) or not tracks_value:
        raise TrackQualificationError("config.tracks: expected a non-empty array")
    rows = []
    for index, track_value in enumerate(tracks_value):
        if not isinstance(track_value, Mapping):
            raise TrackQualificationError(f"config.tracks[{index}]: expected object")
        name = track_value.get("name")
        package = track_value.get("package")
        profile_path = track_value.get("profile")
        baselines_value = track_value.get("baselines")
        if not isinstance(name, str) or not name:
            raise TrackQualificationError(
                f"config.tracks[{index}].name: expected non-empty string"
            )
        if not isinstance(package, str) or not package:
            raise TrackQualificationError(
                f"config.tracks[{index}].package: expected non-empty string"
            )
        if not isinstance(profile_path, str) or not profile_path:
            raise TrackQualificationError(
                f"config.tracks[{index}].profile: expected path string"
            )
        if (
            not isinstance(baselines_value, list)
            or not baselines_value
            or not all(isinstance(item, str) and item for item in baselines_value)
        ):
            raise TrackQualificationError(
                f"config.tracks[{index}].baselines: expected non-empty path array"
            )
        profile = _load_json(Path(profile_path))
        baselines = [_load_json(Path(path)) for path in baselines_value]
        try:
            result = served_gate.evaluate(
                profile,
                package,
                baselines,
                require_fusion=False,
                require_targets=True,
            )
        except (KeyError, TypeError, ValueError) as error:
            result = {
                "passed": False,
                "error": str(error),
                "goal_progress": {"passed": False},
            }
        rows.append(
            {
                "name": name,
                "package": package,
                "profile": profile_path,
                "baselines": list(baselines_value),
                "passed": bool(result.get("passed")),
                "target_met": bool((result.get("goal_progress") or {}).get("passed")),
                "selected": result.get("selected"),
                "regression": result.get("regression"),
                "goal_progress": result.get("goal_progress"),
                "error": result.get("error"),
            }
        )
    return {
        "format": "loom.mi100.track_qualification.v0",
        "track_count": len(rows),
        "passed_track_count": sum(1 for row in rows if row["passed"]),
        "tracks": rows,
        "passed": all(row["passed"] for row in rows),
        "target_met": all(row["target_met"] for row in rows),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate_tracks(_load_json(args.config))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for row in report["tracks"]:
            status = "PASS" if row["passed"] else "FAIL"
            print(
                f"{status} {row['name']} package={row['package']} "
                f"selected={row['selected']} target_met={row['target_met']}"
            )
            if row["error"]:
                print(f"     error: {row['error']}")
        print(
            f"qualified {report['passed_track_count']} of "
            f"{report['track_count']} tracks"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
