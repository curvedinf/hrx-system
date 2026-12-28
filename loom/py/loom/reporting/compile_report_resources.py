# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Predicted versus final resource consumption from compile reports.

Register pressure and spill plans are compiler predictions. Final register
counts, materialized spill storage, and emitted spill traffic are artifact
facts recorded after target allocation. Keeping both sides visible avoids
treating a pressure model or synthetic spill plan as the final frame.
"""

from __future__ import annotations

from dataclasses import dataclass

from loom.reporting.compile_report import (
    CompileReportError,
    compile_report_entry_identity,
)

_REGISTER_CLASSES = ("scalar", "vector")
_SPILL_ROW_FIELDS = (
    "byte_size",
    "byte_alignment",
    "store_count",
    "store_bytes",
    "reload_count",
    "reload_bytes",
)
_MATERIALIZED_FIELDS = (
    ("storage_count", "allocation_materialized_spill_storage_count"),
    ("storage_bytes", "allocation_materialized_spill_storage_bytes"),
    ("store_count", "allocation_materialized_spill_store_count"),
    ("store_bytes", "allocation_materialized_spill_store_bytes"),
    ("reload_count", "allocation_materialized_spill_reload_count"),
    ("reload_bytes", "allocation_materialized_spill_reload_bytes"),
)
_ROW_DELTA_FIELDS = (
    ("store_count", "store_count"),
    ("store_bytes", "store_bytes"),
    ("reload_count", "reload_count"),
    ("reload_bytes", "reload_bytes"),
)


@dataclass(frozen=True)
class ResourceAccuracyInventory:
    """Validated spill rows grouped by owning function name."""

    rows_by_function: dict[str | None, tuple[dict[str, object], ...]]


def parse_resource_accuracy_inventory(
    report: dict[str, object], source: str
) -> ResourceAccuracyInventory:
    """Parses optional detailed spill rows once at the report boundary."""
    value = report.get("spill_rows")
    if value is None:
        return ResourceAccuracyInventory({})
    path = f"{source}.spill_rows"
    section = _object(value, path)
    rows_value = section.get("rows")
    if rows_value is None:
        count = _count(section.get("count", 0), f"{path}.count")
        if count != 0:
            raise CompileReportError(
                f"{path}.rows: required to identify {count} spill rows"
            )
        return ResourceAccuracyInventory({})
    rows = _array(rows_value, f"{path}.rows")
    count = _count(section.get("count"), f"{path}.count")
    if count != len(rows):
        raise CompileReportError(f"{path}.count: does not match spill rows")
    grouped: dict[str | None, list[dict[str, object]]] = {}
    for index, row_value in enumerate(rows):
        row_path = f"{path}.rows[{index}]"
        row = _object(row_value, row_path)
        if "index" in row and _count(row["index"], f"{row_path}.index") != index:
            raise CompileReportError(f"{row_path}.index: expected {index}")
        function = row.get("function")
        if function is not None and (not isinstance(function, str) or not function):
            raise CompileReportError(f"{row_path}.function: expected non-empty string")
        kind = row.get("kind")
        if kind not in ("planned", "materialized"):
            raise CompileReportError(
                f"{row_path}.kind: expected 'planned' or 'materialized'"
            )
        parsed: dict[str, object] = {"kind": kind}
        for field in _SPILL_ROW_FIELDS:
            parsed[field] = _count(row.get(field, 0), f"{row_path}.{field}")
        grouped.setdefault(function, []).append(parsed)
    return ResourceAccuracyInventory(
        {function: tuple(rows) for function, rows in grouped.items()}
    )


def build_resource_accuracy_show(
    entry: dict[str, object],
    inventory: ResourceAccuracyInventory,
    source: str,
) -> dict[str, object] | None:
    """Builds one entry's predicted-versus-final resource comparison."""
    registers: dict[str, object] = {}
    resources = entry.get("target_resources")
    if isinstance(resources, dict):
        for name in _REGISTER_CLASSES:
            value = resources.get(name)
            if value is None:
                continue
            class_path = f"{source}.target_resources.{name}"
            resource = _object(value, class_path)
            prediction = _register_prediction(resource, class_path)
            if prediction:
                registers[name] = prediction

    spills = _spill_comparison(entry, inventory, source)
    if not registers and spills is None:
        return None
    view: dict[str, object] = {}
    if registers:
        view["registers"] = registers
    if spills is not None:
        view["spills"] = spills
    return view


def build_resource_accuracy_diff(
    baseline: dict[str, object] | None,
    candidate: dict[str, object] | None,
) -> dict[str, object] | None:
    """Returns changed predicted-versus-final resource facts."""
    if baseline == candidate:
        return None
    return {"baseline": baseline, "candidate": candidate}


def append_resource_accuracy_show_text(
    lines: list[str], accuracy: dict[str, object]
) -> None:
    """Appends a concise resource prediction comparison."""
    lines.extend(("", "Resource prediction vs final allocation"))
    registers = accuracy.get("registers")
    if isinstance(registers, dict):
        for name in _REGISTER_CLASSES:
            value = registers.get(name)
            if not isinstance(value, dict):
                continue
            parts = []
            if "register_class" in value:
                parts.append(f"class={value['register_class']}")
            if "predicted_peak_live_units" in value:
                parts.append(f"predicted_peak={value['predicted_peak_live_units']}")
            if "final_register_count" in value:
                parts.append(f"final={value['final_register_count']}")
            if "final_overhead_units" in value:
                parts.append(f"overhead={value['final_overhead_units']}")
            if "final_minus_predicted_units" in value:
                parts.append(
                    f"final_minus_predicted={value['final_minus_predicted_units']:+d}"
                )
            lines.append(f"  {name}: " + " ".join(parts))
    spills = accuracy.get("spills")
    if isinstance(spills, dict):
        planned = spills.get("planned")
        if isinstance(planned, dict):
            text = f"  spill plans: count={planned['plan_count']}"
            rows = planned.get("rows")
            if isinstance(rows, dict):
                text += (
                    f" rows={rows['count']} stores={rows['store_count']}"
                    f"/{rows['store_bytes']}B reloads={rows['reload_count']}"
                    f"/{rows['reload_bytes']}B"
                )
            lines.append(text)
        materialized = spills.get("materialized")
        if isinstance(materialized, dict):
            lines.append(
                "  materialized spills: "
                f"storage={materialized['storage_count']}"
                f"/{materialized['storage_bytes']}B "
                f"stores={materialized['store_count']}"
                f"/{materialized['store_bytes']}B "
                f"reloads={materialized['reload_count']}"
                f"/{materialized['reload_bytes']}B"
            )
        delta = spills.get("materialized_minus_planned")
        if isinstance(delta, dict):
            lines.append(
                "  materialized minus planned: "
                f"stores={delta['store_count']:+d}/{delta['store_bytes']:+d}B "
                f"reloads={delta['reload_count']:+d}/{delta['reload_bytes']:+d}B"
            )


def append_resource_accuracy_diff_text(
    lines: list[str], diff: dict[str, object]
) -> None:
    """Appends predicted-versus-final changes for one entry pair."""
    lines.extend(("", "Resource prediction vs final allocation"))
    for label, key in (("baseline", "baseline"), ("candidate", "candidate")):
        value = diff.get(key)
        if not isinstance(value, dict):
            lines.append(f"  {label}: unavailable")
            continue
        lines.append(f"  {label}:")
        nested: list[str] = []
        append_resource_accuracy_show_text(nested, value)
        lines.extend("  " + line for line in nested[2:])


def _register_prediction(resource: dict[str, object], path: str) -> dict[str, object]:
    result: dict[str, object] = {}
    if "register_class" in resource:
        register_class = resource["register_class"]
        if not isinstance(register_class, str) or not register_class:
            raise CompileReportError(
                f"{path}.register_class: expected non-empty string"
            )
        result["register_class"] = register_class
    final = resource.get("final")
    final_count: int | None = None
    if final is not None:
        final_object = _object(final, f"{path}.final")
        if "register_count" in final_object:
            final_count = _count(
                final_object["register_count"], f"{path}.final.register_count"
            )
            result["final_register_count"] = final_count
        if "overhead_units" in final_object:
            result["final_overhead_units"] = _count(
                final_object["overhead_units"], f"{path}.final.overhead_units"
            )
    pressure = resource.get("scheduled_pressure")
    predicted: int | None = None
    if pressure is not None:
        pressure_object = _object(pressure, f"{path}.scheduled_pressure")
        if "peak_live_units" in pressure_object:
            predicted = _count(
                pressure_object["peak_live_units"],
                f"{path}.scheduled_pressure.peak_live_units",
            )
            result["predicted_peak_live_units"] = predicted
    if final_count is not None and predicted is not None:
        result["final_minus_predicted_units"] = final_count - predicted
    return result


def _spill_comparison(
    entry: dict[str, object],
    inventory: ResourceAccuracyInventory,
    source: str,
) -> dict[str, object] | None:
    has_plan = "allocation_spill_plan_count" in entry
    has_materialized = any(field in entry for _, field in _MATERIALIZED_FIELDS)
    identity = compile_report_entry_identity(entry, source)
    rows = inventory.rows_by_function.get(identity.function, ())
    if not has_plan and not has_materialized and not rows:
        return None
    view: dict[str, object] = {}
    planned_view: dict[str, object] = {
        "plan_count": _count(
            entry.get("allocation_spill_plan_count", 0),
            f"{source}.allocation_spill_plan_count",
        )
    }
    planned_rows = [row for row in rows if row["kind"] == "planned"]
    if rows:
        planned_view["rows"] = _aggregate_spill_rows(
            planned_rows, f"{source}.spill_rows"
        )
    view["planned"] = planned_view
    materialized: dict[str, object] = {}
    for output_name, entry_field in _MATERIALIZED_FIELDS:
        materialized[output_name] = _count(
            entry.get(entry_field, 0), f"{source}.{entry_field}"
        )
    view["materialized"] = materialized
    if rows:
        materialized_rows = [row for row in rows if row["kind"] == "materialized"]
        if materialized_rows:
            materialized["rows"] = _aggregate_spill_rows(
                materialized_rows, f"{source}.spill_rows"
            )
        # Rows are optional in summary reports; compare only when both kinds
        # were captured in the same detailed report.
        planned_rows_view = planned_view.get("rows")
        if isinstance(planned_rows_view, dict) and materialized_rows:
            view["materialized_minus_planned"] = {
                output_name: int(materialized[entry_name])
                - int(planned_rows_view[entry_name])
                for output_name, entry_name in _ROW_DELTA_FIELDS
            }
    return view


def _aggregate_spill_rows(
    rows: list[dict[str, object]], path: str
) -> dict[str, object]:
    result: dict[str, object] = {"count": len(rows)}
    for field in _SPILL_ROW_FIELDS:
        result[field] = sum(int(row[field]) for row in rows)
    return result


def _object(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise CompileReportError(f"{path}: expected object")
    return value


def _array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise CompileReportError(f"{path}: expected array")
    return value


def _count(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CompileReportError(f"{path}: expected non-negative integer")
    return value
