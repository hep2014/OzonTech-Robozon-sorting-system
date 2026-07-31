from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from .contracts import InferenceResult, SimulationEvent, SimulationResult, TrajectoryPoint


EVENT_COLUMNS = ["time_s", "event", "object_id", "command", "target_zone", "details"]
TRAJECTORY_COLUMNS = ["time_s", "x", "y", "z", "vx", "vy", "vz", "zone_hint"]


def write_simulation_artifacts(
    *,
    output_dir: Path,
    inference: InferenceResult,
    result: SimulationResult,
    events: list[SimulationEvent],
    trajectory: list[TrajectoryPoint],
    save_events: bool,
    save_trajectory: bool,
    debug: dict[str, Any] | None = None,
) -> SimulationResult:
    output_dir.mkdir(parents=True, exist_ok=True)

    events_file = "events.csv" if save_events else None
    trajectory_file = "trajectory.csv" if save_trajectory else None
    debug_file = "debug.json" if debug is not None else None
    result_with_files = replace(
        result,
        events_file=events_file,
        trajectory_file=trajectory_file,
        debug_file=debug_file,
    )

    _write_json_atomic(output_dir / "input.json", inference.to_dict())
    if save_events:
        _write_csv_atomic(output_dir / "events.csv", EVENT_COLUMNS, [event.to_csv_row() for event in events])
    if save_trajectory:
        _write_csv_atomic(
            output_dir / "trajectory.csv",
            TRAJECTORY_COLUMNS,
            [point.to_csv_row() for point in trajectory],
        )
    if debug is not None:
        _write_json_atomic(output_dir / "debug.json", debug)
    _write_json_atomic(output_dir / "simulation_result.json", result_with_files.to_dict())
    return result_with_files


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
