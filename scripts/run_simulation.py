from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.simulation.config import SimulationConfig
from src.simulation.contracts import SimulationInputError, load_inference_json
from src.simulation.runner import run_simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PyBullet sorting-line simulation.")
    parser.add_argument("--input-json", type=Path, required=True, help="Inference JSON produced by CV/classifier.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for simulation artifacts.")
    parser.add_argument("--engine", choices=["pybullet"], default="pybullet")
    parser.add_argument("--mode", choices=["direct", "gui"], default="direct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--save-trajectory", action="store_true")
    parser.add_argument("--save-events", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()

    try:
        inference = load_inference_json(args.input_json.resolve())
        config = SimulationConfig(mode=args.mode, seed=args.seed, max_seconds=args.max_seconds)
        result = run_simulation(
            inference=inference,
            config=config,
            output_dir=output_dir,
            save_events=args.save_events,
            save_trajectory=args.save_trajectory,
        )
        payload = result.to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return _exit_code_for_status(result.status)
    except SimulationInputError as exc:
        payload = _error_payload(args.input_json, str(exc))
        _write_error_result(output_dir, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1
    except Exception as exc:
        payload = _error_payload(args.input_json, f"{type(exc).__name__}: {exc}")
        _write_error_result(output_dir, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1


def _exit_code_for_status(status: str) -> int:
    if status == "completed":
        return 0
    if status == "safe_stop":
        return 2
    return 1


def _error_payload(input_json: Path, error: str) -> dict[str, Any]:
    return {
        "status": "error",
        "success": False,
        "object_id": "",
        "class_id": None,
        "target_zone": None,
        "command": "",
        "final_zone": None,
        "final_position_m": [0.0, 0.0, 0.0],
        "duration_s": 0.0,
        "steps": 0,
        "events_file": None,
        "trajectory_file": None,
        "error": f"{input_json}: {error}",
        "debug_file": None,
    }


def _write_error_result(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "simulation_result.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
