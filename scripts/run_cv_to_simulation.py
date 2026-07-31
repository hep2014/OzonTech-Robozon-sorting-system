from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.simulation.config import SimulationConfig
from src.simulation.contracts import SimulationInputError, load_inference_json
from src.simulation.runner import run_simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CV inference and pass the result into PyBullet simulation.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--yolo-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["direct", "gui"], default="direct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.image.exists():
        return _fail(output_dir, f"Image does not exist: {args.image}", None)
    if not args.yolo_weights.exists():
        return _fail(output_dir, f"YOLO weights do not exist: {args.yolo_weights}", None)

    inference_json = output_dir / "inference_result.json"
    inference_command = [
        sys.executable,
        str(repo_root / "scripts" / "run_cv_inference.py"),
        str(args.image.resolve()),
        "--detector",
        "yolo",
        "--yolo-weights",
        str(args.yolo_weights.resolve()),
        "--yolo-class-mode",
        "object",
        "--imgsz",
        str(args.imgsz),
        "--confidence",
        str(args.confidence),
        "--output",
        str(inference_json),
    ]
    if args.device is not None:
        inference_command.extend(["--device", args.device])

    completed = subprocess.run(
        inference_command,
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    _preserve_process_output(output_dir, completed)

    if completed.stdout:
        sys.stderr.write(completed.stdout)
    if completed.stderr:
        sys.stderr.write(completed.stderr)

    if completed.returncode != 0:
        return _fail(output_dir, f"CV inference failed with exit code {completed.returncode}", completed)
    if not inference_json.exists():
        return _fail(output_dir, f"Inference JSON was not produced: {inference_json}", completed)

    try:
        inference = load_inference_json(inference_json)
        simulation_result = run_simulation(
            inference=inference,
            config=SimulationConfig(mode=args.mode, seed=args.seed, max_seconds=args.max_seconds),
            output_dir=output_dir,
            save_events=True,
            save_trajectory=True,
        )
    except SimulationInputError as exc:
        return _fail(output_dir, f"Simulation input error: {exc}", completed)
    except Exception as exc:
        return _fail(output_dir, f"Simulation failed: {type(exc).__name__}: {exc}", completed)

    pipeline_result = {
        "status": simulation_result.status,
        "success": simulation_result.success,
        "inference_result_file": "inference_result.json",
        "simulation_result_file": "simulation_result.json",
        "simulation": simulation_result.to_dict(),
        "inference_exit_code": completed.returncode,
    }
    _write_pipeline_result(output_dir, pipeline_result)
    print(json.dumps(pipeline_result, ensure_ascii=False, indent=2))
    return _exit_code_for_status(simulation_result.status)


def _preserve_process_output(output_dir: Path, completed: subprocess.CompletedProcess[str]) -> None:
    (output_dir / "inference_stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
    (output_dir / "inference_stderr.txt").write_text(completed.stderr or "", encoding="utf-8")


def _fail(output_dir: Path, error: str, completed: subprocess.CompletedProcess[str] | None) -> int:
    payload: dict[str, Any] = {
        "status": "error",
        "success": False,
        "error": error,
        "inference_exit_code": completed.returncode if completed is not None else None,
        "inference_result_file": "inference_result.json",
        "simulation_result_file": None,
    }
    _write_pipeline_result(output_dir, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1


def _write_pipeline_result(output_dir: Path, payload: dict[str, Any]) -> None:
    path = output_dir / "pipeline_result.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _exit_code_for_status(status: str) -> int:
    if status == "completed":
        return 0
    if status == "safe_stop":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
