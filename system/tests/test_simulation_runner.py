import csv
import json
from pathlib import Path

try:
    import pybullet as p
except ModuleNotFoundError:
    p = None

from system.simulation.config import SimulationConfig
from system.simulation.contracts import load_inference_json
from system.simulation.runner import run_simulation


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def assert_no_open_pybullet_connection():
    if p is not None:
        assert p.isConnected() == 0


def run_fixture(tmp_path: Path, fixture_name: str):
    inference = load_inference_json(FIXTURES / fixture_name)
    return run_simulation(
        inference=inference,
        config=SimulationConfig(mode="direct", seed=42, max_seconds=10.0),
        output_dir=tmp_path / fixture_name.removesuffix(".json"),
        save_events=True,
        save_trajectory=True,
    )


def test_route_b_reaches_zone_b(tmp_path):
    result = run_fixture(tmp_path, "inference_route_b.json")

    assert result.status == "completed"
    assert result.success
    assert result.final_zone == "B"
    assert_no_open_pybullet_connection()


def test_route_c_reaches_zone_c(tmp_path):
    result = run_fixture(tmp_path, "inference_route_c.json")

    assert result.status == "completed"
    assert result.success
    assert result.final_zone == "C"
    assert_no_open_pybullet_connection()


def test_route_d_reaches_zone_d(tmp_path):
    result = run_fixture(tmp_path, "inference_route_d.json")

    assert result.status == "completed"
    assert result.success
    assert result.final_zone == "D"
    assert_no_open_pybullet_connection()


def test_unknown_command_safe_stop(tmp_path):
    result = run_fixture(tmp_path, "inference_unknown_command.json")

    assert result.status == "safe_stop"
    assert not result.success
    assert result.final_zone is None
    assert result.error == "unknown_command: manual_review"
    assert_no_open_pybullet_connection()


def test_command_target_zone_mismatch_is_error(tmp_path):
    result = run_fixture(tmp_path, "inference_mismatch.json")

    assert result.status == "error"
    assert not result.success
    assert result.final_zone is None
    assert result.error is not None
    assert "requires target_zone=C" in result.error
    assert_no_open_pybullet_connection()


def test_low_confidence_safe_stop(tmp_path):
    result = run_fixture(tmp_path, "inference_low_confidence.json")

    assert result.status == "safe_stop"
    assert not result.success
    assert result.error is not None
    assert "confidence_below_threshold" in result.error
    assert_no_open_pybullet_connection()


def test_failed_inference_status_safe_stop(tmp_path):
    result = run_fixture(tmp_path, "inference_bad_status.json")

    assert result.status == "safe_stop"
    assert not result.success
    assert result.error == "inference_status_not_ok: missed"
    assert_no_open_pybullet_connection()


def test_runner_writes_json_and_csv(tmp_path):
    output_dir = tmp_path / "artifacts"
    inference = load_inference_json(FIXTURES / "inference_route_d.json")
    result = run_simulation(
        inference=inference,
        config=SimulationConfig(mode="direct", seed=42, max_seconds=10.0),
        output_dir=output_dir,
        save_events=True,
        save_trajectory=True,
    )

    result_path = output_dir / "simulation_result.json"
    events_path = output_dir / "events.csv"
    trajectory_path = output_dir / "trajectory.csv"
    debug_path = output_dir / "debug.json"
    input_path = output_dir / "input.json"

    assert input_path.exists()
    assert result_path.exists()
    assert events_path.exists()
    assert trajectory_path.exists()
    assert debug_path.exists()

    stored_result = json.loads(result_path.read_text(encoding="utf-8"))
    assert stored_result["status"] == "completed"
    assert stored_result["success"] is True
    assert stored_result["final_zone"] == "D"
    assert stored_result["events_file"] == "events.csv"
    assert stored_result["trajectory_file"] == "trajectory.csv"
    assert stored_result["debug_file"] == "debug.json"
    assert stored_result["steps"] == result.steps

    with events_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert list(rows[0].keys()) == ["time_s", "event", "object_id", "command", "target_zone", "details"]
    assert [row["event"] for row in rows].count("actuator_d_on") == 1
    assert rows[-1]["event"] == "completed"
    assert [float(row["time_s"]) for row in rows] == sorted(float(row["time_s"]) for row in rows)

    with trajectory_path.open("r", encoding="utf-8", newline="") as stream:
        trajectory_rows = list(csv.DictReader(stream))
    assert trajectory_rows
    assert list(trajectory_rows[0].keys()) == ["time_s", "x", "y", "z", "vx", "vy", "vz", "zone_hint"]
    assert trajectory_rows[-1]["zone_hint"] == "D"
    assert [float(row["time_s"]) for row in trajectory_rows] == sorted(
        float(row["time_s"]) for row in trajectory_rows
    )

    final_position = [round(float(trajectory_rows[-1][axis]), 6) for axis in ["x", "y", "z"]]
    assert stored_result["final_position_m"] == final_position
    assert abs(stored_result["duration_s"] - stored_result["steps"] * SimulationConfig().time_step_s) < 1e-6
    assert_no_open_pybullet_connection()
