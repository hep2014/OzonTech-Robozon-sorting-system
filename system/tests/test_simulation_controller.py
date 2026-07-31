from pathlib import Path

import pytest

from system.simulation.config import SimulationConfig
from system.simulation.contracts import (
    InferenceResult,
    SimulationCommand,
    SimulationInputError,
    dimensions_for_inference,
    load_inference_json,
    product_shape_for_inference,
)
from system.simulation.controller import ProductState, SortingController


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_command(name: str, threshold: float = 0.5) -> SimulationCommand:
    inference = load_inference_json(FIXTURES / name)
    return SimulationCommand.from_inference(inference, threshold)


def test_route_b_reaches_zone_b():
    config = SimulationConfig()
    command = load_command("inference_route_b.json")
    controller = SortingController(config, command)

    before_sorter = controller.compute_action(
        ProductState(time_s=0.0, position_m=(0.0, -1.0, 0.9), velocity_m_s=(0.0, 0.0, 0.0))
    )
    after_sorter = controller.compute_action(
        ProductState(time_s=3.0, position_m=(0.0, 1.3, 0.9), velocity_m_s=before_sorter.velocity_m_s)
    )

    assert before_sorter.velocity_m_s == (0.0, config.conveyor_speed_m_s, 0.0)
    assert after_sorter.velocity_m_s == (0.0, config.conveyor_speed_m_s, 0.0)
    assert after_sorter.actuator is None


def test_route_c_reaches_zone_c():
    config = SimulationConfig()
    command = load_command("inference_route_c.json")
    controller = SortingController(config, command)

    action = controller.compute_action(
        ProductState(time_s=6.0, position_m=(0.0, 1.21, 0.9), velocity_m_s=(0.0, 0.8, 0.0))
    )
    repeated = controller.compute_action(
        ProductState(time_s=6.1, position_m=(-0.1, 1.23, 0.9), velocity_m_s=action.velocity_m_s)
    )

    assert action.actuator == "C"
    assert action.actuator_just_started
    assert action.velocity_m_s[0] < 0.0
    assert not repeated.actuator_just_started


def test_route_d_reaches_zone_d():
    config = SimulationConfig()
    command = load_command("inference_route_d.json")
    controller = SortingController(config, command)

    action = controller.compute_action(
        ProductState(time_s=6.0, position_m=(0.0, 1.21, 0.9), velocity_m_s=(0.0, 0.8, 0.0))
    )

    assert action.actuator == "D"
    assert action.actuator_just_started
    assert action.velocity_m_s[0] > 0.0


def test_unknown_command_safe_stop():
    config = SimulationConfig()
    command = load_command("inference_unknown_command.json")
    controller = SortingController(config, command)

    action = controller.compute_action(
        ProductState(time_s=0.0, position_m=(0.0, -3.5, 0.9), velocity_m_s=(0.0, 0.0, 0.0))
    )

    assert not command.normal_routing_allowed
    assert action.safe_stop
    assert action.velocity_m_s == (0.0, 0.0, 0.0)
    assert action.reason == "unknown_command: manual_review"


def test_command_target_zone_mismatch_is_error():
    inference = load_inference_json(FIXTURES / "inference_mismatch.json")

    with pytest.raises(SimulationInputError):
        SimulationCommand.from_inference(inference, 0.5)


def test_low_confidence_uses_safe_stop_policy():
    command = load_command("inference_low_confidence.json")

    assert not command.normal_routing_allowed
    assert command.safe_stop_reason is not None
    assert "confidence_below_threshold" in command.safe_stop_reason


def test_failed_inference_status_uses_safe_stop_policy():
    command = load_command("inference_bad_status.json")

    assert not command.normal_routing_allowed
    assert command.safe_stop_reason == "inference_status_not_ok: missed"


def test_invalid_dimensions_are_rejected():
    data = {
        "object_id": "box",
        "class_id": "B",
        "target_zone": "B",
        "command": "route_to_zone_b",
        "status": "ok",
        "bbox": [0, 0, 10, 10],
        "confidence": 0.8,
        "dimensions_mm": [300, 0, 200],
    }

    with pytest.raises(SimulationInputError):
        InferenceResult.from_dict(data)


def test_unknown_visual_d_object_uses_cylinder_shape_and_visual_dimensions():
    inference = InferenceResult.from_dict(
        {
            "object_id": "unknown_photo",
            "class_id": "D",
            "target_zone": "D",
            "command": "route_to_zone_d",
            "status": "ok",
            "bbox": [32, 20, 88, 78],
            "confidence": 0.78,
            "visual_features": {
                "width_ratio": 0.35,
                "height_ratio": 0.58,
                "area_ratio": 0.12,
                "fill_ratio": 0.78,
                "aspect_ratio": 0.96,
                "elongation": 1.2,
            },
        }
    )

    dimensions = dimensions_for_inference(inference)

    assert product_shape_for_inference(inference) == "cylinder"
    assert dimensions != (0.3, 0.2, 0.2)
    assert dimensions[0] == dimensions[1]


def test_unknown_elongated_visual_object_uses_elongated_shape():
    inference = InferenceResult.from_dict(
        {
            "object_id": "unknown_photo",
            "class_id": "B",
            "target_zone": "B",
            "command": "route_to_zone_b",
            "status": "ok",
            "bbox": [20, 40, 115, 55],
            "confidence": 0.68,
            "visual_features": {
                "width_ratio": 0.68,
                "height_ratio": 0.12,
                "area_ratio": 0.05,
                "fill_ratio": 0.85,
                "aspect_ratio": 6.3,
                "elongation": 4.8,
            },
        }
    )

    assert product_shape_for_inference(inference) == "elongated_box"
