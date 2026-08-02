from pathlib import Path

import numpy as np
from PIL import Image

from system.scripts.cv_baseline import BoundingBox, detect_visual_features_from_rgb
from system.scripts.cv_inference import (
    ExpectedObjectClass,
    infer_with_rgb_detector,
    infer_with_yolo_detector,
    parse_dimensions_hint,
    routing_command_for_zone,
    safe_identifier,
)
from system.scripts.yolo_runtime import YoloDetection


def test_safe_identifier_matches_dataset_slug_style():
    assert safe_identifier("Моющее средство") == "моющее_средство"
    assert safe_identifier("Короб 300х200х200") == "короб_300х200х200"


def test_parse_dimensions_hint_reads_russian_and_latin_separators():
    assert parse_dimensions_hint("Короб 300х200х200") == (300.0, 200.0, 200.0)
    assert parse_dimensions_hint("box 450x320x320") == (450.0, 320.0, 320.0)
    assert parse_dimensions_hint("без размеров") is None


def test_infer_with_rgb_detector_routes_regular_unknown_object_to_b(tmp_path):
    image_path = write_image(tmp_path, regular_box_image())

    result = infer_with_rgb_detector(image_file=image_path)

    assert result.status == "ok"
    assert result.classification_source == "visual_baseline"
    assert result.class_id == "B"
    assert result.target_zone == "B"
    assert result.command == "route_to_zone_b"
    assert result.features is not None


def test_infer_with_rgb_detector_routes_round_unknown_object_to_d(tmp_path):
    image_path = write_image(tmp_path, round_object_image())

    result = infer_with_rgb_detector(image_file=image_path)

    assert result.status == "ok"
    assert result.class_id == "D"
    assert result.target_zone == "D"
    assert result.command == "route_to_zone_d"
    assert result.reason == "visual_circular_or_cylindrical_shape"


def test_infer_with_rgb_detector_routes_size_outlier_to_c(tmp_path):
    image_path = write_image(tmp_path, oversized_object_image())

    result = infer_with_rgb_detector(image_file=image_path)

    assert result.status == "ok"
    assert result.class_id == "C"
    assert result.target_zone == "C"
    assert result.command == "route_to_zone_c"
    assert result.reason == "visual_size_out_of_range"


def test_infer_with_rgb_detector_uses_dimensions_hint_before_visual_shape(tmp_path):
    image_path = write_image(tmp_path, regular_box_image())

    result = infer_with_rgb_detector(image_file=image_path, object_id="новый товар 900х200х200")

    assert result.status == "ok"
    assert result.class_id == "C"
    assert result.target_zone == "C"
    assert result.reason == "dimensions_hint_out_of_range"
    assert result.dimensions_mm == [900.0, 200.0, 200.0]


def test_routing_command_for_zone():
    assert routing_command_for_zone("B") == "route_to_zone_b"
    assert routing_command_for_zone("C") == "route_to_zone_c"
    assert routing_command_for_zone("D") == "route_to_zone_d"
    assert routing_command_for_zone(None) == "manual_review"


def test_yolo_detector_keeps_visual_explanation(tmp_path, monkeypatch):
    image_path = write_image(tmp_path, regular_box_image())
    features = detect_visual_features_from_rgb(image_path)
    expected_index = {
        "box": ExpectedObjectClass(
            object_id="box",
            model_name="box",
            class_id="B",
            target_zone="B",
            reason="dimensions_valid_and_no_circular_section",
            is_dimension_valid=True,
            has_circular_section=False,
        )
    }

    monkeypatch.setattr(
        "system.scripts.cv_inference.predict_yolo_detections",
        lambda **_kwargs: [YoloDetection(0, "box", 0.83, BoundingBox(54, 38, 90, 66))],
    )

    result = infer_with_yolo_detector(
        image_file=image_path,
        weights=Path("unused.pt"),
        expected_index=expected_index,
        class_mode="object",
        visual_features=features,
    )

    assert result.status == "ok"
    assert result.class_id == "B"
    assert result.classification_source == "yolo_object_detector"
    assert result.features is not None
    assert result.visual_decision is not None
    assert result.visual_decision["class_id"] == "B"


def test_yolo_detector_uses_dimension_hint_as_priority_override(tmp_path, monkeypatch):
    image_path = write_image(tmp_path, regular_box_image())
    features = detect_visual_features_from_rgb(image_path)
    expected_index = {
        "bottle": ExpectedObjectClass(
            object_id="bottle",
            model_name="bottle",
            class_id="D",
            target_zone="D",
            reason="circular_section_detected",
            is_dimension_valid=True,
            has_circular_section=True,
        )
    }

    monkeypatch.setattr(
        "system.scripts.cv_inference.predict_yolo_detections",
        lambda **_kwargs: [YoloDetection(0, "bottle", 0.81, BoundingBox(54, 38, 90, 66))],
    )

    result = infer_with_yolo_detector(
        image_file=image_path,
        weights=Path("unused.pt"),
        expected_index=expected_index,
        class_mode="object",
        object_hint="новый товар 900х200х200",
        visual_features=features,
    )

    assert result.status == "ok"
    assert result.class_id == "C"
    assert result.target_zone == "C"
    assert result.command == "route_to_zone_c"
    assert result.classification_source == "yolo_visual_fusion"
    assert result.dimensions_mm == [900.0, 200.0, 200.0]


def write_image(tmp_path: Path, image: np.ndarray) -> Path:
    path = tmp_path / "sample.png"
    Image.fromarray(image).save(path)
    return path


def regular_box_image() -> np.ndarray:
    image = np.full((100, 140, 3), 235, dtype=np.uint8)
    image[38:66, 54:90] = [40, 110, 225]
    return image


def round_object_image() -> np.ndarray:
    image = np.full((100, 140, 3), 235, dtype=np.uint8)
    yy, xx = np.ogrid[:100, :140]
    mask = ((xx - 70) ** 2) / (28**2) + ((yy - 50) ** 2) / (20**2) <= 1.0
    image[mask] = [60, 115, 230]
    return image


def oversized_object_image() -> np.ndarray:
    image = np.full((100, 140, 3), 235, dtype=np.uint8)
    image[12:90, 12:128] = [50, 120, 230]
    return image
