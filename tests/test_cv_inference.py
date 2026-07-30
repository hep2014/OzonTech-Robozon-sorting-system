from pathlib import Path

import numpy as np
from PIL import Image

from src.cv_inference import (
    infer_with_rgb_detector,
    load_expected_class_index,
    routing_command_for_zone,
    safe_identifier,
)


def write_expected_classes(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "file,model_name,format,expected_class,expected_zone,expected_reason,expect_dimension_valid,expect_circular_section",
                "models/Box.stl,Box,stl,B,B,dimensions_valid_and_no_circular_section,true,false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_safe_identifier_matches_dataset_slug_style():
    assert safe_identifier("Моющее средство") == "моющее_средство"
    assert safe_identifier("Короб 300х200х200") == "короб_300х200х200"


def test_infer_with_rgb_detector_routes_known_object(tmp_path):
    image = np.full((80, 120, 3), 230, dtype=np.uint8)
    image[30:50, 60:90] = [196, 142, 103]
    image_path = tmp_path / "sample.png"
    Image.fromarray(image).save(image_path)
    expected_path = tmp_path / "expected.csv"
    write_expected_classes(expected_path)

    result = infer_with_rgb_detector(
        image_file=image_path,
        object_id="box",
        expected_index=load_expected_class_index(expected_path),
    )

    assert result.status == "ok"
    assert result.bbox == [60, 30, 90, 50]
    assert result.class_id == "B"
    assert result.command == "route_to_zone_b"


def test_infer_with_rgb_detector_requires_object_id_for_classification(tmp_path):
    image = np.full((80, 120, 3), 230, dtype=np.uint8)
    image[30:50, 60:90] = [196, 142, 103]
    image_path = tmp_path / "sample.png"
    Image.fromarray(image).save(image_path)
    expected_path = tmp_path / "expected.csv"
    write_expected_classes(expected_path)

    result = infer_with_rgb_detector(
        image_file=image_path,
        object_id=None,
        expected_index=load_expected_class_index(expected_path),
    )

    assert result.status == "unclassified"
    assert result.command == "manual_review"


def test_routing_command_for_zone():
    assert routing_command_for_zone("B") == "route_to_zone_b"
    assert routing_command_for_zone("C") == "route_to_zone_c"
    assert routing_command_for_zone("D") == "route_to_zone_d"
    assert routing_command_for_zone(None) == "manual_review"
