import csv
from pathlib import Path

from PIL import Image

from system.scripts.cv_baseline import BoundingBox
from system.scripts.cv_learning_baseline import SplitConfig
from system.scripts.yolo_export import bbox_to_yolo_xywh, build_yolo_class_map, export_yolo_dataset


def test_bbox_to_yolo_xywh_normalizes_coordinates():
    bbox = BoundingBox(x_min=10, y_min=20, x_max=50, y_max=80)

    assert bbox_to_yolo_xywh(bbox, (100, 100)) == [0.3, 0.5, 0.4, 0.6]


def test_build_yolo_class_map_supports_product_object_and_zone_modes():
    rows = [
        {"object_id": "box", "target_zone": "B", "class_id": "B"},
        {"object_id": "bottle", "target_zone": "D", "class_id": "D"},
    ]

    assert build_yolo_class_map(rows, "product").names == ["product"]
    assert build_yolo_class_map(rows, "object").names == ["bottle", "box"]
    assert build_yolo_class_map(rows, "zone").names == ["B", "D"]


def test_export_yolo_dataset_writes_images_labels_and_yaml(tmp_path):
    blender_root = tmp_path / "blender_dataset"
    image_dir = blender_root / "output" / "dataset" / "images"
    image_dir.mkdir(parents=True)
    rows = []

    for object_id in ["box", "bottle"]:
        for index in range(3):
            image_path = image_dir / f"{object_id}_{index}.png"
            Image.new("RGB", (100, 80), (120, 80, 40)).save(image_path)
            rows.append(
                {
                    "sample_id": f"{object_id}_{index}",
                    "object_id": object_id,
                    "rgb_file": f"output/dataset/images/{image_path.name}",
                    "bbox_x_min": "10",
                    "bbox_y_min": "8",
                    "bbox_x_max": "50",
                    "bbox_y_max": "40",
                    "class_id": "B" if object_id == "box" else "D",
                    "target_zone": "B" if object_id == "box" else "D",
                    "status": "ok",
                }
            )

    output_dir = tmp_path / "yolo"
    summary = export_yolo_dataset(
        rows,
        blender_root=blender_root,
        output_dir=output_dir,
        class_mode="object",
        copy_mode="copy",
        split_config=SplitConfig(train_ratio=0.34, val_ratio=0.33, seed=1),
    )

    assert summary["samples"] == 6
    assert summary["classes"] == ["bottle", "box"]
    assert (output_dir / "data.yaml").exists()
    assert (output_dir / "images" / "train").exists()
    assert (output_dir / "labels" / "train").exists()

    label_files = sorted((output_dir / "labels").glob("*/*.txt"))
    assert len(label_files) == 6
    assert label_files[0].read_text(encoding="utf-8").strip().split()[1:] == [
        "0.300000",
        "0.300000",
        "0.400000",
        "0.400000",
    ]

    with (output_dir / "export_manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        exported_rows = list(csv.DictReader(stream))
    assert len(exported_rows) == 6
    assert {Path(row["image_file"]).suffix for row in exported_rows} == {".png"}
