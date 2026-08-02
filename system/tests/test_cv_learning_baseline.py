import numpy as np

from system.scripts.cv_baseline import BoundingBox, bbox_iou
from system.scripts.cv_learning_baseline import (
    SplitConfig,
    bbox_from_normalized,
    bbox_to_feature_vector,
    fit_linear_calibrator,
    split_rows_by_object,
)


def test_split_rows_by_object_keeps_each_large_object_in_all_splits():
    rows = [
        {"sample_id": f"{object_id}_{index:04d}", "object_id": object_id}
        for object_id in ["box", "bottle"]
        for index in range(10)
    ]

    splits = split_rows_by_object(rows, SplitConfig(train_ratio=0.60, val_ratio=0.20, seed=7))

    assert {name: len(items) for name, items in splits.items()} == {"train": 12, "val": 4, "test": 4}
    for split_rows in splits.values():
        assert {row["object_id"] for row in split_rows} == {"box", "bottle"}


def test_fit_linear_calibrator_recovers_simple_bbox_shift():
    # Синтетическая задача: модель должна выучить постоянный сдвиг bbox на несколько пикселей.
    image_size = (100, 100)
    raw_boxes = [
        BoundingBox(10, 10, 30, 30),
        BoundingBox(20, 15, 45, 40),
        BoundingBox(40, 35, 70, 70),
        BoundingBox(50, 10, 80, 35),
    ]
    target_boxes = [
        BoundingBox(box.x_min + 3, box.y_min + 4, box.x_max + 3, box.y_max + 4)
        for box in raw_boxes
    ]
    features = np.vstack([bbox_to_feature_vector(box, image_size) for box in raw_boxes])
    targets = np.vstack(
        [
            np.asarray(
                [
                    box.x_min / image_size[0],
                    box.y_min / image_size[1],
                    box.x_max / image_size[0],
                    box.y_max / image_size[1],
                ],
                dtype=np.float64,
            )
            for box in target_boxes
        ]
    )

    weights = fit_linear_calibrator(features, targets, ridge_alpha=1e-9)
    predicted = bbox_from_normalized(
        bbox_to_feature_vector(BoundingBox(30, 20, 55, 45), image_size) @ weights,
        image_size,
    )

    assert bbox_iou(predicted, BoundingBox(33, 24, 58, 49)) > 0.95


def test_bbox_from_normalized_clips_and_orders_coordinates():
    bbox = bbox_from_normalized(np.asarray([1.2, 0.7, -0.1, 0.2]), (200, 100))

    assert bbox == BoundingBox(0, 20, 200, 70)
