import numpy as np

from src.cv_baseline import (
    BoundingBox,
    RGBWarmDetectorConfig,
    bbox_from_binary_mask,
    bbox_iou,
    largest_component_bbox,
    rgb_warm_foreground_mask,
)


def test_bbox_from_binary_mask_uses_nonzero_pixels():
    # Bbox строится по крайним ненулевым пикселям, x_max/y_max остаются невключительными.
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:6, 3:9] = True

    assert bbox_from_binary_mask(mask) == BoundingBox(3, 2, 9, 6)


def test_bbox_iou_for_partially_overlapping_boxes():
    # Проверяем базовую метрику качества детекции bbox.
    left = BoundingBox(0, 0, 10, 10)
    right = BoundingBox(5, 5, 15, 15)

    assert round(bbox_iou(left, right), 6) == round(25 / 175, 6)


def test_rgb_warm_detector_rejects_vertical_light_strip():
    # Сцена содержит теплые вертикальные полосы конвейера; baseline должен выбрать объект, а не полосу.
    image = np.full((80, 120, 3), 230, dtype=np.uint8)
    image[:, 10:15] = [230, 214, 175]
    image[30:50, 60:90] = [196, 142, 103]

    mask = rgb_warm_foreground_mask(image)
    bbox = largest_component_bbox(mask, RGBWarmDetectorConfig(min_component_area=10))

    assert bbox == BoundingBox(60, 30, 90, 50)
