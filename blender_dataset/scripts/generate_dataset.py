from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bpy

from blender_pipeline import (
    SUPPORTED_MODEL_EXTENSIONS,
    append_manifest_row,
    configure_logging,
    configure_render,
    create_dataset_output_directories,
    deterministic_random,
    euler_to_degrees,
    get_config_scene_objects,
    get_project_root,
    import_product,
    load_classifier_result,
    load_json,
    parse_blender_arguments,
    path_for_metadata,
    place_model_at_xy_on_conveyor,
    project_object_bbox,
    randomize_lighting,
    render_binary_mask,
    render_depth_map,
    render_preview,
    resolve_project_path,
    safe_identifier,
    validate_scene,
    vector_to_list,
    write_json_atomic,
)


MANIFEST_FIELDS = [
    "sample_id",
    "object_id",
    "source_file",
    "rgb_file",
    "mask_file",
    "depth_file",
    "camera",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "rotation_z",
    "class_id",
    "target_zone",
    "status",
    "error",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic Blender dataset samples.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/dataset_config.json")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--images-per-model", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--camera", type=str, default=None)
    parser.add_argument("--save-mask", dest="save_mask", action="store_true")
    parser.add_argument("--no-save-mask", dest="save_mask", action="store_false")
    parser.add_argument("--save-depth", dest="save_depth", action="store_true")
    parser.add_argument("--no-save-depth", dest="save_depth", action="store_false")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--model-pattern", type=str, default="*")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--classifier-results", type=str, default=None)
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.set_defaults(save_mask=None, save_depth=None)
    return parser


def discover_models(project_root: Path, config: dict[str, Any], args: argparse.Namespace) -> list[Path]:
    models = []

    if args.model:
        model_path = resolve_project_path(project_root, args.model)

        if model_path is not None:
            models.append(model_path)

    models_dir_value = args.models_dir or config.get("models_directory")

    if args.models_dir or not models:
        models_dir = resolve_project_path(project_root, models_dir_value)

        if models_dir is not None and models_dir.exists():
            for path in sorted(models_dir.rglob(args.model_pattern)):
                if path.is_file() and path.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS:
                    models.append(path.resolve())

    seen = set()
    unique_models = []

    for model in models:
        key = str(model).lower()

        if key not in seen:
            seen.add(key)
            unique_models.append(model)

    return unique_models


def read_classifier_index(project_root: Path, value: str | None) -> dict[str, str]:
    if not value:
        return {}

    path = resolve_project_path(project_root, value)

    if path is None or not path.exists():
        return {}

    if path.is_dir():
        result = {}

        for json_path in sorted(path.rglob("*.json")):
            classifier = load_classifier_result(project_root, str(json_path))

            if classifier.object_id:
                result[safe_identifier(classifier.object_id)] = path_for_metadata(json_path, project_root) or str(json_path)

            if classifier.raw and classifier.raw.get("source_file"):
                result[safe_identifier(str(Path(str(classifier.raw["source_file"])).stem))] = path_for_metadata(json_path, project_root) or str(json_path)

            result[safe_identifier(json_path.stem)] = path_for_metadata(json_path, project_root) or str(json_path)

        return result

    if path.suffix.lower() == ".jsonl":
        result = {}

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                temp_path = path.parent / "__jsonl_item__.json"
                import json

                data = json.loads(line)
                object_id = data.get("object_id")
                source_file = data.get("source_file")
                key = safe_identifier(str(object_id or Path(str(source_file or "")).stem or len(result)))
                result[key] = path_for_metadata(path, project_root) or str(path)

        return result

    if path.suffix.lower() == ".csv":
        result = {}

        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                object_id = row.get("object_id")
                source_file = row.get("source_file")
                key = safe_identifier(str(object_id or Path(str(source_file or "")).stem or len(result)))
                result[key] = path_for_metadata(path, project_root) or str(path)

        return result

    return {}


def find_classifier_path(classifier_index: dict[str, str], model_path: Path) -> str | None:
    keys = [
        safe_identifier(model_path.stem),
        safe_identifier(model_path.name),
    ]

    for key in keys:
        if key in classifier_index:
            return classifier_index[key]

    return None


def save_sample(
    project_root: Path,
    model_path: Path,
    config: dict[str, Any],
    args: argparse.Namespace,
    output_directories: dict[str, Path],
    classifier_index: dict[str, str],
    sample_index: int,
    logger: Any,
) -> dict[str, Any]:
    camera_name = args.camera or str(config.get("cameras", ["CAM_RGB_TOP"])[0])
    object_id = safe_identifier(model_path.stem)
    classifier_path = find_classifier_path(classifier_index, model_path)
    classifier = load_classifier_result(project_root, classifier_path)

    if classifier.object_id:
        object_id = safe_identifier(classifier.object_id)

    product_result = import_product(model_path, config, object_id, logger)
    product = product_result.obj
    scene_objects = get_config_scene_objects(config)
    conveyor = bpy.data.objects[str(scene_objects["conveyor"])]
    placement = config.get("placement", {})
    max_attempts = int(placement.get("max_attempts", 10))
    min_visible = float(placement.get("minimum_visible_fraction", 0.95))
    seed = int(config.get("seed", 42))
    rng = deterministic_random(seed, object_id, sample_index)
    camera_object = bpy.data.objects[camera_name]
    configure_render(config, camera_name)
    bbox = None
    selected_position = None
    selected_rotation = None

    for _ in range(max_attempts):
        x = rng.uniform(float(placement.get("position_x_min", -0.15)), float(placement.get("position_x_max", 0.15)))
        y = rng.uniform(float(placement.get("position_y_min", -0.25)), float(placement.get("position_y_max", 0.25)))
        camera_zone = bpy.data.objects.get(str(scene_objects.get("camera_zone", "CAMERA_ZONE")))
        base_x = float(camera_zone.location.x) if camera_zone is not None else 0.0
        base_y = float(camera_zone.location.y) if camera_zone is not None else -1.0
        place_model_at_xy_on_conveyor(product, base_x + x, base_y + y, conveyor)
        rotation_z = rng.uniform(float(placement.get("rotation_z_min_deg", 0.0)), float(placement.get("rotation_z_max_deg", 360.0)))
        product.rotation_euler.x = 0.0
        product.rotation_euler.y = 0.0
        product.rotation_euler.z = rotation_z * 3.141592653589793 / 180.0
        bpy.context.view_layer.update()
        candidate_bbox = project_object_bbox(product, camera_object, bpy.context.scene)

        if candidate_bbox["visible_fraction"] >= min_visible:
            bbox = candidate_bbox
            selected_position = vector_to_list(product.location)
            selected_rotation = euler_to_degrees(product.rotation_euler)
            break

    if bbox is None or selected_position is None or selected_rotation is None:
        raise RuntimeError(f"Unable to place visible sample after {max_attempts} attempts.")

    lighting = randomize_lighting(config, rng)
    sample_id = f"{object_id}_{sample_index:04d}"
    save_mask = bool(config.get("save_mask", True)) if args.save_mask is None else bool(args.save_mask)
    save_depth = bool(config.get("save_depth", True)) if args.save_depth is None else bool(args.save_depth)
    rgb_path = render_preview(product, sample_id, output_directories["images"], config, camera_name)
    mask_path = render_binary_mask(product, sample_id, output_directories["masks"], config, camera_name) if save_mask else None
    depth_path = render_depth_map(product, sample_id, output_directories["depth"], config, camera_name) if save_depth else None
    annotation = {
        "sample_id": sample_id,
        "object_id": object_id,
        "source_file": path_for_metadata(model_path, project_root),
        "rgb_file": path_for_metadata(rgb_path, project_root),
        "mask_file": path_for_metadata(mask_path, project_root),
        "depth_file": path_for_metadata(depth_path, project_root),
        "camera": camera_name,
        "resolution": [int(bpy.context.scene.render.resolution_x), int(bpy.context.scene.render.resolution_y)],
        "position_scene": selected_position,
        "rotation_degrees": selected_rotation,
        "dimensions_mm": product_result.dimensions_mm,
        "classifier_dimensions_mm": classifier.dimensions_mm,
        "bbox_xyxy": bbox["bbox_xyxy"],
        "bbox_width": bbox["bbox_width"],
        "bbox_height": bbox["bbox_height"],
        "center_xy": bbox["center_xy"],
        "visible_fraction": bbox["visible_fraction"],
        "class_id": classifier.class_id if classifier.valid else None,
        "target_zone": classifier.target_zone if classifier.valid else None,
        "lighting": lighting,
        "seed": seed,
        "sample_index": sample_index,
        "status": "ok",
        "error": None,
    }
    annotation_path = output_directories["annotations"] / f"{sample_id}.json"
    write_json_atomic(annotation_path, annotation)
    bbox_xyxy = bbox["bbox_xyxy"]
    manifest_row = {
        "sample_id": sample_id,
        "object_id": object_id,
        "source_file": path_for_metadata(model_path, project_root),
        "rgb_file": path_for_metadata(rgb_path, project_root),
        "mask_file": path_for_metadata(mask_path, project_root),
        "depth_file": path_for_metadata(depth_path, project_root),
        "camera": camera_name,
        "bbox_x_min": bbox_xyxy[0],
        "bbox_y_min": bbox_xyxy[1],
        "bbox_x_max": bbox_xyxy[2],
        "bbox_y_max": bbox_xyxy[3],
        "rotation_z": selected_rotation[2],
        "class_id": classifier.class_id if classifier.valid else None,
        "target_zone": classifier.target_zone if classifier.valid else None,
        "status": "ok",
        "error": None,
    }
    append_manifest_row(output_directories["root"] / "manifest.csv", MANIFEST_FIELDS, manifest_row)
    logger.info("Sample saved: %s", sample_id)
    return annotation


def append_error_row(project_root: Path, output_root: Path, model_path: Path, sample_id: str, error: Exception) -> None:
    append_manifest_row(
        output_root / "manifest.csv",
        MANIFEST_FIELDS,
        {
            "sample_id": sample_id,
            "object_id": safe_identifier(model_path.stem),
            "source_file": path_for_metadata(model_path, project_root),
            "status": "error",
            "error": str(error),
        },
    )


def main() -> None:
    args = parse_blender_arguments(build_parser())
    project_root = get_project_root(args.project_root)
    config_path = resolve_project_path(project_root, args.config)

    if config_path is None:
        raise RuntimeError("Configuration path was not resolved.")

    config = load_json(config_path)

    if args.seed is not None:
        config["seed"] = int(args.seed)

    output_value = args.output_dir if args.output_dir is not None else config.get("output_directory", "output")
    output_root = resolve_project_path(project_root, output_value)

    if output_root is None:
        raise RuntimeError("Output path was not resolved.")

    output_directories = create_dataset_output_directories(output_root)
    logger = configure_logging(output_root, "generation.log", args.log_level)
    camera_name = args.camera or str(config.get("cameras", ["CAM_RGB_TOP"])[0])
    validate_scene(config, camera_name=camera_name)
    models = discover_models(project_root, config, args)

    if not models:
        raise RuntimeError("No models were found.")

    classifier_results_value = args.classifier_results or config.get("classifier_results", {}).get("path")
    classifier_index = read_classifier_index(project_root, classifier_results_value)
    images_per_model = int(args.images_per_model if args.images_per_model is not None else config.get("images_per_model", 1))
    continue_on_error = bool(args.continue_on_error or config.get("continue_on_error", False))
    sample_index = int(args.start_index)
    summary = {
        "status": "completed",
        "models": len(models),
        "samples_requested": len(models) * images_per_model,
        "samples_completed": 0,
        "errors": [],
    }

    for model_path in models:
        for _ in range(images_per_model):
            try:
                save_sample(
                    project_root,
                    model_path,
                    config,
                    args,
                    output_directories,
                    classifier_index,
                    sample_index,
                    logger,
                )
                summary["samples_completed"] += 1
            except Exception as error:
                logger.exception("Sample failed for %s: %s", model_path, error)
                summary["errors"].append({"model": path_for_metadata(model_path, project_root), "sample_index": sample_index, "error": str(error)})
                append_error_row(project_root, output_root, model_path, f"{safe_identifier(model_path.stem)}_{sample_index:04d}", error)

                if not continue_on_error:
                    summary["status"] = "failed"
                    write_json_atomic(output_root / "dataset_summary.json", summary)
                    raise

            sample_index += 1

    if summary["errors"]:
        summary["status"] = "completed_with_errors"

    write_json_atomic(output_root / "dataset_summary.json", summary)
    logger.info("Dataset generation finished: %s", summary["status"])


if __name__ == "__main__":
    main()
