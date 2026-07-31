from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from blender_pipeline import (
    ACCEPTED_CLASSES,
    ClassifierResult,
    ProductImportResult,
    RouteResult,
    animate_route,
    collect_camera_metadata,
    configure_logging,
    configure_render,
    create_sorting_output_directories,
    euler_to_degrees,
    get_animation_config,
    get_project_root,
    import_product,
    load_classifier_result,
    load_json,
    parse_blender_arguments,
    path_for_metadata,
    render_animation_frames,
    render_animation_video,
    render_binary_mask,
    render_depth_map,
    render_preview,
    resolve_project_path,
    safe_identifier,
    validate_scene,
    vector_to_list,
    write_json_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic Blender sorting scene automation.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--result-json", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/dataset_config.json")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save-depth", dest="save_depth", action="store_true")
    parser.add_argument("--no-save-depth", dest="save_depth", action="store_false")
    parser.add_argument("--save-mask", dest="save_mask", action="store_true")
    parser.add_argument("--no-save-mask", dest="save_mask", action="store_false")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--camera", type=str, default=None)
    parser.add_argument("--frame-start", type=int, default=None)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--video-format", choices=["none", "mp4"], default="none")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.set_defaults(save_depth=None, save_mask=None)
    return parser


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.seed is not None:
        config["seed"] = int(args.seed)

    animation = config.setdefault("animation", {})
    frame_keys = [
        "camera_frame",
        "camera_capture_frame",
        "camera_hold_end",
        "sorter_frame",
        "actuator_start_frame",
        "actuator_extended_frame",
        "actuator_retract_frame",
        "destination_frame",
    ]
    original_frame_start = int(animation.get("frame_start", 1))
    original_frame_end = int(animation.get("frame_end", 200))
    new_frame_start = int(args.frame_start) if args.frame_start is not None else original_frame_start
    new_frame_end = int(args.frame_end) if args.frame_end is not None else original_frame_end

    if new_frame_end <= new_frame_start:
        raise ValueError("--frame-end must be greater than --frame-start.")

    if args.frame_start is not None or args.frame_end is not None:
        original_span = max(1, original_frame_end - original_frame_start)
        new_span = new_frame_end - new_frame_start

        for key in frame_keys:
            original_value = int(animation.get(key, original_frame_start))
            ratio = (original_value - original_frame_start) / original_span
            animation[key] = int(round(new_frame_start + ratio * new_span))

    if args.frame_start is not None:
        animation["frame_start"] = new_frame_start

    if args.frame_end is not None:
        animation["frame_end"] = new_frame_end

    if args.fps is not None:
        animation["fps"] = int(args.fps)


def decide_object_id(classifier: ClassifierResult, model_path: Path) -> str:
    if classifier.object_id:
        return safe_identifier(classifier.object_id)

    return safe_identifier(model_path.stem)


def should_save_depth(config: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.save_depth is not None:
        return bool(args.save_depth)

    return bool(config.get("save_depth", True))


def should_save_mask(config: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.save_mask is not None:
        return bool(args.save_mask)

    return bool(config.get("save_mask", True))


def should_save_rgb(config: dict[str, Any], args: argparse.Namespace) -> bool:
    return bool(args.render or args.preview or config.get("save_rgb", True))


def build_metadata(
    project_root: Path,
    model_path: Path,
    classifier: ClassifierResult,
    product_result: ProductImportResult,
    route_result: RouteResult,
    output_files: dict[str, list[Path] | Path | None],
    config: dict[str, Any],
    camera_name: str,
    scene_id: str,
    status: str,
    error: str | None,
    video_error: str | None,
) -> dict[str, Any]:
    import bpy

    scene = bpy.context.scene
    product = product_result.obj
    animation = get_animation_config(config)
    configure_render(config, camera_name)
    camera_metadata = collect_camera_metadata(camera_name)
    rgb_files = output_files.get("rgb_files")
    mask_files = output_files.get("mask_files")
    depth_files = output_files.get("depth_files")
    frame_files = output_files.get("frame_files")
    video_file = output_files.get("video_file")

    if not isinstance(rgb_files, list):
        rgb_files = []

    if not isinstance(mask_files, list):
        mask_files = []

    if not isinstance(depth_files, list):
        depth_files = []

    if not isinstance(frame_files, list):
        frame_files = []

    metadata = {
        "scene_id": scene_id,
        "source_model": path_for_metadata(model_path, project_root),
        "result_json": path_for_metadata(classifier.path, project_root),
        "object_id": safe_identifier(classifier.object_id or model_path.stem),
        "class_id": classifier.class_id,
        "target_zone": classifier.target_zone,
        "reason": classifier.reason,
        "has_circular_section": classifier.has_circular_section,
        "is_dimension_valid": classifier.is_dimension_valid,
        "dimensions_scene_units": product_result.dimensions_scene,
        "dimensions_mm": product_result.dimensions_mm,
        "classifier_dimensions_mm": classifier.dimensions_mm,
        "source_scale": product_result.scale_factor,
        "initial_position": route_result.initial_position,
        "initial_rotation_degrees": euler_to_degrees(product.rotation_euler),
        "final_position": route_result.final_position,
        "position_scene": vector_to_list(product.location),
        "rotation_degrees": euler_to_degrees(product.rotation_euler),
        "depth_unit": config.get("scene_units", "meters"),
        "fps": int(animation["fps"]),
        "frame_start": int(animation["frame_start"]),
        "frame_end": int(animation["frame_end"]),
        "camera_capture_frame": int(animation["camera_capture_frame"]),
        "seed": int(config.get("seed", 42)),
        "rgb_files": [path_for_metadata(path, project_root) for path in rgb_files],
        "mask_files": [path_for_metadata(path, project_root) for path in mask_files],
        "depth_files": [path_for_metadata(path, project_root) for path in depth_files],
        "animation_frame_files": [path_for_metadata(path, project_root) for path in frame_files],
        "video_file": path_for_metadata(video_file, project_root) if isinstance(video_file, Path) else None,
        "video_error": video_error,
        "status": status,
        "error": error,
        "warnings": product_result.warnings + classifier.warnings,
        "classifier_result_raw": classifier.raw,
        "route_keyframes": route_result.route_keyframes,
        "actuator_keyframes": route_result.actuator_keyframes,
        "active_actuator": route_result.active_actuator,
        "accepted_classes": sorted(ACCEPTED_CLASSES),
        "render_engine": scene.render.engine,
    }
    metadata.update(camera_metadata)
    return metadata


def status_from_results(args: argparse.Namespace, classifier: ClassifierResult, route_result: RouteResult) -> tuple[str, str | None]:
    if route_result.status == "error":
        return "error", route_result.error

    if args.result_json and not classifier.valid:
        return "error", classifier.error

    return "completed", None


def main() -> None:
    args = parse_blender_arguments(build_parser())
    project_root = get_project_root(args.project_root)
    config_path = resolve_project_path(project_root, args.config)

    if config_path is None:
        raise RuntimeError("Configuration path was not resolved.")

    config = load_json(config_path)
    apply_cli_overrides(config, args)
    output_value = args.output_dir if args.output_dir is not None else config.get("output_directory", "output")
    output_root = resolve_project_path(project_root, output_value)

    if output_root is None:
        raise RuntimeError("Output path was not resolved.")

    output_directories = create_sorting_output_directories(output_root)
    logger = configure_logging(output_root, "run.log", args.log_level)
    logger.info("Project root: %s", project_root)
    logger.info("Configuration: %s", config_path)
    logger.info("Output directory: %s", output_root)

    metadata_path = output_root / "metadata.json"

    try:
        camera_name = args.camera or str(config.get("cameras", ["CAM_RGB_TOP"])[0])
        validate_scene(config, camera_name=camera_name, require_actuators=args.animate)

        if args.model is None:
            raise ValueError("--model is required.")

        model_path = resolve_project_path(project_root, args.model)

        if model_path is None or not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if not model_path.is_file():
            raise ValueError(f"Model path is not a file: {model_path}")

        classifier = load_classifier_result(project_root, args.result_json)

        if args.result_json and not classifier.valid:
            logger.error("Classifier result is invalid: %s", classifier.error)
        elif classifier.valid:
            logger.info("Classifier result: class=%s target=%s", classifier.class_id, classifier.target_zone)
        else:
            logger.warning(classifier.error)

        object_id = decide_object_id(classifier, model_path)
        product_result = import_product(model_path, config, object_id, logger)
        route_result = animate_route(product_result.obj, config, classifier, args.animate, logger)
        animation = get_animation_config(config)
        output_files: dict[str, list[Path] | Path | None] = {
            "rgb_files": [],
            "mask_files": [],
            "depth_files": [],
            "frame_files": [],
            "video_file": None,
        }
        capture_frame = animation["camera_capture_frame"] if args.animate else None

        if should_save_rgb(config, args):
            rgb_path = render_preview(product_result.obj, object_id, output_directories["rgb"], config, camera_name, capture_frame)
            output_files["rgb_files"].append(rgb_path)
            logger.info("RGB saved: %s", rgb_path)

        if should_save_mask(config, args):
            mask_path = render_binary_mask(product_result.obj, object_id, output_directories["mask"], config, camera_name, capture_frame)
            output_files["mask_files"].append(mask_path)
            logger.info("Mask saved: %s", mask_path)

        if should_save_depth(config, args):
            depth_path = render_depth_map(product_result.obj, object_id, output_directories["depth"], config, camera_name, capture_frame)
            output_files["depth_files"].append(depth_path)
            logger.info("Depth saved: %s", depth_path)

        video_error = None

        if args.animate and args.render:
            frame_files = render_animation_frames(
                output_directories["frames"],
                object_id,
                config,
                camera_name,
                int(animation["frame_start"]),
                int(animation["frame_end"]),
            )
            output_files["frame_files"] = frame_files
            logger.info("Animation frames saved: %s", len(frame_files))

            if args.video_format == "mp4":
                try:
                    video_path = render_animation_video(
                        output_directories["video"],
                        object_id,
                        config,
                        camera_name,
                        int(animation["frame_start"]),
                        int(animation["frame_end"]),
                    )
                    output_files["video_file"] = video_path
                    logger.info("Video saved: %s", video_path)
                except Exception as error:
                    video_error = str(error)
                    logger.exception("Video render failed: %s", error)

        status, error = status_from_results(args, classifier, route_result)
        metadata = build_metadata(
            project_root=project_root,
            model_path=model_path,
            classifier=classifier,
            product_result=product_result,
            route_result=route_result,
            output_files=output_files,
            config=config,
            camera_name=camera_name,
            scene_id=safe_identifier(f"{object_id}_{classifier.class_id or 'preview'}"),
            status=status,
            error=error,
            video_error=video_error,
        )
        write_json_atomic(metadata_path, metadata)
        logger.info("Metadata saved: %s", metadata_path)

        if args.strict and status != "completed":
            logger.error("Strict mode failed: %s", error)
            sys.exit(2)

        logger.info("Run completed with status: %s", status)

    except Exception as error:
        logger.exception("Run failed: %s", error)
        failure_metadata = {
            "status": "failed",
            "error": str(error),
        }
        write_json_atomic(metadata_path, failure_metadata)
        sys.exit(1)


if __name__ == "__main__":
    main()
