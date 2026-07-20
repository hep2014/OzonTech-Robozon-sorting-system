from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bpy

from blender_pipeline import (
    configure_logging,
    configure_render,
    create_sorting_output_directories,
    get_project_root,
    import_product,
    load_json,
    parse_blender_arguments,
    resolve_project_path,
    safe_identifier,
    validate_scene,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render one model to PNG using the sorting scene.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/dataset_config.json")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--camera", type=str, default=None)
    parser.add_argument("--transparent", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser


def maybe_open_scene(args: argparse.Namespace) -> None:
    if not args.scene:
        return

    scene_path = Path(args.scene)

    if not scene_path.is_absolute():
        scene_path = (Path.cwd() / scene_path).resolve()

    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_path}")

    if not bpy.data.filepath or Path(bpy.data.filepath).resolve() != scene_path:
        bpy.ops.wm.open_mainfile(filepath=str(scene_path))


def render_png(output_path: Path, config: dict, camera_name: str, transparent: bool) -> Path:
    scene = bpy.context.scene
    configure_render(config, camera_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    original_filepath = scene.render.filepath
    original_file_format = scene.render.image_settings.file_format
    original_film_transparent = scene.render.film_transparent

    try:
        scene.render.filepath = str(output_path)
        scene.render.image_settings.file_format = "PNG"
        scene.render.film_transparent = transparent
        result = bpy.ops.render.render(write_still=True)

        if "FINISHED" not in result:
            raise RuntimeError("PNG render failed.")

        if not output_path.exists():
            raise RuntimeError(f"PNG was not saved: {output_path}")

        return output_path

    finally:
        scene.render.filepath = original_filepath
        scene.render.image_settings.file_format = original_file_format
        scene.render.film_transparent = original_film_transparent


def main() -> None:
    args = parse_blender_arguments(build_parser())
    maybe_open_scene(args)
    project_root = get_project_root(args.project_root)
    config_path = resolve_project_path(project_root, args.config)

    if config_path is None:
        raise RuntimeError("Configuration path was not resolved.")

    config = load_json(config_path)
    camera_name = args.camera or str(config.get("cameras", ["CAM_RGB_TOP"])[0])
    validate_scene(config, camera_name=camera_name)
    model_path = resolve_project_path(project_root, args.model)
    output_path = resolve_project_path(project_root, args.output)

    if model_path is None or not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if output_path is None:
        raise RuntimeError("Output path was not resolved.")

    output_root = output_path.parent
    create_sorting_output_directories(output_root)
    logger = configure_logging(output_root, "stl_to_png.log", args.log_level)
    object_id = safe_identifier(model_path.stem)
    import_product(model_path, config, object_id, logger)
    render_png(output_path, config, camera_name, args.transparent)
    logger.info("PNG saved: %s", output_path)


if __name__ == "__main__":
    main()
