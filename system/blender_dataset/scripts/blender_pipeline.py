from __future__ import annotations

import csv
import json
import logging
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

try:
    from bpy_extras.object_utils import world_to_camera_view
except Exception:
    world_to_camera_view = None


PRODUCT_OBJECT_NAME = "PRODUCT_ACTIVE"
RENDERABLE_TYPES = {
    "MESH",
    "CURVE",
    "SURFACE",
    "META",
    "FONT",
    "VOLUME",
}
SUPPORTED_MODEL_EXTENSIONS = {".stl", ".obj", ".fbx", ".glb", ".gltf"}
ACCEPTED_CLASSES = {"B", "C", "D"}


@dataclass
class ClassifierResult:
    path: Path | None
    raw: dict[str, Any] | None
    object_id: str | None
    class_id: str | None
    target_zone: str | None
    dimensions_mm: list[float] | None
    has_circular_section: bool | None
    is_dimension_valid: bool | None
    reason: str | None
    valid: bool
    error: str | None
    warnings: list[str]


@dataclass
class ProductImportResult:
    obj: bpy.types.Object
    scale_factor: float
    dimensions_scene: list[float]
    dimensions_mm: list[float]
    warnings: list[str]


@dataclass
class RoutePoints:
    start: list[float]
    camera: list[float]
    sorter: list[float]
    stop_before_sorter: list[float]
    b_end: list[float]
    c_end: list[float]
    d_end: list[float]


@dataclass
class RouteResult:
    status: str
    error: str | None
    active_actuator: str | None
    route_keyframes: list[dict[str, Any]]
    actuator_keyframes: list[dict[str, Any]]
    initial_position: list[float]
    final_position: list[float]


def parse_blender_arguments(parser: Any) -> Any:
    if "--" in sys.argv:
        custom_arguments = sys.argv[sys.argv.index("--") + 1 :]
    else:
        custom_arguments = []

    return parser.parse_args(custom_arguments)


def get_project_root(explicit_root: str | None = None) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()

    if bpy.data.filepath:
        return Path(bpy.data.filepath).resolve().parent.parent

    return Path.cwd().resolve()


def resolve_project_path(project_root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None

    path = Path(value)

    if path.is_absolute():
        return path.resolve()

    return (project_root / path).resolve()


def path_for_metadata(path: Path | None, project_root: Path) -> str | None:
    if path is None:
        return None

    try:
        return str(path.resolve().relative_to(project_root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {path}. {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")

    return data


def write_json_atomic(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")

    temporary_path.replace(path)
    return path


def create_sorting_output_directories(output_root: Path) -> dict[str, Path]:
    directories = {
        "root": output_root,
        "rgb": output_root / "rgb",
        "mask": output_root / "mask",
        "depth": output_root / "depth",
        "frames": output_root / "frames",
        "video": output_root / "video",
    }

    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    return directories


def create_dataset_output_directories(output_root: Path) -> dict[str, Path]:
    directories = {
        "root": output_root,
        "images": output_root / "images",
        "masks": output_root / "masks",
        "depth": output_root / "depth",
        "annotations": output_root / "annotations",
        "previews": output_root / "previews",
    }

    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    return directories


def configure_logging(output_root: Path, log_name: str, log_level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("blender_dataset")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    output_root.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(
        output_root / log_name,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def get_config_scene_objects(config: dict[str, Any]) -> dict[str, Any]:
    scene_objects = config.get("scene_objects")

    if not isinstance(scene_objects, dict):
        raise RuntimeError("Configuration field scene_objects must be an object.")

    return scene_objects


def validate_scene(config: dict[str, Any], camera_name: str | None = None, require_actuators: bool = False) -> None:
    scene_objects = get_config_scene_objects(config)
    cameras = config.get("cameras", [])

    if camera_name is None:
        if not cameras:
            raise RuntimeError("Configuration must contain at least one camera.")
        camera_name = str(cameras[0])

    required_objects = {
        "camera": camera_name,
        "conveyor": scene_objects.get("conveyor"),
        "spawn_point": scene_objects.get("spawn_point"),
        "main_light": scene_objects.get("main_light"),
    }

    for role, object_name in required_objects.items():
        if not object_name:
            raise RuntimeError(f"Required scene object config is missing: {role}")

        if bpy.data.objects.get(str(object_name)) is None:
            raise RuntimeError(f"Required scene object not found: {object_name} (role: {role})")

    collection_name = scene_objects.get("products_collection")

    if not collection_name:
        raise RuntimeError("Required products collection config is missing.")

    if bpy.data.collections.get(str(collection_name)) is None:
        raise RuntimeError(f"Required scene collection not found: {collection_name}")

    if require_actuators:
        actuator_config = config.get("actuators", {})

        if not isinstance(actuator_config, dict):
            raise RuntimeError("Configuration field actuators must be an object.")

        for logical_name in ("C", "D"):
            logical_config = actuator_config.get(logical_name, {})
            names = logical_config.get("objects", [])

            if not names:
                raise RuntimeError(f"Actuator object list is missing: {logical_name}")

            for object_name in names:
                if bpy.data.objects.get(str(object_name)) is None:
                    raise RuntimeError(f"Actuator object not found: {object_name}")


def clear_products_collection(collection_name: str) -> None:
    collection = bpy.data.collections.get(collection_name)

    if collection is None:
        raise RuntimeError(f"Products collection not found: {collection_name}")

    objects_to_delete = list(collection.all_objects)

    for obj in objects_to_delete:
        mesh_data = obj.data if obj.type == "MESH" else None
        bpy.data.objects.remove(obj, do_unlink=True)

        if mesh_data is not None and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)


def import_stl(model_path: Path) -> None:
    if hasattr(bpy.ops.wm, "stl_import"):
        result = bpy.ops.wm.stl_import(filepath=str(model_path))
    elif hasattr(bpy.ops.import_mesh, "stl"):
        result = bpy.ops.import_mesh.stl(filepath=str(model_path))
    else:
        raise RuntimeError("STL importer is not available in this Blender build.")

    if "FINISHED" not in result:
        raise RuntimeError(f"STL import failed: {model_path}")


def import_obj(model_path: Path) -> None:
    if hasattr(bpy.ops.wm, "obj_import"):
        result = bpy.ops.wm.obj_import(filepath=str(model_path))
    elif hasattr(bpy.ops.import_scene, "obj"):
        result = bpy.ops.import_scene.obj(filepath=str(model_path))
    else:
        raise RuntimeError("OBJ importer is not available in this Blender build.")

    if "FINISHED" not in result:
        raise RuntimeError(f"OBJ import failed: {model_path}")


def import_fbx(model_path: Path) -> None:
    if not hasattr(bpy.ops.import_scene, "fbx"):
        raise RuntimeError("FBX importer is not available in this Blender build.")

    result = bpy.ops.import_scene.fbx(filepath=str(model_path))

    if "FINISHED" not in result:
        raise RuntimeError(f"FBX import failed: {model_path}")


def import_gltf(model_path: Path) -> None:
    if not hasattr(bpy.ops.import_scene, "gltf"):
        raise RuntimeError("GLTF importer is not available in this Blender build.")

    result = bpy.ops.import_scene.gltf(filepath=str(model_path))

    if "FINISHED" not in result:
        raise RuntimeError(f"GLTF import failed: {model_path}")


def import_model(model_path: Path) -> list[bpy.types.Object]:
    extension = model_path.suffix.lower()

    if extension not in SUPPORTED_MODEL_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_MODEL_EXTENSIONS))
        raise ValueError(f"Unsupported model format: {extension}. Supported formats: {supported}")

    bpy.ops.object.select_all(action="DESELECT")
    before_names = set(bpy.data.objects.keys())

    if extension == ".stl":
        import_stl(model_path)
    elif extension == ".obj":
        import_obj(model_path)
    elif extension == ".fbx":
        import_fbx(model_path)
    elif extension in {".glb", ".gltf"}:
        import_gltf(model_path)

    selected_objects = list(bpy.context.selected_objects)
    after_names = set(bpy.data.objects.keys())
    new_objects = [bpy.data.objects[name] for name in sorted(after_names - before_names)]
    imported_objects = selected_objects or new_objects

    if not imported_objects:
        raise RuntimeError(f"No objects were imported from file: {model_path}")

    return imported_objects


def collect_imported_meshes(imported_objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    meshes = [obj for obj in imported_objects if obj.type == "MESH"]

    if not meshes:
        raise RuntimeError("No mesh objects were imported.")

    for obj in meshes:
        if obj.data is None:
            raise RuntimeError(f"Mesh data is missing: {obj.name}")

        if len(obj.data.vertices) == 0:
            raise RuntimeError(f"Mesh contains no vertices: {obj.name}")

        if len(obj.data.polygons) == 0:
            raise RuntimeError(f"Mesh contains no polygons: {obj.name}")

    return meshes


def join_mesh_objects(meshes: list[bpy.types.Object]) -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")

    for obj in meshes:
        obj.select_set(True)

    active_object = meshes[0]
    bpy.context.view_layer.objects.active = active_object

    if len(meshes) > 1:
        result = bpy.ops.object.join()

        if "FINISHED" not in result:
            raise RuntimeError("Unable to join imported mesh objects.")

        active_object = bpy.context.view_layer.objects.active

    active_object.name = PRODUCT_OBJECT_NAME

    if active_object.data is not None:
        active_object.data.name = PRODUCT_OBJECT_NAME

    return active_object


def move_object_to_collection(obj: bpy.types.Object, collection_name: str) -> None:
    target_collection = bpy.data.collections.get(collection_name)

    if target_collection is None:
        raise RuntimeError(f"Target collection not found: {collection_name}")

    if target_collection.objects.get(obj.name) is None:
        target_collection.objects.link(obj)

    for collection in list(obj.users_collection):
        if collection != target_collection:
            collection.objects.unlink(obj)


def unit_scale_factor(source_units: str, scene_units: str) -> float:
    units_to_meters = {
        "millimeters": 0.001,
        "centimeters": 0.01,
        "meters": 1.0,
    }

    if source_units not in units_to_meters:
        raise ValueError(f"Unsupported source_units: {source_units}")

    if scene_units not in units_to_meters:
        raise ValueError(f"Unsupported scene_units: {scene_units}")

    return units_to_meters[source_units] / units_to_meters[scene_units]


def apply_model_scale(obj: bpy.types.Object, source_units: str, scene_units: str) -> float:
    scale_factor = unit_scale_factor(source_units, scene_units)

    if not math.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError(f"Invalid scale factor: {scale_factor}")

    obj.scale = (
        obj.scale.x * scale_factor,
        obj.scale.y * scale_factor,
        obj.scale.z * scale_factor,
    )

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    result = bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    if "FINISHED" not in result:
        raise RuntimeError("Unable to apply object scale.")

    return scale_factor


def validate_finite_geometry(obj: bpy.types.Object) -> None:
    if obj.type != "MESH" or obj.data is None:
        raise RuntimeError(f"Object is not a valid mesh: {obj.name}")

    for vertex in obj.data.vertices:
        coordinate = vertex.co

        if not all(math.isfinite(value) for value in (coordinate.x, coordinate.y, coordinate.z)):
            raise RuntimeError(f"Mesh contains invalid coordinates: {obj.name}")


def get_world_bbox_corners(obj: bpy.types.Object) -> list[Vector]:
    return [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]


def get_world_bounds(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    corners = get_world_bbox_corners(obj)

    minimum = Vector(
        (
            min(point.x for point in corners),
            min(point.y for point in corners),
            min(point.z for point in corners),
        )
    )

    maximum = Vector(
        (
            max(point.x for point in corners),
            max(point.y for point in corners),
            max(point.z for point in corners),
        )
    )

    return minimum, maximum


def set_origin_to_geometry(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    result = bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")

    if "FINISHED" not in result:
        raise RuntimeError("Unable to set object origin.")


def get_conveyor_top_z(conveyor: bpy.types.Object) -> float:
    _, conveyor_maximum = get_world_bounds(conveyor)
    return float(conveyor_maximum.z)


def place_model_at_xy_on_conveyor(obj: bpy.types.Object, x: float, y: float, conveyor: bpy.types.Object) -> list[float]:
    minimum, maximum = get_world_bounds(obj)
    current_center_x = (minimum.x + maximum.x) / 2.0
    current_center_y = (minimum.y + maximum.y) / 2.0

    obj.location.x += x - current_center_x
    obj.location.y += y - current_center_y
    bpy.context.view_layer.update()

    minimum, _ = get_world_bounds(obj)
    conveyor_top_z = get_conveyor_top_z(conveyor)
    obj.location.z += conveyor_top_z - minimum.z
    bpy.context.view_layer.update()

    return vector_to_list(obj.location)


def place_model_on_point(obj: bpy.types.Object, point_object: bpy.types.Object, conveyor: bpy.types.Object) -> list[float]:
    return place_model_at_xy_on_conveyor(
        obj,
        float(point_object.location.x),
        float(point_object.location.y),
        conveyor,
    )


def get_dimensions_scene_units(obj: bpy.types.Object) -> list[float]:
    minimum, maximum = get_world_bounds(obj)
    dimensions = maximum - minimum
    return [float(dimensions.x), float(dimensions.y), float(dimensions.z)]


def scene_units_to_mm(dimensions: list[float], scene_units: str) -> list[float]:
    conversion = {
        "millimeters": 1.0,
        "centimeters": 10.0,
        "meters": 1000.0,
    }

    if scene_units not in conversion:
        raise ValueError(f"Unsupported scene_units: {scene_units}")

    multiplier = conversion[scene_units]
    return [float(value * multiplier) for value in dimensions]


def assign_default_material(obj: bpy.types.Object) -> None:
    if len(obj.data.materials) > 0:
        return

    material = bpy.data.materials.new(name="MAT_PRODUCT_AUTO")
    material.use_nodes = True

    principled = material.node_tree.nodes.get("Principled BSDF")

    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.35, 0.18, 0.10, 1.0)
        principled.inputs["Roughness"].default_value = 0.55
        principled.inputs["Metallic"].default_value = 0.0

    obj.data.materials.append(material)


def configure_render(config: dict[str, Any], camera_name: str) -> bpy.types.Camera:
    scene = bpy.context.scene
    camera_object = bpy.data.objects.get(camera_name)

    if camera_object is None or camera_object.type != "CAMERA":
        raise RuntimeError(f"Required scene camera not found: {camera_name}")

    scene.camera = camera_object
    requested_engine = config.get("render_engine", "BLENDER_EEVEE")
    engine_fallbacks = {
        "BLENDER_EEVEE_NEXT": ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"],
        "BLENDER_EEVEE": ["BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"],
        "CYCLES": ["CYCLES"],
        "BLENDER_WORKBENCH": ["BLENDER_WORKBENCH"],
    }
    candidate_engines = engine_fallbacks.get(requested_engine, [requested_engine])
    selected_engine = None

    for candidate in candidate_engines:
        try:
            scene.render.engine = candidate
            selected_engine = candidate
            break
        except TypeError:
            continue

    if selected_engine is None:
        raise RuntimeError(f"Render engine is not available: {requested_engine}")

    scene.render.resolution_x = int(config.get("resolution_x", 1280))
    scene.render.resolution_y = int(config.get("resolution_y", 720))
    scene.render.resolution_percentage = int(config.get("resolution_percentage", 100))
    scene.render.image_settings.file_format = config.get("file_format", "PNG")
    scene.render.film_transparent = False

    return camera_object.data


def safe_identifier(value: str) -> str:
    allowed_characters = []

    for character in value.lower():
        if character.isalnum():
            allowed_characters.append(character)
        elif character in {" ", "-", ".", "x", "_", "х", "×"}:
            allowed_characters.append("_")

    result = "".join(allowed_characters)

    while "__" in result:
        result = result.replace("__", "_")

    result = result.strip("_")
    return result or "model"


def render_preview(
    obj: bpy.types.Object,
    object_id: str,
    output_directory: Path,
    config: dict[str, Any],
    camera_name: str,
    frame: int | None = None,
) -> Path:
    configure_render(config, camera_name)

    if frame is not None:
        bpy.context.scene.frame_set(int(frame))

    preview_path = output_directory / f"{object_id}_preview.png"
    bpy.context.scene.render.filepath = str(preview_path)
    result = bpy.ops.render.render(write_still=True)

    if "FINISHED" not in result:
        raise RuntimeError("Preview render failed.")

    if not preview_path.exists():
        raise RuntimeError(f"Preview image was not saved: {preview_path}")

    return preview_path


def render_binary_mask(
    obj: bpy.types.Object,
    object_id: str,
    output_directory: Path,
    config: dict[str, Any],
    camera_name: str,
    frame: int | None = None,
) -> Path:
    scene = bpy.context.scene
    configure_render(config, camera_name)

    if frame is not None:
        scene.frame_set(int(frame))

    mask_path = output_directory / f"{object_id}_mask.png"
    temporary_path = output_directory / f"{object_id}_mask_temp.png"
    original_film_transparent = scene.render.film_transparent
    original_filepath = scene.render.filepath
    original_file_format = scene.render.image_settings.file_format
    original_color_mode = scene.render.image_settings.color_mode
    original_color_depth = scene.render.image_settings.color_depth
    render_visibility = {scene_object.name: scene_object.hide_render for scene_object in scene.objects}
    loaded_image = None
    binary_image = None

    try:
        for scene_object in scene.objects:
            if scene_object == obj:
                scene_object.hide_render = False
            elif scene_object.type in RENDERABLE_TYPES:
                scene_object.hide_render = True

        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        scene.render.filepath = str(temporary_path)
        result = bpy.ops.render.render(write_still=True)

        if "FINISHED" not in result:
            raise RuntimeError("Temporary mask render failed.")

        if not temporary_path.exists():
            raise RuntimeError(f"Temporary mask was not saved: {temporary_path}")

        loaded_image = bpy.data.images.load(str(temporary_path), check_existing=False)
        width, height = loaded_image.size

        if width <= 0 or height <= 0:
            raise RuntimeError("Temporary mask has invalid dimensions.")

        source_pixels = list(loaded_image.pixels)
        binary_image = bpy.data.images.new(
            name="TEMP_BINARY_MASK",
            width=width,
            height=height,
            alpha=True,
            float_buffer=False,
        )
        binary_pixels = [0.0] * (width * height * 4)

        for pixel_index in range(width * height):
            source_index = pixel_index * 4
            alpha = source_pixels[source_index + 3]
            value = 1.0 if alpha >= 0.5 else 0.0
            binary_pixels[source_index] = value
            binary_pixels[source_index + 1] = value
            binary_pixels[source_index + 2] = value
            binary_pixels[source_index + 3] = 1.0

        binary_image.pixels.foreach_set(binary_pixels)
        binary_image.update()
        binary_image.filepath_raw = str(mask_path)
        binary_image.file_format = "PNG"
        binary_image.save()

        if not mask_path.exists():
            raise RuntimeError(f"Binary mask was not saved: {mask_path}")

        return mask_path

    finally:
        for scene_object in scene.objects:
            if scene_object.name in render_visibility:
                scene_object.hide_render = render_visibility[scene_object.name]

        scene.render.film_transparent = original_film_transparent
        scene.render.filepath = original_filepath
        scene.render.image_settings.file_format = original_file_format
        scene.render.image_settings.color_mode = original_color_mode
        scene.render.image_settings.color_depth = original_color_depth

        if loaded_image is not None:
            bpy.data.images.remove(loaded_image)

        if binary_image is not None:
            bpy.data.images.remove(binary_image)

        if temporary_path.exists():
            temporary_path.unlink()


def render_depth_map(
    obj: bpy.types.Object,
    object_id: str,
    output_directory: Path,
    config: dict[str, Any],
    camera_name: str,
    frame: int | None = None,
) -> Path:
    scene = bpy.context.scene
    configure_render(config, camera_name)

    if frame is not None:
        scene.frame_set(int(frame))

    depth_path = output_directory / f"{object_id}_depth.exr"
    view_layer = scene.view_layers[0]
    original_filepath = scene.render.filepath
    original_file_format = scene.render.image_settings.file_format
    original_color_mode = scene.render.image_settings.color_mode
    original_color_depth = scene.render.image_settings.color_depth
    original_exr_codec = scene.render.image_settings.exr_codec
    original_use_pass_z = view_layer.use_pass_z
    original_use_compositing = scene.render.use_compositing
    original_compositor_tree = scene.compositing_node_group
    compositor_tree = None

    try:
        view_layer.use_pass_z = True
        scene.render.use_compositing = True
        compositor_tree = bpy.data.node_groups.new(name="TEMP_DEPTH_COMPOSITOR", type="CompositorNodeTree")
        compositor_tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = compositor_tree
        render_layers = compositor_tree.nodes.new(type="CompositorNodeRLayers")
        group_output = compositor_tree.nodes.new(type="NodeGroupOutput")
        group_output.is_active_output = True
        depth_socket = render_layers.outputs.get("Depth")

        if depth_socket is None:
            depth_socket = render_layers.outputs.get("Z")

        if depth_socket is None:
            available_outputs = [socket.name for socket in render_layers.outputs]
            raise RuntimeError(f"Depth output is not available. Available outputs: {available_outputs}")

        output_socket = group_output.inputs.get("Image")

        if output_socket is None:
            raise RuntimeError("Compositor Group Output has no Image input.")

        compositor_tree.links.new(depth_socket, output_socket)
        scene.render.filepath = str(depth_path)
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "ZIP"
        result = bpy.ops.render.render(write_still=True)

        if "FINISHED" not in result:
            raise RuntimeError("Depth render failed.")

        if not depth_path.exists():
            raise RuntimeError(f"Depth EXR file was not saved: {depth_path}")

        return depth_path

    finally:
        scene.compositing_node_group = original_compositor_tree
        scene.render.use_compositing = original_use_compositing
        view_layer.use_pass_z = original_use_pass_z
        scene.render.filepath = original_filepath
        scene.render.image_settings.file_format = original_file_format
        scene.render.image_settings.color_mode = original_color_mode
        scene.render.image_settings.color_depth = original_color_depth
        scene.render.image_settings.exr_codec = original_exr_codec

        if compositor_tree is not None:
            scene.compositing_node_group = original_compositor_tree

            if compositor_tree.users == 0:
                bpy.data.node_groups.remove(compositor_tree)


def vector_to_list(value: Any) -> list[float]:
    return [float(value[0]), float(value[1]), float(value[2])]


def euler_to_degrees(value: Any) -> list[float]:
    return [float(math.degrees(value[0])), float(math.degrees(value[1])), float(math.degrees(value[2]))]


def matrix_to_rows(value: Any) -> list[list[float]]:
    return [[float(cell) for cell in row] for row in value]


def collect_camera_metadata(camera_name: str) -> dict[str, Any]:
    scene = bpy.context.scene
    camera_object = bpy.data.objects.get(camera_name)

    if camera_object is None or camera_object.type != "CAMERA":
        raise RuntimeError(f"Camera not found for metadata: {camera_name}")

    return {
        "camera_name": camera_name,
        "camera_position": vector_to_list(camera_object.location),
        "camera_rotation_degrees": euler_to_degrees(camera_object.rotation_euler),
        "camera_matrix_world": matrix_to_rows(camera_object.matrix_world),
        "focal_length_mm": float(camera_object.data.lens),
        "sensor_width_mm": float(camera_object.data.sensor_width),
        "clip_start": float(camera_object.data.clip_start),
        "clip_end": float(camera_object.data.clip_end),
        "image_resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
    }


def store_custom_properties(
    obj: bpy.types.Object,
    object_id: str,
    model_path: Path,
    scale_factor: float,
    dimensions_scene: list[float],
    dimensions_mm: list[float],
) -> None:
    obj["object_id"] = object_id
    obj["source_file"] = str(model_path)
    obj["source_scale"] = scale_factor
    obj["dimension_x_scene"] = dimensions_scene[0]
    obj["dimension_y_scene"] = dimensions_scene[1]
    obj["dimension_z_scene"] = dimensions_scene[2]
    obj["dimension_x_mm"] = dimensions_mm[0]
    obj["dimension_y_mm"] = dimensions_mm[1]
    obj["dimension_z_mm"] = dimensions_mm[2]


def import_product(
    model_path: Path,
    config: dict[str, Any],
    object_id: str,
    logger: logging.Logger,
) -> ProductImportResult:
    scene_objects = get_config_scene_objects(config)
    collection_name = str(scene_objects["products_collection"])
    conveyor_name = str(scene_objects["conveyor"])
    spawn_point_name = str(scene_objects["spawn_point"])
    source_units = str(config.get("source_units", "meters"))
    scene_units = str(config.get("scene_units", "meters"))

    logger.info("Clearing PRODUCTS collection")
    clear_products_collection(collection_name)
    logger.info("Loading model: %s", model_path.name)
    imported_objects = import_model(model_path)
    meshes = collect_imported_meshes(imported_objects)
    product = join_mesh_objects(meshes)
    move_object_to_collection(product, collection_name)
    validate_finite_geometry(product)
    scale_factor = apply_model_scale(product, source_units=source_units, scene_units=scene_units)
    set_origin_to_geometry(product)
    conveyor = bpy.data.objects[conveyor_name]
    spawn_point = bpy.data.objects[spawn_point_name]
    place_model_on_point(product, spawn_point, conveyor)
    assign_default_material(product)
    dimensions_scene = get_dimensions_scene_units(product)
    dimensions_mm = scene_units_to_mm(dimensions_scene, scene_units)
    warnings = validate_product_size(product, conveyor, dimensions_scene, config)
    store_custom_properties(product, object_id, model_path, scale_factor, dimensions_scene, dimensions_mm)
    logger.info("Dimensions: %.2f x %.2f x %.2f mm", dimensions_mm[0], dimensions_mm[1], dimensions_mm[2])
    logger.info("Position: X=%.4f, Y=%.4f, Z=%.4f", product.location.x, product.location.y, product.location.z)

    for warning in warnings:
        logger.warning(warning)

    return ProductImportResult(
        obj=product,
        scale_factor=scale_factor,
        dimensions_scene=dimensions_scene,
        dimensions_mm=dimensions_mm,
        warnings=warnings,
    )


def validate_product_size(
    obj: bpy.types.Object,
    conveyor: bpy.types.Object,
    dimensions_scene: list[float],
    config: dict[str, Any],
) -> list[str]:
    warnings = []
    conveyor_width = float(conveyor.dimensions.x)
    product_width = float(dimensions_scene[0])
    clearance = float(config.get("physical_validation", {}).get("conveyor_clearance_m", 0.02))
    available_width = max(0.0, conveyor_width - clearance)

    if product_width > available_width:
        warnings.append(
            f"Product width {product_width:.4f} m exceeds available conveyor width {available_width:.4f} m."
        )

    minimum, maximum = get_world_bounds(obj)

    if any(not math.isfinite(value) for value in (minimum.x, minimum.y, minimum.z, maximum.x, maximum.y, maximum.z)):
        warnings.append("Product world bounds contain invalid coordinates.")

    return warnings


def load_classifier_result(project_root: Path, result_json_value: str | None) -> ClassifierResult:
    if not result_json_value:
        return ClassifierResult(
            path=None,
            raw=None,
            object_id=None,
            class_id=None,
            target_zone=None,
            dimensions_mm=None,
            has_circular_section=None,
            is_dimension_valid=None,
            reason=None,
            valid=False,
            error="Classifier result JSON is not provided.",
            warnings=[],
        )

    result_path = resolve_project_path(project_root, result_json_value)

    if result_path is None or not result_path.exists():
        return ClassifierResult(
            path=result_path,
            raw=None,
            object_id=None,
            class_id=None,
            target_zone=None,
            dimensions_mm=None,
            has_circular_section=None,
            is_dimension_valid=None,
            reason=None,
            valid=False,
            error=f"Classifier result JSON was not found: {result_path}",
            warnings=[],
        )

    try:
        raw = load_json(result_path)
    except Exception as error:
        return ClassifierResult(
            path=result_path,
            raw=None,
            object_id=None,
            class_id=None,
            target_zone=None,
            dimensions_mm=None,
            has_circular_section=None,
            is_dimension_valid=None,
            reason=None,
            valid=False,
            error=str(error),
            warnings=[],
        )

    return validate_classifier_result(result_path, raw)


def validate_classifier_result(result_path: Path, raw: dict[str, Any]) -> ClassifierResult:
    warnings = []
    class_id = normalize_optional_text(raw.get("class_id"))
    target_zone = normalize_optional_text(raw.get("target_zone"))
    object_id = normalize_optional_text(raw.get("object_id"))
    reason = normalize_optional_text(raw.get("reason"))
    dimensions_mm = parse_optional_float_list(raw.get("dimensions_mm"), 3)
    has_circular_section = parse_optional_bool(raw.get("has_circular_section"))
    is_dimension_valid = parse_optional_bool(raw.get("is_dimension_valid"))

    if raw.get("dimensions_mm") is not None and dimensions_mm is None:
        warnings.append("dimensions_mm must be an array of three numbers.")

    if class_id not in ACCEPTED_CLASSES:
        return ClassifierResult(
            path=result_path,
            raw=raw,
            object_id=object_id,
            class_id=class_id,
            target_zone=target_zone,
            dimensions_mm=dimensions_mm,
            has_circular_section=has_circular_section,
            is_dimension_valid=is_dimension_valid,
            reason=reason,
            valid=False,
            error=f"Unknown or missing class_id: {class_id}",
            warnings=warnings,
        )

    if target_zone not in ACCEPTED_CLASSES:
        return ClassifierResult(
            path=result_path,
            raw=raw,
            object_id=object_id,
            class_id=class_id,
            target_zone=target_zone,
            dimensions_mm=dimensions_mm,
            has_circular_section=has_circular_section,
            is_dimension_valid=is_dimension_valid,
            reason=reason,
            valid=False,
            error=f"Unknown or missing target_zone: {target_zone}",
            warnings=warnings,
        )

    if class_id != target_zone:
        return ClassifierResult(
            path=result_path,
            raw=raw,
            object_id=object_id,
            class_id=class_id,
            target_zone=target_zone,
            dimensions_mm=dimensions_mm,
            has_circular_section=has_circular_section,
            is_dimension_valid=is_dimension_valid,
            reason=reason,
            valid=False,
            error=f"class_id and target_zone mismatch: {class_id} != {target_zone}",
            warnings=warnings,
        )

    return ClassifierResult(
        path=result_path,
        raw=raw,
        object_id=object_id,
        class_id=class_id,
        target_zone=target_zone,
        dimensions_mm=dimensions_mm,
        has_circular_section=has_circular_section,
        is_dimension_valid=is_dimension_valid,
        reason=reason,
        valid=True,
        error=None,
        warnings=warnings,
    )


def normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, str):
        result = value.strip()
    else:
        result = str(value).strip()

    return result.upper() if result else None


def parse_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    return None


def parse_optional_float_list(value: Any, expected_length: int) -> list[float] | None:
    if value is None:
        return None

    if not isinstance(value, list) or len(value) != expected_length:
        return None

    result = []

    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(number):
            return None

        result.append(number)

    return result


def get_route_points(config: dict[str, Any], product: bpy.types.Object) -> RoutePoints:
    routing = config.get("routing", {})
    points_config = routing.get("points", {}) if isinstance(routing, dict) else {}
    z = float(product.location.z)

    return RoutePoints(
        start=get_config_or_scene_point(points_config, "start", ["ZONE_A"], [0.0, -3.4, z], z),
        camera=get_config_or_scene_point(points_config, "camera", ["CAMERA_ZONE"], [0.0, -1.0, z], z),
        sorter=get_config_or_scene_point(points_config, "sorter", ["CONVEYOR_C"], [0.0, 1.8, z], z),
        stop_before_sorter=get_config_or_scene_point(points_config, "stop_before_sorter", [], [0.0, 1.1, z], z),
        b_end=get_config_or_scene_point(points_config, "b_end", ["ZONE_B"], [0.0, 4.2, z], z),
        c_end=get_config_or_scene_point(points_config, "c_end", ["ZONE_C"], [-2.3, 1.8, z], z),
        d_end=get_config_or_scene_point(points_config, "d_end", ["ZONE_D"], [2.3, 1.8, z], z),
    )


def get_config_or_scene_point(
    points_config: dict[str, Any],
    key: str,
    object_names: list[str],
    fallback: list[float],
    z: float,
) -> list[float]:
    configured = points_config.get(key)

    if isinstance(configured, list) and len(configured) in {2, 3}:
        x = float(configured[0])
        y = float(configured[1])
        return [x, y, z]

    for object_name in object_names:
        obj = bpy.data.objects.get(object_name)

        if obj is not None:
            return [float(obj.location.x), float(obj.location.y), z]

    return [float(fallback[0]), float(fallback[1]), z]


def get_animation_config(config: dict[str, Any]) -> dict[str, int]:
    animation = config.get("animation", {})

    if not isinstance(animation, dict):
        animation = {}

    return {
        "frame_start": int(animation.get("frame_start", 1)),
        "camera_frame": int(animation.get("camera_frame", 60)),
        "camera_capture_frame": int(animation.get("camera_capture_frame", 65)),
        "camera_hold_end": int(animation.get("camera_hold_end", 75)),
        "sorter_frame": int(animation.get("sorter_frame", 120)),
        "actuator_start_frame": int(animation.get("actuator_start_frame", 125)),
        "actuator_extended_frame": int(animation.get("actuator_extended_frame", 140)),
        "actuator_retract_frame": int(animation.get("actuator_retract_frame", 155)),
        "destination_frame": int(animation.get("destination_frame", 180)),
        "frame_end": int(animation.get("frame_end", 200)),
        "fps": int(animation.get("fps", 30)),
    }


def animate_route(
    product: bpy.types.Object,
    config: dict[str, Any],
    classifier: ClassifierResult,
    animate: bool,
    logger: logging.Logger,
) -> RouteResult:
    route_points = get_route_points(config, product)
    animation = get_animation_config(config)
    scene = bpy.context.scene
    scene.frame_start = animation["frame_start"]
    scene.frame_end = animation["frame_end"]
    scene.render.fps = animation["fps"]
    active_class = classifier.class_id if classifier.valid else None
    route_status = "completed"
    route_error = None

    if animate and not classifier.valid:
        route_status = "error"
        route_error = classifier.error

    product.animation_data_clear()
    if animate:
        route_keyframes = build_product_route_keyframes(route_points, animation, active_class, route_status)

        for keyframe in route_keyframes:
            product.location = keyframe["position"]
            product.keyframe_insert(data_path="location", frame=keyframe["frame"])

        set_object_interpolation(product, "LINEAR")
    else:
        product.location = route_points.camera
        bpy.context.view_layer.update()
        position = vector_to_list(product.location)
        route_keyframes = [
            {
                "frame": animation["camera_frame"],
                "position": position,
                "label": "preview",
            }
        ]

    actuator_keyframes = animate_actuators(
        config,
        active_class if animate and route_status == "completed" else None,
        animation,
    ) if animate else []

    if route_error:
        logger.error(route_error)

    initial_position = list(route_keyframes[0]["position"]) if route_keyframes else vector_to_list(product.location)
    final_position = list(route_keyframes[-1]["position"]) if route_keyframes else vector_to_list(product.location)
    active_actuator = active_class if active_class in {"C", "D"} and route_status == "completed" and animate else None
    scene.frame_set(animation["camera_capture_frame"] if animate else animation["camera_frame"])

    return RouteResult(
        status=route_status,
        error=route_error,
        active_actuator=active_actuator,
        route_keyframes=route_keyframes,
        actuator_keyframes=actuator_keyframes,
        initial_position=initial_position,
        final_position=final_position,
    )


def build_product_route_keyframes(
    points: RoutePoints,
    animation: dict[str, int],
    class_id: str | None,
    status: str,
) -> list[dict[str, Any]]:
    start = animation["frame_start"]
    camera = animation["camera_frame"]
    hold = animation["camera_hold_end"]
    sorter = animation["sorter_frame"]
    destination = animation["destination_frame"]
    frame_end = animation["frame_end"]

    if status != "completed":
        return [
            {"frame": start, "position": points.start, "label": "start"},
            {"frame": camera, "position": points.camera, "label": "camera"},
            {"frame": hold, "position": points.camera, "label": "camera_hold"},
            {"frame": sorter, "position": points.stop_before_sorter, "label": "stop_before_sorter"},
            {"frame": frame_end, "position": points.stop_before_sorter, "label": "error_stop"},
        ]

    if class_id == "C":
        final_point = points.c_end
        final_label = "zone_c"
    elif class_id == "D":
        final_point = points.d_end
        final_label = "zone_d"
    else:
        final_point = points.b_end
        final_label = "zone_b"

    return [
        {"frame": start, "position": points.start, "label": "start"},
        {"frame": camera, "position": points.camera, "label": "camera"},
        {"frame": hold, "position": points.camera, "label": "camera_hold"},
        {"frame": sorter, "position": points.sorter, "label": "sorter"},
        {"frame": destination, "position": final_point, "label": final_label},
        {"frame": frame_end, "position": final_point, "label": "stable"},
    ]


def set_object_interpolation(obj: bpy.types.Object, interpolation: str) -> None:
    if obj.animation_data is None or obj.animation_data.action is None:
        return

    for fcurve in iter_action_fcurves(obj.animation_data.action):
        for point in fcurve.keyframe_points:
            point.interpolation = interpolation


def iter_action_fcurves(action: Any) -> list[Any]:
    legacy_fcurves = getattr(action, "fcurves", None)

    if legacy_fcurves is not None:
        return list(legacy_fcurves)

    fcurves = []

    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for channelbag in getattr(strip, "channelbags", []):
                fcurves.extend(list(getattr(channelbag, "fcurves", [])))

    return fcurves


def animate_actuators(config: dict[str, Any], active_class: str | None, animation: dict[str, int]) -> list[dict[str, Any]]:
    actuator_config = config.get("actuators", {})
    keyframes = []

    if not isinstance(actuator_config, dict):
        return keyframes

    for logical_name in ("C", "D"):
        logical_config = actuator_config.get(logical_name, {})
        object_names = logical_config.get("objects", [])
        axis = str(logical_config.get("extension_axis", "X")).lower()
        distance = float(logical_config.get("extension_distance_m", 0.0))
        objects = [bpy.data.objects.get(str(name)) for name in object_names]
        objects = [obj for obj in objects if obj is not None]

        for obj in objects:
            obj.animation_data_clear()
            rest_location = obj.location.copy()

            for frame in (animation["frame_start"], animation["sorter_frame"]):
                obj.location = rest_location
                obj.keyframe_insert(data_path="location", frame=frame)
                keyframes.append(
                    {
                        "actuator": logical_name,
                        "object": obj.name,
                        "frame": frame,
                        "position": vector_to_list(obj.location),
                        "state": "rest",
                    }
                )

            if active_class == logical_name:
                extended_location = rest_location.copy()
                setattr(extended_location, axis, getattr(extended_location, axis) + distance)

                for frame, state, location in (
                    (animation["actuator_extended_frame"], "extended", extended_location),
                    (animation["actuator_retract_frame"], "extended", extended_location),
                    (animation["destination_frame"], "rest", rest_location),
                    (animation["frame_end"], "rest", rest_location),
                ):
                    obj.location = location
                    obj.keyframe_insert(data_path="location", frame=frame)
                    keyframes.append(
                        {
                            "actuator": logical_name,
                            "object": obj.name,
                            "frame": frame,
                            "position": vector_to_list(obj.location),
                            "state": state,
                        }
                    )
                obj.location = rest_location
            else:
                for frame in (animation["destination_frame"], animation["frame_end"]):
                    obj.location = rest_location
                    obj.keyframe_insert(data_path="location", frame=frame)
                    keyframes.append(
                        {
                            "actuator": logical_name,
                            "object": obj.name,
                            "frame": frame,
                            "position": vector_to_list(obj.location),
                            "state": "rest",
                        }
                    )

            set_object_interpolation(obj, "LINEAR")

    return keyframes


def render_animation_frames(
    output_directory: Path,
    object_id: str,
    config: dict[str, Any],
    camera_name: str,
    frame_start: int,
    frame_end: int,
) -> list[Path]:
    scene = bpy.context.scene
    configure_render(config, camera_name)
    original_frame_start = scene.frame_start
    original_frame_end = scene.frame_end
    original_filepath = scene.render.filepath
    original_file_format = scene.render.image_settings.file_format
    scene.frame_start = int(frame_start)
    scene.frame_end = int(frame_end)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output_directory / f"{object_id}_")

    for old_file in output_directory.glob(f"{object_id}_*.png"):
        old_file.unlink()

    try:
        result = bpy.ops.render.render(animation=True)

        if "FINISHED" not in result:
            raise RuntimeError("Animation frame render failed.")

        files = sorted(output_directory.glob(f"{object_id}_*.png"))

        if not files:
            raise RuntimeError(f"No animation frames were saved in: {output_directory}")

        return files

    finally:
        scene.frame_start = original_frame_start
        scene.frame_end = original_frame_end
        scene.render.filepath = original_filepath
        scene.render.image_settings.file_format = original_file_format


def render_animation_video(
    output_directory: Path,
    object_id: str,
    config: dict[str, Any],
    camera_name: str,
    frame_start: int,
    frame_end: int,
) -> Path:
    scene = bpy.context.scene
    configure_render(config, camera_name)
    original_frame_start = scene.frame_start
    original_frame_end = scene.frame_end
    original_filepath = scene.render.filepath
    original_file_format = scene.render.image_settings.file_format
    original_media_type = getattr(scene.render.image_settings, "media_type", None)
    video_path = output_directory / f"{object_id}.mp4"
    scene.frame_start = int(frame_start)
    scene.frame_end = int(frame_end)
    scene.render.filepath = str(video_path)
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"

    try:
        result = bpy.ops.render.render(animation=True)

        if "FINISHED" not in result:
            raise RuntimeError("Animation video render failed.")

        if not video_path.exists():
            raise RuntimeError(f"Video was not saved: {video_path}")

        return video_path

    finally:
        scene.frame_start = original_frame_start
        scene.frame_end = original_frame_end
        scene.render.filepath = original_filepath
        if original_media_type is not None:
            scene.render.image_settings.media_type = original_media_type
        scene.render.image_settings.file_format = original_file_format


def project_object_bbox(
    obj: bpy.types.Object,
    camera_object: bpy.types.Object,
    scene: bpy.types.Scene,
) -> dict[str, Any]:
    if world_to_camera_view is None:
        raise RuntimeError("world_to_camera_view is unavailable.")

    corners = get_world_bbox_corners(obj)
    projected = [world_to_camera_view(scene, camera_object, corner) for corner in corners]

    if any(point.z < 0.0 for point in projected):
        raise RuntimeError("Object is behind the camera.")

    xs = [point.x for point in projected]
    ys = [point.y for point in projected]
    resolution_x = int(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    resolution_y = int(scene.render.resolution_y * scene.render.resolution_percentage / 100)
    min_x = max(0, min(resolution_x, int(math.floor(min(xs) * resolution_x))))
    max_x = max(0, min(resolution_x, int(math.ceil(max(xs) * resolution_x))))
    min_y = max(0, min(resolution_y, int(math.floor((1.0 - max(ys)) * resolution_y))))
    max_y = max(0, min(resolution_y, int(math.ceil((1.0 - min(ys)) * resolution_y))))
    unclipped_area = max(0.0, (max(xs) - min(xs)) * resolution_x) * max(0.0, (max(ys) - min(ys)) * resolution_y)
    clipped_area = max(0, max_x - min_x) * max(0, max_y - min_y)
    visible_fraction = 0.0 if unclipped_area <= 0.0 else float(clipped_area / unclipped_area)
    visible_fraction = max(0.0, min(1.0, visible_fraction))

    return {
        "bbox_xyxy": [min_x, min_y, max_x, max_y],
        "bbox_width": int(max_x - min_x),
        "bbox_height": int(max_y - min_y),
        "center_xy": [(min_x + max_x) / 2.0, (min_y + max_y) / 2.0],
        "visible_fraction": visible_fraction,
    }


def deterministic_random(seed: int, identity: str, sample_index: int) -> random.Random:
    token = f"{seed}:{identity}:{sample_index}"
    value = 0

    for character in token:
        value = (value * 131 + ord(character)) % (2**32)

    return random.Random(value)


def randomize_lighting(config: dict[str, Any], rng: random.Random) -> dict[str, float]:
    lighting = config.get("lighting", {})
    result = {}

    if not isinstance(lighting, dict) or not lighting.get("randomize", False):
        return result

    scene_objects = get_config_scene_objects(config)
    pairs = [
        ("main_light", "main_energy_min", "main_energy_max"),
        ("fill_light", "fill_energy_min", "fill_energy_max"),
        ("side_light", "side_energy_min", "side_energy_max"),
    ]

    for object_key, minimum_key, maximum_key in pairs:
        object_name = scene_objects.get(object_key)
        light_object = bpy.data.objects.get(str(object_name)) if object_name else None

        if light_object is None or light_object.type != "LIGHT":
            continue

        energy = rng.uniform(float(lighting.get(minimum_key, light_object.data.energy)), float(lighting.get(maximum_key, light_object.data.energy)))
        light_object.data.energy = energy
        result[f"{object_key}_energy"] = float(energy)

    return result


def append_manifest_row(manifest_path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = manifest_path.exists()

    with manifest_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow({name: row.get(name) for name in fieldnames})
