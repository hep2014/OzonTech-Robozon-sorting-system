from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLENDER_MODEL_EXTENSIONS = {".stl", ".obj", ".fbx", ".glb", ".gltf"}
STEP_EXTENSIONS = {".step", ".stp", ".stap"}

if str(PROJECT_ROOT) not in sys.path:
    # При запуске из любой папки добавляем корень репозитория, чтобы импорт `src.*` был стабильным.
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import analyze_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run classifier analysis and pass the result to the Blender sorting scene."
    )
    parser.add_argument("model", type=Path, help="STL/STEP model to classify and visualize")
    parser.add_argument("--output-dir", type=Path, default=Path("blender_dataset/output/end_to_end"))
    parser.add_argument("--blender-exe", type=Path, default=None)
    parser.add_argument("--blender-project", type=Path, default=Path("blender_dataset"))
    parser.add_argument("--scene", type=Path, default=Path("scenes/sorting_scene.blend"))
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_config.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save-depth", action="store_true")
    parser.add_argument("--save-mask", action="store_true")
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--video-format", choices=["none", "mp4"], default="none")
    parser.add_argument("--strict", action="store_true")
    return parser


def resolve_existing_path(path: Path, base: Path = PROJECT_ROOT) -> Path:
    candidate = path if path.is_absolute() else base / path
    # resolve(strict=False) оставляет понятный абсолютный путь даже до проверки существования.
    return candidate.expanduser().resolve()


def find_blender_executable(explicit_path: Path | None) -> Path:
    candidates: list[Path] = []

    if explicit_path is not None:
        # Явный аргумент имеет самый высокий приоритет.
        candidates.append(explicit_path)

    env_path = os.environ.get("BLENDER_EXE")
    if env_path:
        # Переменная окружения удобна для повторных запусков без длинного пути в команде.
        candidates.append(Path(env_path))

    path_from_env = shutil.which("blender")
    if path_from_env:
        # Если Blender добавлен в PATH, используем системный способ поиска.
        candidates.append(Path(path_from_env))

    candidates.extend(
        [
            Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"),
            Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"),
            Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"),
            Path(r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"),
        ]
    )

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved

    raise FileNotFoundError(
        "Blender executable was not found. Pass --blender-exe or set BLENDER_EXE."
    )


def find_visual_model(model_path: Path) -> Path:
    suffix = model_path.suffix.lower()

    if suffix in BLENDER_MODEL_EXTENSIONS:
        # Mesh-форматы Blender может импортировать напрямую.
        return model_path

    if suffix in STEP_EXTENSIONS:
        # STEP классифицируем как CAD, а для Blender берём соседний STL с тем же именем.
        for extension in (".stl", ".STL", ".obj", ".glb", ".gltf", ".fbx"):
            candidate = model_path.with_suffix(extension)
            if candidate.exists():
                return candidate.resolve()

    raise FileNotFoundError(
        f"No Blender-compatible sibling model was found for {model_path}."
    )


def write_classifier_result(model_path: Path, visual_model_path: Path, output_dir: Path) -> Path:
    result = analyze_file(model_path, catch_errors=False)
    data = result.to_dict()
    # Это поле не нужно классификатору, но помогает понять, почему для STEP в Blender поехал STL.
    data["visual_model_file"] = str(visual_model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "classifier_result.json"
    result_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result_path


def build_blender_command(
    args: argparse.Namespace,
    blender_exe: Path,
    blender_project: Path,
    scene_path: Path,
    visual_model_path: Path,
    classifier_json: Path,
    output_dir: Path,
) -> list[str]:
    command = [
        str(blender_exe),
        str(scene_path),
        "--background",
        "--python",
        str(blender_project / "scripts" / "run_sorting_scene.py"),
        "--",
        "--model",
        str(visual_model_path),
        "--result-json",
        str(classifier_json),
        "--output-dir",
        str(output_dir),
        "--config",
        str(args.config),
        "--project-root",
        str(blender_project),
        "--seed",
        str(args.seed),
        "--animate",
        "--video-format",
        args.video_format,
    ]

    if args.render:
        command.append("--render")

    if args.save_depth:
        command.append("--save-depth")
    else:
        # По умолчанию end-to-end прогон быстрый: RGB/mask есть, EXR-depth не пишем без просьбы.
        command.append("--no-save-depth")

    if args.save_mask:
        command.append("--save-mask")
    else:
        command.append("--no-save-mask")

    if args.frame_end is not None:
        command.extend(["--frame-end", str(args.frame_end)])

    if args.strict:
        command.append("--strict")

    return command


def read_blender_metadata(output_dir: Path) -> dict[str, Any]:
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        return {}

    return json.loads(metadata_path.read_text(encoding="utf-8"))


def main() -> int:
    args = build_parser().parse_args()
    model_path = resolve_existing_path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    blender_project = resolve_existing_path(args.blender_project)
    scene_path = resolve_existing_path(args.scene, base=blender_project)
    config_path = resolve_existing_path(args.config, base=blender_project)
    output_dir = resolve_existing_path(args.output_dir)

    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    blender_exe = find_blender_executable(args.blender_exe)
    visual_model_path = find_visual_model(model_path)
    classifier_json = write_classifier_result(model_path, visual_model_path, output_dir)
    command = build_blender_command(
        args=args,
        blender_exe=blender_exe,
        blender_project=blender_project,
        scene_path=scene_path,
        visual_model_path=visual_model_path,
        classifier_json=classifier_json,
        output_dir=output_dir,
    )

    print("Running Blender:")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))
    completed = subprocess.run(command, cwd=blender_project)
    metadata = read_blender_metadata(output_dir)
    summary = {
        "status": metadata.get("status"),
        "class_id": metadata.get("class_id"),
        "target_zone": metadata.get("target_zone"),
        "source_model": str(model_path),
        "visual_model": str(visual_model_path),
        "classifier_result": str(classifier_json),
        "blender_output": str(output_dir),
        "blender_returncode": completed.returncode,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
