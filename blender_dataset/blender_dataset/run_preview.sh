#!/usr/bin/env bash
set -euo pipefail

BLENDER_PATH="${1:?Blender executable path is required}"
MODEL="${2:?Model path is required}"
OUTPUT_DIR="${3:-output/preview}"
CONFIG="${4:-configs/dataset_config.json}"

"$BLENDER_PATH" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "$MODEL" --output-dir "$OUTPUT_DIR" --config "$CONFIG" --preview
