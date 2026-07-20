#!/usr/bin/env bash
set -euo pipefail

BLENDER_PATH="${1:?Blender executable path is required}"
MODEL_OR_DIR="${2:-../models}"
OUTPUT_DIR="${3:-output/dataset}"
CONFIG="${4:-configs/dataset_config.json}"
IMAGES_PER_MODEL="${5:-1}"
SEED="${6:-42}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARGS=(scenes/sorting_scene.blend --background --python scripts/generate_dataset.py -- --output-dir "$OUTPUT_DIR" --config "$CONFIG" --images-per-model "$IMAGES_PER_MODEL" --seed "$SEED")

if [[ -f "$MODEL_OR_DIR" ]]; then
  ARGS+=(--model "$MODEL_OR_DIR")
else
  ARGS+=(--models-dir "$MODEL_OR_DIR")
fi

cd "$SCRIPT_DIR"
"$BLENDER_PATH" "${ARGS[@]}"
