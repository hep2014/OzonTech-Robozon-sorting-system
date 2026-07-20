#!/usr/bin/env bash
set -euo pipefail

BLENDER_PATH="${1:?Blender executable path is required}"
MODEL="${2:?Model path is required}"
RESULT_JSON="${3:-}"
OUTPUT_DIR="${4:-output/run}"
CONFIG="${5:-configs/dataset_config.json}"

ARGS=(scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "$MODEL" --output-dir "$OUTPUT_DIR" --config "$CONFIG" --animate)

if [[ -n "$RESULT_JSON" ]]; then
  ARGS+=(--result-json "$RESULT_JSON")
fi

"$BLENDER_PATH" "${ARGS[@]}"
