#!/bin/bash

set -e

if [ "$#" -ne 3 ]; then
    echo "Usage: ./infer.sh <en/hi/kn/or/tcy> <test_file_path> <output_dir>"
    exit 1
fi

LANG_CODE=$1
TEST_FILE_PATH=$2
OUTPUT_DIR=$3

if [[ "$LANG_CODE" != "en" && "$LANG_CODE" != "hi" && "$LANG_CODE" != "kn" && "$LANG_CODE" != "or" && "$LANG_CODE" != "tcy" ]]; then
    echo "Error: Language code must be one of: en, hi, kn, or, tcy."
    exit 1
fi

# Grab the name of the directory we are currently in (e.g., "Q1" or "Q2")
CURRENT_DIR=$(basename "$PWD")

# Create the output filename dynamically: e.g., "Q2_tcy.jsonl"
OUTPUT_FILE="${OUTPUT_DIR}/${CURRENT_DIR}_${LANG_CODE}.jsonl"

BASE_MODEL="Qwen/Qwen2.5-1.5B"

# Point to the evaluator's output directory
MODEL_ROOT="$OUTPUT_DIR"
MAP_PATH=""

if [ "$LANG_CODE" == "hi" ]; then
    MAP_PATH="../sft_dataset/hi_map.json"
elif [ "$LANG_CODE" == "kn" ]; then
    MAP_PATH="../sft_dataset/kn_map.json"
elif [ "$LANG_CODE" == "or" ]; then
    MAP_PATH="../sft_dataset/or_map.json"
elif [ "$LANG_CODE" == "tcy" ]; then
    MAP_PATH="../sft_dataset/tcy_map.json"
fi

if [ -d "${MODEL_ROOT}/epoch_5" ]; then
    MODEL_DIR="${MODEL_ROOT}/epoch_5"
else
    MODEL_DIR="$(find "$MODEL_ROOT" -maxdepth 1 -type d -name 'epoch_*' | sort -V | tail -n 1)"
    if [ -z "$MODEL_DIR" ]; then
        echo "Error: No epoch_* checkpoint found under ${MODEL_ROOT}"
        exit 1
    fi
fi

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Running Inference Task"
echo "Language Code : $LANG_CODE"
echo "Input File    : $TEST_FILE_PATH"
echo "Output File   : $OUTPUT_FILE"
echo "Model Dir     : $MODEL_DIR"
echo "=========================================="

CMD=(
    python infer.py
    --base_model_name "$BASE_MODEL"
    --model_dir "$MODEL_DIR"
    --test_file "$TEST_FILE_PATH"
    --output_file "$OUTPUT_FILE"
)

if [ -n "$MAP_PATH" ] && [ -f "$MAP_PATH" ]; then
    CMD+=(--map_path "$MAP_PATH")
fi

"${CMD[@]}"

echo "Inference complete! Output saved to: $OUTPUT_FILE"