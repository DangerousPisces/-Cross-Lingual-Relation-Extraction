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
    echo "Error: Language code must be 'en', 'hi', 'kn', 'or', or 'tcy'."
    exit 1
fi

# Grab the name of the directory we are currently in (e.g., "Q1")
CURRENT_DIR=$(basename "$PWD")

# Create the output filename dynamically: e.g., "Q1_tcy.jsonl"
OUTPUT_FILE="${OUTPUT_DIR}/${CURRENT_DIR}_${LANG_CODE}.jsonl"

BASE_MODEL="Qwen/Qwen2.5-1.5B"

# Use the passed output directory as the root to find the model
MODEL_ROOT="$OUTPUT_DIR"
LABEL_PATH="../labels2idx.json"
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
    MODEL_DIR=$(find "$MODEL_ROOT" -maxdepth 1 -type d -name 'epoch_*' | sort -V | tail -n 1)
    if [ -z "$MODEL_DIR" ]; then
        echo "Error: No epoch_* checkpoint directory found under ${MODEL_ROOT}"
        exit 1
    fi
fi

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Running Inference Task 1"
echo "Language Code : $LANG_CODE"
echo "Input File    : $TEST_FILE_PATH"
echo "Output File   : $OUTPUT_FILE"
echo "Model Dir     : $MODEL_DIR"
echo "=========================================="

CMD=(
    python infer.py
    --base_model_name "$BASE_MODEL"
    --model_dir "$MODEL_DIR"
    --test_data_path "$TEST_FILE_PATH"
    --output_path "$OUTPUT_FILE"
    --label_path "$LABEL_PATH"
)

if [ -n "$MAP_PATH" ] && [ -f "$MAP_PATH" ]; then
    CMD+=(--map_path "$MAP_PATH")
fi

"${CMD[@]}"

echo "Inference complete! Output saved to: $OUTPUT_FILE"