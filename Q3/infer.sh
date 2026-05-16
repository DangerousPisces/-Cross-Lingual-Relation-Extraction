#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Validate arguments
if [ "$#" -ne 3 ]; then
    echo "Usage: ./infer.sh <en/hi/kn/or/tcy> <test_file_path> <output_dir>"
    exit 1
fi

LANG_CODE=$1
TEST_FILE_PATH=$2
OUTPUT_DIR=$3

# Ensure the language code is valid
if [[ "$LANG_CODE" != "en" && "$LANG_CODE" != "hi" && "$LANG_CODE" != "kn" && "$LANG_CODE" != "or" && "$LANG_CODE" != "tcy" ]]; then
    echo "Error: Language code must be one of: en, hi, kn, or, tcy."
    exit 1
fi

# You can hardcode Q3_ or use the dynamic trick from before: CURRENT_DIR=$(basename "$PWD")
OUTPUT_FILE="${OUTPUT_DIR}/Q3_${LANG_CODE}.jsonl"

# Default Base Model and English retrieval pool
BASE_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
TRAIN_POOL="../en_sft_dataset/train.jsonl"
MAP_PATH=""

# Determine the correct mapping file based on language code
if [ "$LANG_CODE" == "hi" ]; then
    MAP_PATH="../sft_dataset/hi_map.json"
elif [ "$LANG_CODE" == "kn" ]; then
    MAP_PATH="../sft_dataset/kn_map.json"
elif [ "$LANG_CODE" == "or" ]; then
    MAP_PATH="../sft_dataset/or_map.json"
elif [ "$LANG_CODE" == "tcy" ]; then
    MAP_PATH="../sft_dataset/tcy_map.json"
fi

# Create the target output directory
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Running Inference Task 3 (vLLM + FAISS)"
echo "Language Code : $LANG_CODE"
echo "Input File    : $TEST_FILE_PATH"
echo "Output File   : $OUTPUT_FILE"
echo "=========================================="

# Use the safer array syntax to prevent string parsing errors with spaces
CMD=(
    python infer.py
    --model_name "$BASE_MODEL"
    --train_data_path "$TRAIN_POOL"
    --test_file "$TEST_FILE_PATH"
    --output_file "$OUTPUT_FILE"
)

# Append mapping path only if one exists for the language
if [ -n "$MAP_PATH" ] && [ -f "$MAP_PATH" ]; then
    CMD+=(--map_path "$MAP_PATH")
fi

# Run the command
"${CMD[@]}"

echo "Inference complete! Output saved to: $OUTPUT_FILE"