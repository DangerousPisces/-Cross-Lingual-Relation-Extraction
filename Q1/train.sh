#!/bin/bash

set -e

OUTPUT_DIR="${1:-./output}"

echo "Starting training..."
echo "Using default paths and hyperparameters from train.py."
echo "Saving checkpoints and logs to: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

python train.py --output_dir "$OUTPUT_DIR"

echo "Training complete!"