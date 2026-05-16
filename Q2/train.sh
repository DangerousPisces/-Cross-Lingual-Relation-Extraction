#!/bin/bash

set -e

# Use argument if provided, else default
OUTPUT_DIR=${1:-"./output"}

echo "Starting Generative RE training..."
echo "Using default paths and hyperparameters from train.py."
echo "Saving checkpoints and logs to: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

python train.py --output_dir "$OUTPUT_DIR"

echo "Training complete!"