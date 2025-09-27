#!/bin/bash

# DeepScalper Training Script
# This script runs the training pipeline for DeepScalper Treasury futures trading

set -e  # Exit on any error

# Configuration
CONFIG_FILE="config.yaml"
LOG_DIR="logs"
CHECKPOINT_DIR="checkpoints"

# Create directories if they don't exist
mkdir -p $LOG_DIR
mkdir -p $CHECKPOINT_DIR

# Set up logging
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/training_$TIMESTAMP.log"

echo "Starting DeepScalper training..."
echo "Config: $CONFIG_FILE"
echo "Log file: $LOG_FILE"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo ""

# Run training
python -m src.train \
    --config $CONFIG_FILE \
    2>&1 | tee $LOG_FILE

echo ""
echo "Training completed!"
echo "Logs saved to: $LOG_FILE"
echo "Checkpoints saved to: $CHECKPOINT_DIR"
echo ""

# Check if training was successful
if [ $? -eq 0 ]; then
    echo "✅ Training completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Check the logs for any warnings or errors"
    echo "2. Run evaluation: ./scripts/run_eval.sh"
    echo "3. Analyze results in the notebooks/"
else
    echo "❌ Training failed!"
    echo "Check the log file for details: $LOG_FILE"
    exit 1
fi
