#!/bin/bash

# DeepScalper Evaluation Script
# This script runs the evaluation pipeline for DeepScalper Treasury futures trading

set -e  # Exit on any error

# Configuration
CONFIG_FILE="config.yaml"
CHECKPOINT_FILE="checkpoints/best_model.pt"
OUTPUT_FILE="evaluation_results.json"
PLOT_FLAG=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT_FILE="$2"
            shift 2
            ;;
        --output)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        --plot)
            PLOT_FLAG="--plot"
            shift
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH    Path to model checkpoint (default: checkpoints/best_model.pt)"
            echo "  --output PATH        Output file for results (default: evaluation_results.json)"
            echo "  --plot               Generate performance plots"
            echo "  --config PATH        Configuration file (default: config.yaml)"
            echo "  -h, --help           Show this help message"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Check if checkpoint file exists
if [ ! -f "$CHECKPOINT_FILE" ]; then
    echo "❌ Checkpoint file not found: $CHECKPOINT_FILE"
    echo "Please train a model first or specify the correct checkpoint path"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Configuration file not found: $CONFIG_FILE"
    echo "Please create a config.yaml file"
    exit 1
fi

echo "Starting DeepScalper evaluation..."
echo "Config: $CONFIG_FILE"
echo "Checkpoint: $CHECKPOINT_FILE"
echo "Output: $OUTPUT_FILE"
echo ""

# Run evaluation
python -m src.evaluate \
    --config $CONFIG_FILE \
    --checkpoint $CHECKPOINT_FILE \
    --output $OUTPUT_FILE \
    $PLOT_FLAG

echo ""
echo "Evaluation completed!"
echo "Results saved to: $OUTPUT_FILE"
echo ""

# Check if evaluation was successful
if [ $? -eq 0 ]; then
    echo "✅ Evaluation completed successfully!"
    echo ""
    echo "Results:"
    echo "- Performance report: $OUTPUT_FILE"
    if [ "$PLOT_FLAG" = "--plot" ]; then
        echo "- Performance plots: performance_comparison.png, equity_curves.png"
    fi
    echo ""
    echo "Next steps:"
    echo "1. Review the performance metrics in $OUTPUT_FILE"
    echo "2. Check the generated plots (if --plot was used)"
    echo "3. Run additional analysis in the notebooks/"
else
    echo "❌ Evaluation failed!"
    echo "Check the output for details"
    exit 1
fi
