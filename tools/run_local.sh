#!/bin/bash
# =============================================================================
# Local Pipeline Runner
# =============================================================================
# Runs the full ML pipeline locally, executing each stage sequentially.
# This mimics what CircleCI does in the cloud.
#
# Usage:
#   bash tools/run_local.sh --data /path/to/your/cats-dogs-dataset
#   bash tools/run_local.sh --data /path/to/dataset --stage 2
#
# Arguments:
#   --data  /path   — Path to your local cats & dogs dataset (REQUIRED for stage 1)
#   --stage N       — Start from a specific stage (default: 1)
#
# Stages:
#   1 — Data Preprocessing
#   2 — Model Training
#   3 — Model Evaluation
#   4 — Model Export & Serving
#
# Example:
#   bash tools/run_local.sh --data ~/Downloads/cats-and-dogs
#   bash tools/run_local.sh --data C:/Users/you/Downloads/dataset
# =============================================================================

set -e

# Parse arguments
START_STAGE=1
DATA_PATH=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --stage)
            START_STAGE="$2"
            shift 2
            ;;
        --data)
            DATA_PATH="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo ""
            echo "Usage: bash tools/run_local.sh --data /path/to/dataset [--stage N]"
            echo ""
            echo "Example:"
            echo "  bash tools/run_local.sh --data ~/Downloads/cats-and-dogs"
            exit 1
            ;;
    esac
done

# Validate dataset path for stage 1
if [ "$START_STAGE" -le 1 ]; then
    if [ -z "$DATA_PATH" ]; then
        echo "ERROR: --data is required for stage 1 (preprocessing)."
        echo ""
        echo "Usage: bash tools/run_local.sh --data /path/to/your/cats-dogs-dataset"
        echo ""
        echo "Your dataset folder should look like:"
        echo "  dataset/"
        echo "  ├── training_set/"
        echo "  │   ├── cats/   (cat.1.jpg, cat.2.jpg, ...)"
        echo "  │   └── dogs/   (dog.1.jpg, dog.2.jpg, ...)"
        echo "  └── test_set/"
        echo "      ├── cats/"
        echo "      └── dogs/"
        exit 1
    fi

    if [ ! -d "$DATA_PATH" ]; then
        echo "ERROR: Dataset path does not exist: $DATA_PATH"
        exit 1
    fi

    export DATASET_PATH="$DATA_PATH"
    echo "Dataset path: $DATASET_PATH"
fi

echo "============================================="
echo "  ML Pipeline — Local Runner"
echo "============================================="
echo "  Starting from stage: $START_STAGE"
echo "============================================="

# Activate virtual environment if available
if [ -d "venv" ]; then
    source venv/bin/activate
    echo "Virtual environment activated."
else
    echo "WARNING: No virtual environment found."
    echo "         Run 'source tools/install_env.sh' first."
fi

# Track timing
PIPELINE_START=$(date +%s)

# Stage 1: Preprocessing
if [ "$START_STAGE" -le 1 ]; then
    echo ""
    echo ">>>>> STAGE 1: Data Preprocessing <<<<<"
    STAGE_START=$(date +%s)
    python ml/preprocess.py
    STAGE_END=$(date +%s)
    echo "Stage 1 completed in $((STAGE_END - STAGE_START)) seconds."
fi

# Stage 2: Training
if [ "$START_STAGE" -le 2 ]; then
    echo ""
    echo ">>>>> STAGE 2: Model Training <<<<<"
    STAGE_START=$(date +%s)
    python ml/train.py
    STAGE_END=$(date +%s)
    echo "Stage 2 completed in $((STAGE_END - STAGE_START)) seconds."
fi

# Stage 3: Evaluation
if [ "$START_STAGE" -le 3 ]; then
    echo ""
    echo ">>>>> STAGE 3: Model Evaluation <<<<<"
    STAGE_START=$(date +%s)
    python ml/evaluate.py
    STAGE_END=$(date +%s)
    echo "Stage 3 completed in $((STAGE_END - STAGE_START)) seconds."
fi

# Stage 4: Export & Serving
if [ "$START_STAGE" -le 4 ]; then
    echo ""
    echo ">>>>> STAGE 4: Model Export & Serving <<<<<"
    STAGE_START=$(date +%s)
    python ml/serve.py
    STAGE_END=$(date +%s)
    echo "Stage 4 completed in $((STAGE_END - STAGE_START)) seconds."
fi

PIPELINE_END=$(date +%s)
TOTAL_TIME=$((PIPELINE_END - PIPELINE_START))

echo ""
echo "============================================="
echo "  Pipeline Complete!"
echo "============================================="
echo "  Total time: ${TOTAL_TIME} seconds"
echo ""
echo "  Artifacts:"
echo "    - Model checkpoint: models/checkpoints/best_model.keras"
echo "    - Training history: models/training_history.json"
echo "    - Evaluation report: models/evaluation_report.json"
echo "    - Exported model: models/serving/image_classifier/"
echo "    - Prediction script: models/predict.py"
echo "============================================="
