#!/bin/bash
# =============================================================================
# TensorFlow Serving Setup Script
# =============================================================================
# Configures and starts a TensorFlow Serving container to serve the
# trained model via a REST API.
#
# Prerequisites:
#   - Docker installed and running
#   - Trained and exported model in models/serving/
#
# Usage:
#   bash tools/setup_serving.sh          # Start serving
#   bash tools/setup_serving.sh --stop   # Stop serving
#   bash tools/setup_serving.sh --test   # Test the endpoint
#
# API Endpoints (after starting):
#   - REST: http://localhost:8501/v1/models/image_classifier
#   - Predict: POST http://localhost:8501/v1/models/image_classifier:predict
# =============================================================================

set -e

CONTAINER_NAME="tf-serving-image-classifier"
MODEL_BASE_PATH="$(pwd)/models/serving/image_classifier"
REST_PORT=8501
GRPC_PORT=8500

case "${1:-start}" in
    start|--start)
        echo "============================================="
        echo "  Starting TensorFlow Serving"
        echo "============================================="

        # Check if model exists
        if [ ! -d "$MODEL_BASE_PATH" ]; then
            echo "ERROR: Exported model not found at $MODEL_BASE_PATH"
            echo "       Run the full pipeline first: bash tools/run_local.sh"
            exit 1
        fi

        # Check Docker
        if ! command -v docker &> /dev/null; then
            echo "ERROR: Docker is required but not installed."
            exit 1
        fi

        # Stop existing container if running
        docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

        # Start TF Serving
        echo "Starting container: $CONTAINER_NAME"
        docker run -d \
            --name "$CONTAINER_NAME" \
            -p ${REST_PORT}:8501 \
            -p ${GRPC_PORT}:8500 \
            --mount type=bind,source="$MODEL_BASE_PATH",target=/models/image_classifier \
            -e MODEL_NAME=image_classifier \
            -t tensorflow/serving

        echo ""
        echo "TensorFlow Serving is starting..."
        echo "  REST API: http://localhost:${REST_PORT}/v1/models/image_classifier"
        echo "  gRPC:     localhost:${GRPC_PORT}"
        echo ""
        echo "Wait a few seconds for the server to initialize."
        echo "Test with: bash tools/setup_serving.sh --test"
        ;;

    stop|--stop)
        echo "Stopping TensorFlow Serving..."
        docker rm -f "$CONTAINER_NAME" 2>/dev/null
        echo "Container stopped."
        ;;

    test|--test)
        echo "Testing TensorFlow Serving endpoint..."

        # Check model status
        STATUS=$(curl -s http://localhost:${REST_PORT}/v1/models/image_classifier)
        echo "Model status: $STATUS"

        # Send a test prediction with a dummy image
        echo ""
        echo "Sending test prediction..."
        python3 -c "
import numpy as np
import json
import requests

# Create a dummy test image (150x150x3)
test_image = np.random.rand(1, 150, 150, 3).tolist()

payload = json.dumps({'instances': test_image})
response = requests.post(
    'http://localhost:${REST_PORT}/v1/models/image_classifier:predict',
    data=payload,
    headers={'Content-Type': 'application/json'}
)

print(f'Status: {response.status_code}')
result = response.json()
prediction = result['predictions'][0][0]
label = 'dog' if prediction > 0.5 else 'cat'
confidence = prediction if prediction > 0.5 else 1 - prediction
print(f'Prediction: {label} (confidence: {confidence:.2%})')
"
        ;;

    *)
        echo "Usage: bash tools/setup_serving.sh [--start|--stop|--test]"
        exit 1
        ;;
esac
