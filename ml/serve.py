#!/usr/bin/env python3
"""
Stage 4: Model Export & Serving
================================
Exports the trained model in TensorFlow SavedModel format and prepares
it for deployment via TensorFlow Serving or any compatible inference server.

This stage:
    1. Verifies the model passes evaluation thresholds
    2. Exports in SavedModel format (for TensorFlow Serving)
    3. Creates a simple prediction API wrapper
    4. Generates deployment metadata

Usage:
    python ml/serve.py

Environment Variables:
    MODEL_VERSION — Version tag for the exported model (default: 1)
"""

import os
import sys
import json
import logging
import numpy as np
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_VERSION = os.environ.get("MODEL_VERSION", "1")
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 150))

MODEL_DIR = Path("models")
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "best_model.keras"
REPORT_PATH = MODEL_DIR / "evaluation_report.json"
EXPORT_DIR = MODEL_DIR / "serving" / "image_classifier" / MODEL_VERSION
DEPLOY_METADATA_PATH = MODEL_DIR / "deployment_metadata.json"


def verify_evaluation_report():
    """
    Verify that the model passed evaluation before allowing deployment.

    Reads the evaluation report generated in Stage 3 and checks the
    deployment_ready flag. This acts as a safety gate to prevent deploying
    underperforming models.

    Returns:
        The evaluation report dictionary

    Raises:
        SystemExit: If the model is not deployment-ready
    """
    if not REPORT_PATH.exists():
        logger.error(f"Evaluation report not found at {REPORT_PATH}. Run Stage 3 first.")
        sys.exit(1)

    with open(REPORT_PATH, "r") as f:
        report = json.load(f)

    if not report.get("deployment_ready", False):
        logger.error("Model is NOT deployment-ready according to evaluation report.")
        logger.error("Aborting deployment.")
        sys.exit(1)

    logger.info(
        f"Evaluation check passed. Test accuracy: "
        f"{report['metrics']['test_accuracy']:.4f}"
    )
    return report


def export_saved_model():
    """
    Export the trained model in TensorFlow SavedModel format.

    The export creates two formats:
        1. .keras file — Keras native format for easy reloading
        2. SavedModel directory — for TensorFlow Serving (via model.export)

    The export follows the TF Serving directory convention:
        models/serving/image_classifier/<version>/

    Returns:
        Path to the exported model directory
    """
    import tensorflow as tf

    if not CHECKPOINT_PATH.exists():
        logger.error(f"Model checkpoint not found at {CHECKPOINT_PATH}.")
        sys.exit(1)

    # Load the best model
    model = tf.keras.models.load_model(str(CHECKPOINT_PATH))
    logger.info("Model loaded from checkpoint.")

    # Export in SavedModel format for TF Serving
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        # Newer Keras (3.x+): use model.export() for SavedModel format
        model.export(str(EXPORT_DIR))
        logger.info(f"Model exported via model.export() to {EXPORT_DIR}")
    except (AttributeError, TypeError):
        try:
            # Older TF/Keras: use tf.saved_model.save()
            tf.saved_model.save(model, str(EXPORT_DIR))
            logger.info(f"Model exported via tf.saved_model.save() to {EXPORT_DIR}")
        except Exception:
            # Fallback: save as .keras file
            keras_path = EXPORT_DIR / "model.keras"
            model.save(str(keras_path))
            logger.info(f"Model saved as Keras format to {keras_path}")

    # Also save a .keras copy for easy reloading
    keras_copy = MODEL_DIR / "exported_model.keras"
    model.save(str(keras_copy))
    logger.info(f"Keras model copy saved to {keras_copy}")

    logger.info(f"Model version: {MODEL_VERSION}")

    return EXPORT_DIR


def create_prediction_script():
    """
    Generate a standalone prediction script for easy inference.

    Creates a Python script that can load the exported model and make
    predictions on new images. This is useful for quick testing and
    integration into other systems.
    """
    predict_script = '''#!/usr/bin/env python3
"""
Prediction Script — Image Classifier
Loads the trained model and classifies images as cat or dog.

Usage:
    python predict.py <image_path>
"""

import sys
import numpy as np
from pathlib import Path

IMAGE_SIZE = {image_size}
MODEL_PATH = "{model_path}"
CLASS_NAMES = ["cat", "dog"]


def load_and_preprocess_image(image_path):
    """Load an image file and prepare it for prediction."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array


def predict(image_path):
    """Run prediction on a single image."""
    import tensorflow as tf

    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Preprocess
    img_array = load_and_preprocess_image(image_path)

    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]
    class_idx = int(prediction > 0.5)
    confidence = prediction if class_idx == 1 else 1 - prediction

    result = {{
        "class": CLASS_NAMES[class_idx],
        "confidence": float(confidence),
        "raw_score": float(prediction),
    }}

    print(f"Prediction: {{result['class']}} (confidence: {{result['confidence']:.2%}})")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    predict(sys.argv[1])
'''.format(
        image_size=IMAGE_SIZE,
        model_path=str(MODEL_DIR / "exported_model.keras"),
    )

    predict_path = MODEL_DIR / "predict.py"
    with open(predict_path, "w") as f:
        f.write(predict_script)

    logger.info(f"Prediction script created at {predict_path}")
    return predict_path


def generate_deployment_metadata(eval_report):
    """
    Generate deployment metadata for tracking and auditing.

    Records:
        - Model version and export path
        - Performance metrics at time of deployment
        - Configuration used for training
        - Timestamp and environment info
    """
    from datetime import datetime, timezone

    metadata = {
        "model_version": MODEL_VERSION,
        "export_path": str(EXPORT_DIR),
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "test_accuracy": eval_report["metrics"]["test_accuracy"],
        "test_loss": eval_report["metrics"]["test_loss"],
        "min_accuracy_threshold": eval_report["min_accuracy_threshold"],
        "image_size": IMAGE_SIZE,
        "serving_config": {
            "model_name": "image_classifier",
            "model_base_path": str(MODEL_DIR / "serving" / "image_classifier"),
            "model_version": MODEL_VERSION,
        },
        "tensorflow_serving_command": (
            f"docker run -p 8501:8501 "
            f"--mount type=bind,source=$(pwd)/{MODEL_DIR}/serving/image_classifier,"
            f"target=/models/image_classifier "
            f"-e MODEL_NAME=image_classifier "
            f"-t tensorflow/serving"
        ),
    }

    with open(DEPLOY_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Deployment metadata saved to {DEPLOY_METADATA_PATH}")
    return metadata


def main():
    """
    Main deployment pipeline entry point.

    Orchestrates the full deployment workflow:
        1. Verify model passed evaluation
        2. Export in SavedModel format
        3. Create prediction utilities
        4. Generate deployment metadata
    """
    logger.info("=" * 60)
    logger.info("STAGE 4: MODEL EXPORT & SERVING")
    logger.info("=" * 60)

    # Step 1: Verify evaluation results
    eval_report = verify_evaluation_report()

    # Step 2: Export model
    export_path = export_saved_model()

    # Step 3: Create prediction script
    create_prediction_script()

    # Step 4: Generate deployment metadata
    metadata = generate_deployment_metadata(eval_report)

    logger.info(f"\nModel exported successfully!")
    logger.info(f"  Version:  {MODEL_VERSION}")
    logger.info(f"  Path:     {export_path}")
    logger.info(f"  Accuracy: {metadata['test_accuracy']:.4f}")
    logger.info(f"\nTo serve with TF Serving:")
    logger.info(f"  {metadata['tensorflow_serving_command']}")

    logger.info("\nStage 4 complete: Model export and serving setup finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
