#!/usr/bin/env python3
"""
Stage 3: Model Evaluation
==========================
Evaluates the trained model on the held-out test set and generates a
comprehensive performance report.

Produces:
    - Test accuracy and loss
    - Classification report (precision, recall, F1-score)
    - Confusion matrix
    - Training history plots
    - JSON report for pipeline decision-making

The evaluation report is used by the deployment stage to decide whether
the model meets the minimum accuracy threshold for production deployment.

Usage:
    python ml/evaluate.py

Environment Variables:
    MIN_ACCURACY — Minimum accuracy threshold for deployment (default: 0.75)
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
MIN_ACCURACY = float(os.environ.get("MIN_ACCURACY", 0.75))

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "best_model.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
REPORT_PATH = MODEL_DIR / "evaluation_report.json"
PLOTS_DIR = MODEL_DIR / "plots"


def load_test_data():
    """
    Load the test split from the preprocessed dataset.

    Returns:
        Tuple of (X_test, y_test) numpy arrays.

    Raises:
        SystemExit: If test data is not found in the dataset file.
    """
    dataset_file = DATA_DIR / "dataset.npz"

    if not dataset_file.exists():
        logger.error(f"Dataset not found at {dataset_file}.")
        sys.exit(1)

    data = np.load(str(dataset_file))

    if "X_test" not in data or "y_test" not in data:
        logger.error("Test split not found in dataset. Check preprocessing stage.")
        sys.exit(1)

    X_test = data["X_test"]
    y_test = data["y_test"]

    logger.info(f"Test data: {X_test.shape[0]} samples, shape={X_test.shape}")
    return X_test, y_test


def load_model():
    """
    Load the best model checkpoint saved during training.

    Returns:
        Loaded Keras model ready for inference.
    """
    import tensorflow as tf

    if not CHECKPOINT_PATH.exists():
        logger.error(f"Model checkpoint not found at {CHECKPOINT_PATH}. Run Stage 2 first.")
        sys.exit(1)

    model = tf.keras.models.load_model(str(CHECKPOINT_PATH))
    logger.info(f"Model loaded from {CHECKPOINT_PATH}")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Run evaluation on the test set and compute metrics.

    Computes:
        - Overall accuracy and loss
        - Per-class precision, recall, and F1-score
        - Confusion matrix

    Args:
        model: Trained Keras model
        X_test: Test images (normalized)
        y_test: True labels

    Returns:
        Dictionary containing all evaluation metrics
    """
    from sklearn.metrics import classification_report, confusion_matrix

    # Get model predictions
    logger.info("Running predictions on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    # Get predicted classes
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()

    # Classification report
    class_names = ["cat", "dog"]
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    report_text = classification_report(y_test, y_pred, target_names=class_names)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"\nTest Loss:     {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    logger.info(f"\nClassification Report:\n{report_text}")
    logger.info(f"\nConfusion Matrix:\n{cm}")

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "predictions": {
            "total_samples": len(y_test),
            "correct": int(np.sum(y_pred == y_test)),
            "incorrect": int(np.sum(y_pred != y_test)),
        },
    }

    return metrics


def generate_training_plots():
    """
    Generate training history plots (accuracy and loss curves).

    Creates two plots:
        1. Training vs Validation Accuracy over epochs
        2. Training vs Validation Loss over epochs

    These plots help diagnose overfitting/underfitting.
    """
    import matplotlib

    matplotlib.use("Agg")  # Non-interactive backend for CI
    import matplotlib.pyplot as plt

    if not HISTORY_PATH.exists():
        logger.warning("Training history not found. Skipping plot generation.")
        return

    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["accuracy"]) + 1)

    # --- Accuracy Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["accuracy"], "b-", label="Training Accuracy")
    ax1.plot(epochs, history["val_accuracy"], "r-", label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Loss Plot ---
    ax2.plot(epochs, history["loss"], "b-", label="Training Loss")
    ax2.plot(epochs, history["val_loss"], "r-", label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "training_curves.png"
    plt.savefig(str(plot_path), dpi=150)
    plt.close()

    logger.info(f"Training plots saved to {plot_path}")


def check_deployment_readiness(metrics):
    """
    Determine if the model meets the minimum accuracy threshold for deployment.

    This is a gate in the pipeline: if the model doesn't meet the threshold,
    the deployment stage should not proceed.

    Args:
        metrics: Dictionary of evaluation metrics

    Returns:
        Boolean indicating whether the model is ready for deployment
    """
    accuracy = metrics["test_accuracy"]
    is_ready = accuracy >= MIN_ACCURACY

    if is_ready:
        logger.info(
            f"DEPLOYMENT CHECK PASSED: Accuracy {accuracy:.4f} >= threshold {MIN_ACCURACY}"
        )
    else:
        logger.warning(
            f"DEPLOYMENT CHECK FAILED: Accuracy {accuracy:.4f} < threshold {MIN_ACCURACY}"
        )
        logger.warning("Model does not meet minimum accuracy requirements for deployment.")

    return is_ready


def save_evaluation_report(metrics, is_deployment_ready):
    """
    Save the complete evaluation report as JSON.

    This report is consumed by the deployment stage and can also
    be stored as a CI/CD artifact for auditing.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "metrics": metrics,
        "deployment_ready": is_deployment_ready,
        "min_accuracy_threshold": MIN_ACCURACY,
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Evaluation report saved to {REPORT_PATH}")
    return report


def main():
    """
    Main evaluation pipeline entry point.

    Orchestrates the full evaluation workflow:
        1. Load test data and trained model
        2. Run evaluation and compute metrics
        3. Generate training history plots
        4. Check deployment readiness
        5. Save comprehensive report
    """
    logger.info("=" * 60)
    logger.info("STAGE 3: MODEL EVALUATION")
    logger.info("=" * 60)

    # Step 1: Load data and model
    X_test, y_test = load_test_data()
    model = load_model()

    # Step 2: Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # Step 3: Generate plots
    generate_training_plots()

    # Step 4: Check deployment readiness
    is_ready = check_deployment_readiness(metrics)

    # Step 5: Save report
    save_evaluation_report(metrics, is_ready)

    # Exit with error if model doesn't meet threshold
    if not is_ready:
        logger.error("Pipeline halted: Model does not meet deployment criteria.")
        sys.exit(1)

    logger.info("Stage 3 complete: Model evaluation finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
