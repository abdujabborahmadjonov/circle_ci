#!/usr/bin/env python3
"""
Stage 2: Model Training
========================
Builds and trains a Convolutional Neural Network (CNN) for binary image
classification (Cat vs Dog) using TensorFlow/Keras.

The model architecture uses three convolutional blocks followed by dense
layers with dropout for regularization. Training includes early stopping
and model checkpointing to save the best weights.

Usage:
    python ml/train.py

Environment Variables:
    EPOCHS          — Number of training epochs (default: 10)
    BATCH_SIZE      — Training batch size (default: 32)
    IMAGE_SIZE      — Input image dimension (default: 150)
    LEARNING_RATE   — Optimizer learning rate (default: 0.001)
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
EPOCHS = int(os.environ.get("EPOCHS", 20))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 150))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", 0.001))

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "best_model.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"


def load_data():
    """
    Load the preprocessed dataset from numpy arrays.

    Returns:
        Tuple of (X_train, y_train, X_val, y_val) numpy arrays.
        Images are already normalized to [0, 1].

    Raises:
        FileNotFoundError: If the preprocessed dataset is not found
        (Stage 1 must run first).
    """
    dataset_file = DATA_DIR / "dataset.npz"

    if not dataset_file.exists():
        logger.error(f"Dataset not found at {dataset_file}. Run Stage 1 (preprocess.py) first.")
        sys.exit(1)

    data = np.load(str(dataset_file))

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    logger.info(f"Training data:   {X_train.shape[0]} samples, shape={X_train.shape}")
    logger.info(f"Validation data: {X_val.shape[0]} samples, shape={X_val.shape}")

    return X_train, y_train, X_val, y_val


def build_model():
    """
    Build the model using Transfer Learning with MobileNetV2.

    Transfer learning uses a model pre-trained on ImageNet (1.4M images,
    1000 classes) as a feature extractor. We freeze the pre-trained layers
    and add a custom classification head for cat vs dog.

    This approach is much more effective than training from scratch,
    especially with smaller datasets, because the base model already
    understands edges, textures, shapes, and objects.

    Architecture:
        - Base: MobileNetV2 (pre-trained on ImageNet, frozen)
        - GlobalAveragePooling2D (reduces spatial dimensions)
        - Dense(256) + Dropout(0.5)
        - Dense(1, sigmoid) for binary classification

    Returns:
        Compiled Keras model
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    # Load MobileNetV2 pre-trained on ImageNet, without the top classification layer
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,          # Remove the ImageNet classification head
        weights="imagenet",         # Use pre-trained weights
    )

    # Freeze the base model — we don't want to update these weights
    base_model.trainable = False

    logger.info(f"Base model: MobileNetV2 with {len(base_model.layers)} layers (frozen)")

    # Build the full model
    model = keras.Sequential(
        [
            # --- Input Layer ---
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
            # --- Pre-trained Feature Extractor ---
            base_model,
            # --- Custom Classification Head ---
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),  # Binary: cat (0) or dog (1)
        ]
    )

    # Compile with Adam optimizer and binary crossentropy loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.summary(print_fn=logger.info)
    return model


def create_data_augmentation():
    """
    Create a data augmentation pipeline to improve model generalization.

    Applies random transformations to training images:
        - Horizontal flip (dogs/cats can face either direction)
        - Small rotation (up to 20 degrees)
        - Small zoom (up to 20%)
        - Width/height shift (up to 20%)

    Returns:
        Keras ImageDataGenerator for training augmentation
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.1,
        fill_mode="nearest",
    )

    return train_datagen


def train_model(model, X_train, y_train, X_val, y_val):
    """
    Train the model with callbacks for early stopping and checkpointing.

    Callbacks:
        - ModelCheckpoint: Saves the model with the best validation accuracy
        - EarlyStopping: Stops training if validation loss doesn't improve
          for 5 consecutive epochs
        - ReduceLROnPlateau: Reduces learning rate when validation loss plateaus

    Args:
        model: Compiled Keras model
        X_train, y_train: Training data and labels
        X_val, y_val: Validation data and labels

    Returns:
        Training history object
    """
    from tensorflow import keras

    # Create checkpoint directory
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        # Save the best model based on validation accuracy
        keras.callbacks.ModelCheckpoint(
            str(CHECKPOINT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        # Stop training if no improvement for 5 epochs
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # Reduce learning rate when loss plateaus
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # Create augmented data generator
    datagen = create_data_augmentation()

    logger.info(f"Starting training: {EPOCHS} epochs, batch_size={BATCH_SIZE}")
    logger.info(f"Learning rate: {LEARNING_RATE}")

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    return history


def save_training_history(history):
    """
    Save training history metrics to JSON for later analysis.

    Saves loss and accuracy for both training and validation sets
    across all epochs. This data can be used by the evaluation stage
    to generate training curves and reports.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    history_dict = {
        "loss": [float(x) for x in history.history["loss"]],
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_loss": [float(x) for x in history.history["val_loss"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        "epochs_completed": len(history.history["loss"]),
        "config": {
            "epochs_requested": EPOCHS,
            "batch_size": BATCH_SIZE,
            "image_size": IMAGE_SIZE,
            "learning_rate": LEARNING_RATE,
        },
    }

    with open(HISTORY_PATH, "w") as f:
        json.dump(history_dict, f, indent=2)

    logger.info(f"Training history saved to {HISTORY_PATH}")
    return history_dict


def main():
    """
    Main training pipeline entry point.

    Orchestrates the full training workflow:
        1. Load preprocessed data
        2. Build the CNN model
        3. Train with augmentation and callbacks
        4. Save training history and best checkpoint
    """
    logger.info("=" * 60)
    logger.info("STAGE 2: MODEL TRAINING")
    logger.info("=" * 60)

    # Step 1: Load data
    X_train, y_train, X_val, y_val = load_data()

    # Step 2: Build model
    model = build_model()

    # Step 3: Train model
    history = train_model(model, X_train, y_train, X_val, y_val)

    # Step 4: Save training history
    history_dict = save_training_history(history)

    # Report results
    final_train_acc = history_dict["accuracy"][-1]
    final_val_acc = history_dict["val_accuracy"][-1]
    best_val_acc = max(history_dict["val_accuracy"])

    logger.info(f"Final training accuracy:    {final_train_acc:.4f}")
    logger.info(f"Final validation accuracy:  {final_val_acc:.4f}")
    logger.info(f"Best validation accuracy:   {best_val_acc:.4f}")
    logger.info(f"Epochs completed:           {history_dict['epochs_completed']}/{EPOCHS}")
    logger.info(f"Best model saved to:        {CHECKPOINT_PATH}")

    logger.info("Stage 2 complete: Model training finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
