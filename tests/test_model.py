"""
Unit Tests for Stage 2: Model Architecture
============================================
Tests the CNN model to ensure:
    - Correct input/output shape
    - Expected number of layers
    - Proper compilation settings
    - Model can perform a forward pass
"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestModelArchitecture:
    """Test the CNN model architecture."""

    def test_model_builds_successfully(self):
        """Verify the model builds without errors."""
        from ml.train import build_model

        model = build_model()
        assert model is not None

    def test_model_input_shape(self):
        """Verify the model accepts the expected input shape."""
        from ml.train import build_model, IMAGE_SIZE

        model = build_model()
        expected_shape = (None, IMAGE_SIZE, IMAGE_SIZE, 3)
        assert model.input_shape == expected_shape

    def test_model_output_shape(self):
        """Verify the model outputs a single prediction value."""
        from ml.train import build_model

        model = build_model()
        # Output should be (batch_size, 1) for binary classification
        assert model.output_shape == (None, 1)

    def test_model_forward_pass(self):
        """Verify the model can process a batch of images."""
        from ml.train import build_model, IMAGE_SIZE

        model = build_model()

        # Create a dummy batch of 4 images
        dummy_input = np.random.rand(4, IMAGE_SIZE, IMAGE_SIZE, 3).astype("float32")
        predictions = model.predict(dummy_input, verbose=0)

        assert predictions.shape == (4, 1)
        # Sigmoid output should be between 0 and 1
        assert np.all(predictions >= 0.0)
        assert np.all(predictions <= 1.0)

    def test_model_has_pretrained_base(self):
        """Verify the model uses a pre-trained base (MobileNetV2)."""
        from ml.train import build_model

        model = build_model()
        # The model should have a MobileNetV2 layer inside
        layer_names = [l.name for l in model.layers]
        has_mobilenet = any("mobilenetv2" in name.lower() for name in layer_names)
        assert has_mobilenet, "Model should contain a MobileNetV2 base layer"

    def test_model_has_dropout(self):
        """Verify the model includes dropout for regularization."""
        from ml.train import build_model
        import tensorflow as tf

        model = build_model()
        dropout_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dropout)]
        assert len(dropout_layers) >= 1, "Model should have at least 1 Dropout layer"

    def test_model_uses_binary_crossentropy(self):
        """Verify the correct loss function for binary classification."""
        from ml.train import build_model

        model = build_model()
        assert "binary_crossentropy" in str(model.loss).lower()


class TestDataAugmentation:
    """Test the data augmentation pipeline."""

    def test_augmentation_creates_generator(self):
        """Verify data augmentation generator is created."""
        from ml.train import create_data_augmentation

        datagen = create_data_augmentation()
        assert datagen is not None

    def test_augmentation_produces_output(self):
        """Verify augmented images have the same shape as input."""
        from ml.train import create_data_augmentation

        datagen = create_data_augmentation()

        # Create a dummy image batch
        X = np.random.rand(4, 150, 150, 3).astype("float32")
        y = np.array([0, 1, 0, 1])

        # Get one augmented batch
        for X_aug, y_aug in datagen.flow(X, y, batch_size=4):
            assert X_aug.shape == X.shape
            assert len(y_aug) == len(y)
            break  # Only test one batch
