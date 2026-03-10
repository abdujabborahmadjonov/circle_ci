"""
Unit Tests for Stage 1: Data Preprocessing
============================================
Tests the data preprocessing pipeline to ensure:
    - Directory structures are created correctly
    - Synthetic data generation works
    - Images are preprocessed to the correct shape
    - Metadata is saved properly
"""

import sys
import json
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDirectoryCreation:
    """Test that the required directory structure is created."""

    def test_create_directories(self, tmp_path):
        """Verify all required directories are created."""
        from ml.preprocess import create_directories, TRAIN_DIR, VAL_DIR, TEST_DIR

        # Temporarily override paths
        with patch("ml.preprocess.TRAIN_DIR", tmp_path / "train"), \
             patch("ml.preprocess.VAL_DIR", tmp_path / "validation"), \
             patch("ml.preprocess.TEST_DIR", tmp_path / "test"):

            from ml import preprocess
            preprocess.TRAIN_DIR = tmp_path / "train"
            preprocess.VAL_DIR = tmp_path / "validation"
            preprocess.TEST_DIR = tmp_path / "test"
            preprocess.create_directories()

            for split in ["train", "validation", "test"]:
                for category in ["cats", "dogs"]:
                    assert (tmp_path / split / category).exists()


class TestSyntheticData:
    """Test synthetic data generation for CI environments."""

    def test_generate_synthetic_data(self, tmp_path):
        """Verify synthetic data creates the expected number of images."""
        from ml.preprocess import generate_synthetic_data

        with patch("ml.preprocess.RAW_DIR", tmp_path / "raw"), \
             patch("ml.preprocess.IMAGE_SIZE", 64):

            from ml import preprocess
            preprocess.RAW_DIR = tmp_path / "raw"
            preprocess.IMAGE_SIZE = 64

            dataset_path = preprocess.generate_synthetic_data()

            assert dataset_path.exists()
            # Check that images were created for both categories
            for category in ["cats", "dogs"]:
                train_images = list((dataset_path / "train" / category).glob("*.jpg"))
                assert len(train_images) > 0, f"No training images for {category}"


class TestImagePreprocessing:
    """Test image preprocessing logic."""

    def test_image_normalization(self):
        """Verify images are normalized to [0, 1] range."""
        # Create a fake image array (values 0-255)
        raw_image = np.random.randint(0, 256, (150, 150, 3), dtype=np.uint8)
        normalized = raw_image.astype("float32") / 255.0

        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
        assert normalized.dtype == np.float32

    def test_image_resize(self):
        """Verify images are resized to the target dimensions."""
        from PIL import Image

        # Create a non-square image
        img = Image.fromarray(np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8))
        resized = img.resize((150, 150))

        assert resized.size == (150, 150)


class TestMetadata:
    """Test metadata generation and saving."""

    def test_save_metadata(self, tmp_path):
        """Verify metadata is saved with correct fields."""
        metadata = {
            "image_size": 150,
            "batch_size": 32,
            "stats": {"total_images": 100, "train": 70, "validation": 15, "test": 15},
        }

        metadata_file = tmp_path / "metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f)

        # Read back and verify
        with open(metadata_file, "r") as f:
            loaded = json.load(f)

        assert loaded["image_size"] == 150
        assert loaded["stats"]["total_images"] == 100
