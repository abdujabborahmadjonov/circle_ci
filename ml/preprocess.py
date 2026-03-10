#!/usr/bin/env python3
"""
Stage 1: Data Preprocessing
============================
Loads a local Cats vs Dogs dataset, resizes images, normalizes pixel values,
and splits the data into train/validation/test sets.

This is the first stage in the ML pipeline. It prepares raw image data
into a format suitable for model training.

Usage:
    # Point to your local dataset folder:
    DATASET_PATH=/path/to/your/dataset python ml/preprocess.py

    # Or on Windows:
    set DATASET_PATH=C:\\Users\\you\\Downloads\\cats-and-dogs
    python ml/preprocess.py

Supported folder structures:
    Your dataset folder can be organized in any of these ways:

    Structure A (Kaggle style — training_set + test_set):
        dataset/
        ├── training_set/
        │   ├── cats/        (cat.1.jpg, cat.2.jpg, ...)
        │   └── dogs/        (dog.1.jpg, dog.2.jpg, ...)
        └── test_set/
            ├── cats/
            └── dogs/

    Structure B (TF style — train + validation):
        dataset/
        ├── train/
        │   ├── cats/
        │   └── dogs/
        └── validation/
            ├── cats/
            └── dogs/

    Structure C (Flat — just cats and dogs folders):
        dataset/
        ├── cats/    (cat.1.jpg, cat.2.jpg, ...)
        └── dogs/    (dog.1.jpg, dog.2.jpg, ...)

Environment Variables:
    DATASET_PATH — Path to your local dataset folder (REQUIRED)
    IMAGE_SIZE   — Target image dimension (default: 150)
    BATCH_SIZE   — Batch size for data generators (default: 32)
"""

import os
import sys
import json
import shutil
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
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 150))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.10

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "validation"
TEST_DIR = PROCESSED_DIR / "test"

METADATA_FILE = DATA_DIR / "preprocessing_metadata.json"


def create_directories():
    """Create the required directory structure for processed data."""
    for category in ["cats", "dogs"]:
        (TRAIN_DIR / category).mkdir(parents=True, exist_ok=True)
        (VAL_DIR / category).mkdir(parents=True, exist_ok=True)
        (TEST_DIR / category).mkdir(parents=True, exist_ok=True)
    logger.info("Directory structure created successfully.")


def detect_dataset_structure(dataset_path):
    """
    Auto-detect the folder structure of the user's dataset.

    Supports three common layouts:
        A) Kaggle-style: training_set/ + test_set/ with cats/ & dogs/ inside
        B) TF-style: train/ + validation/ with cats/ & dogs/ inside
        C) Flat: cats/ & dogs/ directly in the root folder

    Args:
        dataset_path: Path to the dataset root folder

    Returns:
        Dictionary mapping split names to their paths
    """
    p = Path(dataset_path)

    if not p.exists():
        logger.error(f"Dataset path does not exist: {p}")
        sys.exit(1)

    # Log what we find
    contents = [x.name for x in p.iterdir() if x.is_dir()]
    logger.info(f"Dataset folder contents: {contents}")

    # --- Structure A: Kaggle style (training_set + test_set) ---
    if (p / "training_set").exists():
        logger.info("Detected Structure A: Kaggle style (training_set + test_set)")
        splits = {"train": p / "training_set"}
        if (p / "test_set").exists():
            splits["test"] = p / "test_set"
        return splits

    # --- Structure B: TF style (train + validation) ---
    if (p / "train").exists():
        logger.info("Detected Structure B: TF style (train + validation)")
        splits = {"train": p / "train"}
        if (p / "validation").exists():
            splits["test"] = p / "validation"
        return splits

    # --- Structure C: Flat (cats/ and dogs/ directly) ---
    if (p / "cats").exists() or (p / "dogs").exists():
        logger.info("Detected Structure C: Flat (cats + dogs in root)")
        return {"all": p}

    # --- Nothing recognized ---
    logger.error(f"Could not detect dataset structure in: {p}")
    logger.error(f"Found directories: {contents}")
    logger.error("Expected one of:")
    logger.error("  - training_set/cats/ and training_set/dogs/")
    logger.error("  - train/cats/ and train/dogs/")
    logger.error("  - cats/ and dogs/")
    sys.exit(1)


def find_images(folder):
    """Find all image files in a folder (jpg, jpeg, png)."""
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    images = []
    for ext in extensions:
        images.extend(folder.glob(ext))
    return sorted(images)


def load_dataset():
    """
    Load the dataset from the path specified by DATASET_PATH.

    Returns:
        dataset_path: Path object to the dataset
        splits: Dictionary of detected splits

    Raises:
        SystemExit if DATASET_PATH is not set or path doesn't exist
    """
    dataset_path = os.environ.get("DATASET_PATH", "")

    if not dataset_path:
        logger.error("")
        logger.error("=" * 60)
        logger.error("  DATASET_PATH is not set!")
        logger.error("=" * 60)
        logger.error("")
        logger.error("  Please set DATASET_PATH to your local dataset folder.")
        logger.error("")
        logger.error("  Examples:")
        logger.error("    Linux/Mac:")
        logger.error("      DATASET_PATH=/home/you/Downloads/cats-and-dogs python ml/preprocess.py")
        logger.error("")
        logger.error("    Windows (PowerShell):")
        logger.error('      $env:DATASET_PATH="C:\\Users\\you\\Downloads\\cats-and-dogs"')
        logger.error("      python ml/preprocess.py")
        logger.error("")
        logger.error("    Windows (CMD):")
        logger.error("      set DATASET_PATH=C:\\Users\\you\\Downloads\\cats-and-dogs")
        logger.error("      python ml/preprocess.py")
        logger.error("")
        logger.error("  Your dataset folder should contain cats/ and dogs/ subfolders.")
        logger.error("=" * 60)
        sys.exit(1)

    dataset_path = Path(dataset_path).resolve()
    logger.info(f"Dataset path: {dataset_path}")

    splits = detect_dataset_structure(dataset_path)
    return dataset_path, splits


def preprocess_images(splits):
    """
    Preprocess images: resize, normalize, and split into train/val/test sets.

    Handles three scenarios based on detected structure:
        - If "train" + "test" splits exist: use train for training (split off val),
          use test for testing
        - If only "all" exists: split everything into train/val/test (75/15/10)

    Args:
        splits: Dictionary of split names to paths from detect_dataset_structure()

    Returns:
        Dictionary of preprocessing statistics
    """
    from PIL import Image

    create_directories()

    stats = {"total_images": 0, "train": 0, "validation": 0, "test": 0, "errors": 0}

    if "all" in splits:
        # --- Flat structure: split everything ourselves ---
        logger.info("Splitting flat dataset into train/val/test (75%/15%/10%)...")

        for category in ["cats", "dogs"]:
            category_path = splits["all"] / category
            if not category_path.exists():
                logger.warning(f"Category folder not found: {category_path}")
                continue

            image_files = find_images(category_path)
            np.random.shuffle(image_files)
            n = len(image_files)
            logger.info(f"Found {n} images in {category}/")

            n_train = int(n * 0.75)
            n_val = int(n * 0.15)

            for i, img_file in enumerate(image_files):
                try:
                    img = Image.open(img_file).convert("RGB")
                    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

                    if i < n_train:
                        img.save(TRAIN_DIR / category / img_file.name)
                        stats["train"] += 1
                    elif i < n_train + n_val:
                        img.save(VAL_DIR / category / img_file.name)
                        stats["validation"] += 1
                    else:
                        img.save(TEST_DIR / category / img_file.name)
                        stats["test"] += 1

                    stats["total_images"] += 1
                except Exception as e:
                    logger.error(f"Error processing {img_file}: {e}")
                    stats["errors"] += 1

    else:
        # --- Split structure: train + test ---

        # Process training data (split into train + validation)
        if "train" in splits:
            train_path = splits["train"]
            for category in ["cats", "dogs"]:
                category_path = train_path / category
                if not category_path.exists():
                    logger.warning(f"Category folder not found: {category_path}")
                    continue

                image_files = find_images(category_path)
                np.random.shuffle(image_files)
                n = len(image_files)
                n_train = int(n * 0.85)  # 85% train, 15% validation
                logger.info(f"Found {n} training images in {category}/ ({n_train} train, {n - n_train} val)")

                for i, img_file in enumerate(image_files):
                    try:
                        img = Image.open(img_file).convert("RGB")
                        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

                        if i < n_train:
                            img.save(TRAIN_DIR / category / img_file.name)
                            stats["train"] += 1
                        else:
                            img.save(VAL_DIR / category / img_file.name)
                            stats["validation"] += 1

                        stats["total_images"] += 1
                    except Exception as e:
                        logger.error(f"Error processing {img_file}: {e}")
                        stats["errors"] += 1

        # Process test data
        if "test" in splits:
            test_path = splits["test"]
            for category in ["cats", "dogs"]:
                category_path = test_path / category
                if not category_path.exists():
                    logger.warning(f"Category folder not found: {category_path}")
                    continue

                image_files = find_images(category_path)
                logger.info(f"Found {len(image_files)} test images in {category}/")

                for img_file in image_files:
                    try:
                        img = Image.open(img_file).convert("RGB")
                        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
                        img.save(TEST_DIR / category / img_file.name)
                        stats["test"] += 1
                        stats["total_images"] += 1
                    except Exception as e:
                        logger.error(f"Error processing {img_file}: {e}")
                        stats["errors"] += 1

    return stats


def save_as_numpy_arrays():
    """
    Convert processed images into numpy arrays for efficient model training.

    Saves the arrays as .npz files which load much faster than reading
    individual image files during training.
    """
    from PIL import Image

    arrays = {}

    for split_name, split_dir in [("train", TRAIN_DIR), ("val", VAL_DIR), ("test", TEST_DIR)]:
        images = []
        labels = []

        for label, category in enumerate(["cats", "dogs"]):
            category_dir = split_dir / category
            if not category_dir.exists():
                continue

            for img_file in sorted(find_images(category_dir)):
                img = Image.open(img_file).convert("RGB")
                img_array = np.array(img).astype("float32") / 255.0  # Normalize to [0, 1]
                images.append(img_array)
                labels.append(label)

        if images:
            arrays[f"X_{split_name}"] = np.array(images)
            arrays[f"y_{split_name}"] = np.array(labels)
            logger.info(f"{split_name}: {len(images)} images, shape={arrays[f'X_{split_name}'].shape}")

    # Save all arrays in a single compressed file
    output_file = PROCESSED_DIR / "dataset.npz"
    np.savez_compressed(str(output_file), **arrays)
    logger.info(f"Saved processed dataset to {output_file}")

    return output_file


def save_metadata(stats, dataset_path):
    """Save preprocessing metadata for pipeline tracking and auditing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset_path": str(dataset_path),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "test_split": TEST_SPLIT,
        "stats": stats,
        "output_dir": str(PROCESSED_DIR),
    }

    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata saved to {METADATA_FILE}")


def main():
    """
    Main preprocessing pipeline entry point.

    Orchestrates the full preprocessing workflow:
        1. Load dataset from DATASET_PATH
        2. Auto-detect folder structure
        3. Preprocess and split images
        4. Convert to numpy arrays
        5. Save metadata
    """
    logger.info("=" * 60)
    logger.info("STAGE 1: DATA PREPROCESSING")
    logger.info("=" * 60)

    # Step 1: Load dataset
    dataset_path, splits = load_dataset()

    # Step 2: Preprocess images
    stats = preprocess_images(splits)
    logger.info(f"Preprocessing stats: {json.dumps(stats, indent=2)}")

    # Step 3: Convert to numpy arrays
    save_as_numpy_arrays()

    # Step 4: Save metadata
    save_metadata(stats, dataset_path)

    # Validate results
    if stats["total_images"] == 0:
        logger.error("No images were processed! Pipeline cannot continue.")
        sys.exit(1)

    if stats["train"] == 0:
        logger.error("No training images found! Check your dataset folder structure.")
        sys.exit(1)

    if stats["errors"] > stats["total_images"] * 0.1:
        logger.warning(f"High error rate: {stats['errors']} errors out of {stats['total_images']} images")

    logger.info("")
    logger.info(f"  Total images: {stats['total_images']}")
    logger.info(f"  Train:        {stats['train']}")
    logger.info(f"  Validation:   {stats['validation']}")
    logger.info(f"  Test:         {stats['test']}")
    logger.info("")
    logger.info("Stage 1 complete: Data preprocessing finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
