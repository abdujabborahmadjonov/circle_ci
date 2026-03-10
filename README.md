# CircleCI ML Pipeline — Image Classification

An automated Machine Learning pipeline for image classification using TensorFlow/Keras, orchestrated with CircleCI CI/CD.

## Overview

This project demonstrates how to automate an end-to-end ML workflow for image classification (Cat vs Dog) using CircleCI. The pipeline handles:

1. **Data Preprocessing** — Downloads, validates, and prepares image data
2. **Model Training** — Trains a Keras CNN model on the prepared data
3. **Model Evaluation** — Tests model accuracy and generates a report
4. **Model Serving** — Exports the model and starts a TensorFlow Serving server

## Project Structure

```
.
├── .circleci/
│   └── config.yml              # CircleCI pipeline configuration
├── ml/
│   ├── preprocess.py           # Stage 1: Data download & preprocessing
│   ├── train.py                # Stage 2: Model training
│   ├── evaluate.py             # Stage 3: Model evaluation & reporting
│   └── serve.py                # Stage 4: Model export & serving setup
├── tools/
│   ├── install_env.sh          # Environment setup script
│   ├── run_local.sh            # Run the full pipeline locally
│   └── setup_serving.sh        # Configure TensorFlow Serving
├── tests/
│   ├── test_preprocess.py      # Unit tests for preprocessing
│   ├── test_model.py           # Unit tests for model architecture
│   └── test_evaluate.py        # Unit tests for evaluation
├── models/                     # Trained model artifacts (generated)
├── data/                       # Dataset directory (generated)
├── requirements.txt            # Python dependencies
└── README.md
```

## Prerequisites

- Python 3.9+
- pip
- (Optional) A CircleCI account for CI/CD automation
- (Optional) Docker for TensorFlow Serving

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/circleci-image-classifier.git
cd circleci-image-classifier
```

### 2. Install Dependencies

```bash
source tools/install_env.sh
```

### 3. Run the Pipeline Locally

```bash
bash tools/run_local.sh
```

This will execute all four stages sequentially:
- Download & preprocess the Cats vs Dogs dataset
- Train the CNN model
- Evaluate performance and generate a report
- Export the model for serving

## Pipeline Stages

### Stage 1: Data Preprocessing (`ml/preprocess.py`)
Downloads the Cats vs Dogs subset from TensorFlow Datasets, resizes images to 150x150, normalizes pixel values, and splits into train/validation/test sets.

### Stage 2: Model Training (`ml/train.py`)
Builds a Convolutional Neural Network (CNN) with:
- 3 convolutional blocks (Conv2D + MaxPooling)
- Dense layers with dropout for regularization
- Binary crossentropy loss for cat/dog classification

Trains for a configurable number of epochs and saves the best model checkpoint.

### Stage 3: Model Evaluation (`ml/evaluate.py`)
Loads the trained model, evaluates it on the held-out test set, and generates:
- Accuracy and loss metrics
- A classification report (precision, recall, F1-score)
- A JSON report saved to `models/evaluation_report.json`

### Stage 4: Model Serving (`ml/serve.py`)
Exports the model in TensorFlow SavedModel format, ready for TensorFlow Serving or any inference server.

## CircleCI Integration

The `.circleci/config.yml` defines the automated pipeline:

- **preprocess-data** — Runs data preprocessing
- **train-model** — Trains the model (depends on preprocess-data)
- **evaluate-model** — Evaluates the model (depends on train-model)
- **deploy-model** — Exports/serves the model (depends on evaluate-model, only on `main` branch)

### Setting Up CircleCI

1. Push this repo to GitHub
2. Connect the repo to CircleCI
3. The pipeline will trigger on every push
4. Deployment only runs on the `main` branch

## Configuration

Key parameters can be set via environment variables:

| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | `10` | Number of training epochs |
| `BATCH_SIZE` | `32` | Training batch size |
| `IMAGE_SIZE` | `150` | Input image dimension (square) |
| `LEARNING_RATE` | `0.001` | Optimizer learning rate |
| `MIN_ACCURACY` | `0.75` | Minimum accuracy threshold for deployment |

## License

MIT
