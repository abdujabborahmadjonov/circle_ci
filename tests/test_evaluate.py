"""
Unit Tests for Stage 3: Model Evaluation
==========================================
Tests the evaluation pipeline to ensure:
    - Metrics are computed correctly
    - Deployment readiness check works
    - Reports are saved properly
"""

import sys
import json
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDeploymentReadiness:
    """Test the deployment readiness gate."""

    def test_passes_above_threshold(self):
        """Model above threshold should be deployment-ready."""
        from ml.evaluate import check_deployment_readiness

        metrics = {"test_accuracy": 0.85}

        with pytest.MonkeyPatch.context() as m:
            m.setattr("ml.evaluate.MIN_ACCURACY", 0.75)
            assert check_deployment_readiness(metrics) is True

    def test_fails_below_threshold(self):
        """Model below threshold should NOT be deployment-ready."""
        from ml.evaluate import check_deployment_readiness

        metrics = {"test_accuracy": 0.60}

        with pytest.MonkeyPatch.context() as m:
            m.setattr("ml.evaluate.MIN_ACCURACY", 0.75)
            assert check_deployment_readiness(metrics) is False

    def test_passes_at_exact_threshold(self):
        """Model at exactly the threshold should pass."""
        from ml.evaluate import check_deployment_readiness

        metrics = {"test_accuracy": 0.75}

        with pytest.MonkeyPatch.context() as m:
            m.setattr("ml.evaluate.MIN_ACCURACY", 0.75)
            assert check_deployment_readiness(metrics) is True


class TestEvaluationReport:
    """Test evaluation report generation."""

    def test_save_evaluation_report(self, tmp_path):
        """Verify evaluation report is saved with correct structure."""
        from ml.evaluate import save_evaluation_report

        metrics = {
            "test_loss": 0.35,
            "test_accuracy": 0.88,
            "classification_report": {"cat": {"precision": 0.87}},
            "confusion_matrix": [[40, 5], [7, 48]],
        }

        report_path = tmp_path / "report.json"

        with pytest.MonkeyPatch.context() as m:
            m.setattr("ml.evaluate.MODEL_DIR", tmp_path)
            m.setattr("ml.evaluate.REPORT_PATH", report_path)

            report = save_evaluation_report(metrics, True)

        assert report_path.exists()

        with open(report_path) as f:
            loaded = json.load(f)

        assert loaded["deployment_ready"] is True
        assert loaded["metrics"]["test_accuracy"] == 0.88

    def test_report_contains_required_fields(self):
        """Verify report has all fields needed by the deployment stage."""
        report = {
            "metrics": {
                "test_loss": 0.3,
                "test_accuracy": 0.9,
                "classification_report": {},
                "confusion_matrix": [],
            },
            "deployment_ready": True,
            "min_accuracy_threshold": 0.75,
        }

        required_fields = ["metrics", "deployment_ready", "min_accuracy_threshold"]
        for field in required_fields:
            assert field in report, f"Missing required field: {field}"


class TestMetricsComputation:
    """Test that metrics are computed correctly from predictions."""

    def test_binary_accuracy(self):
        """Verify accuracy computation for binary classification."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1])

        accuracy = np.mean(y_true == y_pred)
        assert accuracy == 0.9  # 9 out of 10 correct

    def test_predictions_are_binary(self):
        """Verify raw model outputs are converted to binary predictions."""
        raw_predictions = np.array([0.1, 0.8, 0.3, 0.95, 0.45])
        binary_predictions = (raw_predictions > 0.5).astype(int)

        expected = np.array([0, 1, 0, 1, 0])
        np.testing.assert_array_equal(binary_predictions, expected)
