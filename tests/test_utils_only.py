import numpy as np
import pytest
from src.utils import accuracy, precision_recall_f1, confusion_matrix


class TestUtils:
    """Test cases for utility functions."""

    def test_accuracy(self):
        """Test accuracy calculation."""
        y_pred = np.array([1, 0, 1, 0])
        y_true = np.array([1, 0, 0, 1])

        acc = accuracy(y_pred, y_true)
        expected = 0.5  # 2 correct out of 4

        assert abs(acc - expected) < 1e-6

    def test_confusion_matrix(self):
        """Test confusion matrix calculation."""
        y_pred = np.array([1, 1, 0, 0])
        y_true = np.array([1, 0, 1, 0])

        cm = confusion_matrix(y_pred, y_true)

        # Expected: [[TN, FP], [FN, TP]]
        expected = np.array([[1, 1], [1, 1]])

        np.testing.assert_array_equal(cm, expected)

    def test_precision_recall_f1_with_edge_cases(self):
        """Test precision, recall, and F1 with edge cases."""
        # Normal case
        y_pred = np.array([1, 1, 0, 0])
        y_true = np.array([1, 0, 1, 0])

        precision, recall, f1 = precision_recall_f1(y_pred, y_true)

        # TP=1, FP=1, FN=1, TN=1
        expected_precision = 1.0 / 2.0  # TP / (TP + FP)
        expected_recall = 1.0 / 2.0     # TP / (TP + FN)
        expected_f1 = 2 * expected_precision * expected_recall / (expected_precision + expected_recall)

        assert abs(precision - expected_precision) < 1e-6
        assert abs(recall - expected_recall) < 1e-6
        assert abs(f1 - expected_f1) < 1e-6

        # Edge case: no positive predictions
        y_pred = np.array([0, 0, 0, 0])
        y_true = np.array([1, 1, 0, 0])

        precision, recall, f1 = precision_recall_f1(y_pred, y_true)

        # Should handle division by zero gracefully
        assert precision == 0, "Precision should be 0 when no positive predictions"
        assert recall == 0, "Recall should be 0 when no positive predictions"
        assert f1 == 0, "F1 should be 0 when no positive predictions"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
