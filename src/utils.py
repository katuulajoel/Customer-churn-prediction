"""utils.py - Helper metrics and plotting utilities for neural network challenge."""
import numpy as np
from typing import Tuple

def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute classification accuracy."""
    # TODO: Implement accuracy calculation
    # Formula: number of correct predictions / total predictions
    # Hint: Use np.mean(y_pred == y_true)
    pass

def precision_recall_f1(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float, float]:
    """Compute (precision, recall, f1-score)."""
    # TODO: Implement precision, recall, and F1 score
    # 1. Calculate TP, FP, FN: tp = sum((y_pred == 1) & (y_true == 1))
    # 2. Precision = TP / (TP + FP), Recall = TP / (TP + FN)
    # 3. F1 = 2 * precision * recall / (precision + recall)
    # 4. Handle division by zero cases
    pass

def confusion_matrix(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute confusion matrix: TN/FP/FN/TP."""
    # TODO: Implement 2x2 confusion matrix
    # Calculate: TP, FP, TN, FN using boolean indexing
    # Return: np.array([[TN, FP], [FN, TP]])
    pass

def plot_decision_boundary(model, X: np.ndarray, y: np.ndarray, feature_names: list, title: str = "Decision Boundary") -> None:
    """Optional: Plot 2D decision boundary for visualization."""
    # Bonus function if desired
    pass
