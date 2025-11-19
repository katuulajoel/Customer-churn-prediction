"""utils.py - Helper metrics and plotting utilities for neural network challenge."""
import numpy as np
from typing import Tuple

def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute classification accuracy.
    
    Args:
        y_pred: Predicted class labels (n_samples,)
        y_true: True class labels (n_samples,)
        
    Returns:
        float: Accuracy score between 0 and 1
    """
    return np.mean(y_pred == y_true).astype(float)

def precision_recall_f1(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float, float]:
    """Compute precision, recall, and F1 score for binary classification.
    
    Args:
        y_pred: Predicted class labels (n_samples,)
        y_true: True class labels (n_samples,)
        
    Returns:
        Tuple[float, float, float]: (precision, recall, f1_score)
        Returns (0, 0, 0) if no positive predictions and no true positives
    """
    # Calculate true positives, false positives, and false negatives
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    # Calculate precision with division by zero handling
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # Calculate recall with division by zero handling
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Calculate F1 score with division by zero handling
    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0
    
    return float(precision), float(recall), float(f1)

def confusion_matrix(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute 2x2 confusion matrix for binary classification.
    
    Args:
        y_pred: Predicted class labels (n_samples,)
        y_true: True class labels (n_samples,)
        
    Returns:
        np.ndarray: 2x2 confusion matrix in the format:
                   [[True Negatives, False Positives],
                    [False Negatives, True Positives]]
    """
    # Calculate each component using boolean indexing
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tp = np.sum((y_pred == 1) & (y_true == 1))
    
    # Return as 2x2 numpy array
    return np.array([[tn, fp], [fn, tp]])

def plot_decision_boundary(model, X: np.ndarray, y: np.ndarray, 
                         feature_names: list, title: str = "Decision Boundary") -> None:
    """Plot 2D decision boundary for a binary classifier.
    
    Args:
        model: A trained classifier with predict() method
        X: Feature matrix (n_samples, n_features).
           If more than 2 features, uses first 2 features for plotting.
        y: True labels (n_samples,)
        feature_names: List of feature names for axis labels
        title: Plot title
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    
    if X.shape[1] < 2:
        raise ValueError("Need at least 2 features for 2D visualization")
    
    # Use first two features for plotting
    X_plot = X[:, :2]
    
    # Create a mesh grid for the decision boundary
    x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
    
    # Adjust the grid step size for better resolution
    h = (x_max - x_min) / 100
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Make predictions on the grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Create a figure
    plt.figure(figsize=(10, 8))
    
    # Plot decision boundary and regions
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=ListedColormap(['#FFAAAA', '#AAAAFF']))
    
    # Plot the training points
    scatter = plt.scatter(X_plot[:, 0], X_plot[:, 1], c=y, 
                         cmap=ListedColormap(['#FF0000', '#0000FF']), 
                         edgecolor='k', s=50)
    
    # Add labels and title
    plt.xlabel(feature_names[0] if len(feature_names) > 0 else 'Feature 1')
    plt.ylabel(feature_names[1] if len(feature_names) > 1 else 'Feature 2')
    plt.title(title)
    
    # Add legend
    plt.legend(handles=scatter.legend_elements()[0], 
               labels=['Class 0', 'Class 1'],
               title="Classes")
    
    plt.show()
