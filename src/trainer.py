"""trainer.py

Main training loop and pipeline code for neural network challenge.
Handles data loading, normalization, training loop, and validation.
"""
import numpy as np
from typing import Tuple
from .neural_network import NeuralNetwork

class Trainer:
    """
    Trainer for neural network.
    Methods: train_epoch, validate, train.
    """
    def __init__(self, model: NeuralNetwork):
        self.model = model
        self.training_losses = []
        self.validation_losses = []
        self.training_accuracies = []
        self.validation_accuracies = []

    def train_epoch(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[float, float]:
        """Train the model for one epoch."""
        # TODO: Implement one training epoch, return loss and accuracy
        # 1. Forward pass: output, activations, pre_activations = model.forward(X_train)
        # 2. Compute loss: loss = model.compute_loss(output, y_train)
        # 3. Backward pass: weight_grads, bias_grads = model.backward(...)
        # 4. Update weights: model.update_weights(weight_grads, bias_grads)
        # 5. Calculate accuracy and return (loss, accuracy)
        pass

    def validate(self, X_val: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
        """Evaluate model on validation data."""
        # TODO: Implement validation, return loss and accuracy
        # 1. Forward pass only (no weight updates)
        # 2. Compute loss and predictions
        # 3. Calculate accuracy and return (loss, accuracy)
        pass

    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 100, early_stopping_patience: int = 10) -> dict:
        """Train with early stopping, returns history dict."""
        # TODO: Implement main training loop with early stopping
        # 1. Initialize best_val_loss = inf, patience_counter = 0
        # 2. For each epoch: train_epoch(), validate(), store metrics
        # 3. Early stopping: if val_loss improves, reset patience; else increment
        # 4. Stop if patience_counter >= early_stopping_patience
        # 5. Return history dict with losses and accuracies
        pass

def normalize_features(X: np.ndarray) -> np.ndarray:
    """Normalize features to zero mean/unit variance."""
    # TODO: Implement feature normalization (standardization)
    # Formula: (X - mean) / std
    # Hint: Use np.mean(X, axis=0) and np.std(X, axis=0), add small epsilon to std
    pass

def split_data(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple:
    """Split data into train, validation, and test sets with fixed seed."""
    # TODO: Implement data splitting with consistent results
    # 1. Get total samples: n_samples = X.shape[0]
    # 2. Use fixed seed for reproducible splits: rng = np.random.RandomState(42)
    # 3. Create random permutation: indices = rng.permutation(n_samples)
    # 4. Calculate split sizes: train_size = int(train_ratio * n_samples), etc.
    # 5. Create train/val/test indices and return split data
    # 6. Return (X_train, y_train, X_val, y_val, X_test, y_test)
    pass

def load_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load the customer churn dataset from CSV file.
    
    Returns:
        Tuple containing:
            - X: NumPy array of shape (n_samples, 5) containing features
            - y: NumPy array of shape (n_samples,) containing binary labels (0 or 1)
    """
    import pandas as pd
    from pathlib import Path
    
    # Construct the path to the data file
    data_path = Path(__file__).parent.parent / 'data' / 'customer_churn.csv'
    
    # Read the CSV file
    df = pd.read_csv(data_path)
    
    # Define feature columns and target column
    feature_columns = [
        'account_age', 
        'purchase_frequency', 
        'avg_order_value', 
        'support_tickets', 
        'days_since_last_purchase'
    ]
    target_column = 'churn'
    
    # Extract features and labels
    X = df[feature_columns].values
    y = df[target_column].values
    
    return X, y
