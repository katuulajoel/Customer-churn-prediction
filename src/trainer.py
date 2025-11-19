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
        """Train the model for one epoch.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Tuple of (loss, accuracy) for this epoch
        """
        # Forward pass
        output, activations, pre_activations = self.model.forward(X_train)
        
        # Compute loss
        loss = self.model.compute_loss(output, y_train)
        
        # Backward pass
        weight_gradients, bias_gradients = self.model.backward(
            X_train, y_train, activations, pre_activations
        )
        
        # Update weights
        self.model.update_weights(weight_gradients, bias_gradients)
        
        # Calculate accuracy
        predictions = (output > 0.5).astype(int)
        accuracy = np.mean(predictions == y_train.reshape(-1, 1))

        print("==="*10)
        print(predictions)
        print("==="*10)
        
        return loss, accuracy

    def validate(self, X_val: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
        """Evaluate model on validation data.
        
        Args:
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Tuple of (loss, accuracy) on validation data
        """
        # Forward pass only (no weight updates)
        output, activations, pre_activations = self.model.forward(X_val)
        
        # Compute loss
        loss = self.model.compute_loss(output, y_val)
        
        # Calculate accuracy
        predictions = (output > 0.5).astype(int)
        accuracy = np.mean(predictions == y_val.reshape(-1, 1))
        
        return loss, accuracy

    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 100, early_stopping_patience: int = 10) -> dict:
        """Train with early stopping, returns history dict.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Maximum number of epochs to train
            early_stopping_patience: Number of epochs to wait for improvement before stopping
            
        Returns:
            Dictionary containing training history with keys:
            - 'training_losses': List of training losses per epoch
            - 'training_accuracies': List of training accuracies per epoch
            - 'validation_losses': List of validation losses per epoch
            - 'validation_accuracies': List of validation accuracies per epoch
        """
        # Initialize tracking variables
        best_val_loss = float('inf')
        patience_counter = 0
        
        # Reset history
        self.training_losses = []
        self.validation_losses = []
        self.training_accuracies = []
        self.validation_accuracies = []
        
        # Training loop
        for epoch in range(epochs):
            # Train for one epoch
            train_loss, train_acc = self.train_epoch(X_train, y_train)
            
            # Validate
            val_loss, val_acc = self.validate(X_val, y_val)
            
            # Store metrics
            self.training_losses.append(train_loss)
            self.training_accuracies.append(train_acc)
            self.validation_losses.append(val_loss)
            self.validation_accuracies.append(val_acc)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                
            # Stop if patience exceeded
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Return history dictionary
        history = {
            'training_losses': self.training_losses,
            'training_accuracies': self.training_accuracies,
            'validation_losses': self.validation_losses,
            'validation_accuracies': self.validation_accuracies
        }
        
        return history

def normalize_features(X: np.ndarray) -> np.ndarray:
    """Normalize features to zero mean and unit variance (standardization).
    
    Args:
        X: Input feature matrix of shape (n_samples, n_features)
        
    Returns:
        Normalized feature matrix with zero mean and unit variance per feature
    """
    if X is None or X.size == 0:
        raise ValueError("Input X cannot be None or empty")
    
    # Calculate mean and standard deviation for each feature
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    
    # Add small epsilon to avoid division by zero
    epsilon = 1e-8
    std[std < epsilon] = 1.0  # Avoid division by zero for constant features
    
    # Standardize features
    X_norm = (X - mean) / std
    
    return X_norm

def split_data(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple:
    """Split data into train, validation, and test sets with fixed seed.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        train_ratio: Fraction of data to use for training (default: 0.7)
        val_ratio: Fraction of data to use for validation (default: 0.15)
        
    Returns:
        Tuple containing (X_train, y_train, X_val, y_val, X_test, y_test)
        where test_ratio = 1 - train_ratio - val_ratio
    """
    # Validate input ratios
    if not (0 < train_ratio < 1) or not (0 <= val_ratio < 1):
        raise ValueError("train_ratio must be in (0,1) and val_ratio must be in [0,1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("The sum of train_ratio and val_ratio must be less than 1")
    
    n_samples = X.shape[0]
    
    # Set random seed for reproducibility
    rng = np.random.RandomState(42)
    
    # Create random permutation of indices
    indices = rng.permutation(n_samples)
    
    # Calculate split sizes
    train_size = int(train_ratio * n_samples)
    val_size = int(val_ratio * n_samples)

    # Split indices
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Split the data
    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    
    return X_train, y_train, X_val, y_val, X_test, y_test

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
