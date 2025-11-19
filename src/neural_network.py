"""neural_network.py

Implements a simple feedforward neural network class for the neural network challenge.
Used for binary classification via forward and backward propagation, ReLU/sigmoid, and gradient updates.
"""
import numpy as np
from typing import List, Tuple

class NeuralNetwork:
    """
    Implements a feedforward neural network for binary classification.

    Args:
        layer_sizes: List of integers for each layer's neuron count.
        learning_rate: Step size for gradient descent (default 0.01).
    """
    def __init__(self, layer_sizes: List[int], learning_rate: float = 0.01):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)
        self.weights = []
        self.biases = []
        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """ReLU activation function."""
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU function."""
        return (x > 0).astype(float)

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        x_clipped = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x_clipped))

    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of sigmoid function."""
        s = NeuralNetwork.sigmoid(x)
        return s * (1 - s)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """Forward pass: returns (output, [activations], [pre_activations])."""
        activations = [X]
        pre_activations = []
        
        current_input = X
        
        # Forward through hidden layers (use ReLU)
        for i in range(self.num_layers - 2):
            z = current_input @ self.weights[i] + self.biases[i]
            pre_activations.append(z)
            current_input = self.relu(z)
            activations.append(current_input)
        
        # Output layer (use sigmoid)
        z = current_input @ self.weights[-1] + self.biases[-1]
        pre_activations.append(z)
        output = self.sigmoid(z)
        activations.append(output)
        
        return output, activations, pre_activations

    def backward(self, X: np.ndarray, y: np.ndarray, activations: List[np.ndarray], pre_activations: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Backward pass: compute and return gradients."""
        weight_gradients = []
        bias_gradients = []
        
        batch_size = X.shape[0]
        y_reshaped = y.reshape(-1, 1)
        
        # Output layer gradient (binary cross-entropy + sigmoid)
        output = activations[-1]
        dz = output - y_reshaped
        
        # Compute gradients for output layer
        dw = activations[-2].T @ dz / batch_size
        db = np.mean(dz, axis=0, keepdims=True)
        weight_gradients.append(dw)
        bias_gradients.append(db)
        
        # Backpropagate through hidden layers
        for i in range(self.num_layers - 2, 0, -1):
            dz = dz @ self.weights[i].T
            dz = dz * self.relu_derivative(pre_activations[i-1])
            
            dw = activations[i-1].T @ dz / batch_size
            db = np.mean(dz, axis=0, keepdims=True)
            
            weight_gradients.append(dw)
            bias_gradients.append(db)
        
        # Reverse lists to match layer order
        weight_gradients = weight_gradients[::-1]
        bias_gradients = bias_gradients[::-1]
        
        return weight_gradients, bias_gradients

    def update_weights(self, weight_gradients: List[np.ndarray], bias_gradients: List[np.ndarray]) -> None:
        """Update model weights using gradients."""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary classes for input.
        Returns: np.ndarray of shape (N,), values 0 or 1.
        """
        output, _, _ = self.forward(X)
        predictions = (output > 0.5).astype(int)
        return predictions.flatten()

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute binary cross-entropy loss."""
        epsilon = 1e-15

        # Flatten both arrays to ensure consistent shapes
        y_pred_flat = y_pred.flatten()
        y_true_flat = y_true.flatten()

        # Clip predictions to prevent log(0)
        y_pred_clipped = np.clip(y_pred_flat, epsilon, 1 - epsilon)

        # Calculate binary cross-entropy
        bce = - (y_true_flat * np.log(y_pred_clipped) +
                (1 - y_true_flat) * np.log(1 - y_pred_clipped))
        return float(np.mean(bce))
