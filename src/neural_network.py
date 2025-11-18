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

    def relu(self, x: np.ndarray) -> np.ndarray:
        """Apply ReLU elementwise."""
        # TODO: Implement ReLU activation: return max(0, x)
        # Hint: Use np.maximum(0, x) for element-wise maximum
        pass

    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Returns derivative of ReLU for input x."""
        # TODO: Implement ReLU derivative: 1 if x > 0, else 0
        # Hint: Use (x > 0).astype(float) to convert boolean to float
        pass

    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation: 1 / (1 + exp(-x))"""
        # TODO: Implement sigmoid: 1 / (1 + exp(-x))
        # Hint: Use np.clip(x, -500, 500) to prevent overflow, then 1 / (1 + np.exp(-x_clipped))
        pass

    def sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """Returns derivative of sigmoid for input x."""
        # TODO: Implement sigmoid derivative: sigmoid(x) * (1 - sigmoid(x))
        # Hint: Call self.sigmoid(x) first, then multiply by (1 - sigmoid_result)
        pass

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """Forward pass: returns (output, [activations], [pre_activations])."""
        # TODO: Implement forward propagation
        # 1. Initialize activations list with input X
        # 2. For each layer: z = activations[-1] @ weights[i] + biases[i]
        # 3. Apply ReLU for hidden layers, sigmoid for output layer
        # 4. Store both pre-activations (z) and activations (after activation function)
        # 5. Return final output, all activations, all pre-activations
        pass

    def backward(self, X: np.ndarray, y: np.ndarray, activations: List[np.ndarray], pre_activations: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Backward pass: compute and return gradients."""
        # TODO: Implement backpropagation using chain rule
        # 1. Start with output layer: dz = output - y_true (for binary cross-entropy)
        # 2. Compute weight gradients: dW = activations[i-1].T @ dz / batch_size
        # 3. Compute bias gradients: db = mean(dz, axis=0)
        # 4. For hidden layers: da = dz @ weights[i].T, then dz = da * relu_derivative
        # 5. Return lists of weight_gradients and bias_gradients
        pass

    def update_weights(self, weight_gradients: List[np.ndarray], bias_gradients: List[np.ndarray]) -> None:
        """Update model weights using gradients."""
        # TODO: Implement gradient descent weight update
        # For each layer i: weights[i] -= learning_rate * weight_gradients[i]
        #                  biases[i] -= learning_rate * bias_gradients[i]
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary classes for input.
        Returns: np.ndarray of shape (N,), values 0 or 1.
        """
        # TODO: Implement prediction
        # 1. Run forward pass to get output probabilities
        # 2. Convert probabilities to binary predictions: (output > 0.5).astype(int)
        # 3. Return flattened array of shape (N,)
        pass

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute binary cross-entropy loss."""
        # TODO: Implement binary cross-entropy loss
        # Formula: -mean(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred))
        # Hint: Use epsilon=1e-15 and np.clip(y_pred, epsilon, 1-epsilon) to avoid log(0)
        pass
