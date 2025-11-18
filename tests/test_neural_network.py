import numpy as np
import pytest
from src.neural_network import NeuralNetwork


class TestNeuralNetwork:
    """Test cases for NeuralNetwork class."""

    def test_relu_activation(self):
        """Test ReLU activation function."""
        nn = NeuralNetwork([2, 3, 1])

        # Test positive values
        x = np.array([[1, 2, 3]])
        expected = np.array([[1, 2, 3]])
        result = nn.relu(x)
        np.testing.assert_array_equal(result, expected)

        # Test negative values
        x = np.array([[-1, -2, 3]])
        expected = np.array([[0, 0, 3]])
        result = nn.relu(x)
        np.testing.assert_array_equal(result, expected)

    def test_sigmoid_activation(self):
        """Test sigmoid activation function."""
        nn = NeuralNetwork([2, 3, 1])

        # Test sigmoid properties
        x = np.array([[0, 1, -1]])
        result = nn.sigmoid(x)

        # Sigmoid(0) should be 0.5
        assert abs(result[0, 0] - 0.5) < 1e-6

        # Sigmoid should be between 0 and 1
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    def test_forward_propagation(self):
        """Test forward propagation."""
        nn = NeuralNetwork([2, 3, 1], learning_rate=0.01)

        # Set known weights for testing
        nn.weights[0] = np.array([[1, 1, 1], [1, 1, 1]])
        nn.weights[1] = np.array([[1], [1], [1]])
        nn.biases[0] = np.array([[0, 0, 0]])
        nn.biases[1] = np.array([[0]])

        X = np.array([[1, 1]])
        output, activations, pre_activations = nn.forward(X)

        # Check shapes
        assert output.shape == (1, 1)
        assert len(activations) == 3  # input, hidden, output
        assert len(pre_activations) == 2  # hidden, output

        # Check that output is between 0 and 1 (sigmoid)
        assert 0 <= output[0, 0] <= 1

    def test_loss_computation(self):
        """Test loss computation."""
        nn = NeuralNetwork([2, 3, 1])

        y_pred = np.array([[0.8, 0.2, 0.9]])
        y_true = np.array([[1, 0, 1]])

        loss = nn.compute_loss(y_pred, y_true)

        # Loss should be positive
        assert loss > 0

        # Perfect predictions should have low loss
        y_pred_perfect = y_true.astype(float)
        loss_perfect = nn.compute_loss(y_pred_perfect, y_true)
        assert loss_perfect < loss

    def test_backward_propagation(self):
        """Test backpropagation computes correct gradients."""
        nn = NeuralNetwork([2, 3, 1], learning_rate=0.01)

        # Set known weights
        nn.weights[0] = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        nn.weights[1] = np.array([[0.7], [0.8], [0.9]])
        nn.biases[0] = np.zeros((1, 3))
        nn.biases[1] = np.zeros((1, 1))

        X = np.array([[1, 1]])
        y = np.array([1])

        # Forward pass
        output, activations, pre_activations = nn.forward(X)

        # Backward pass
        weight_grads, bias_grads = nn.backward(X, y, activations, pre_activations)

        # Check gradient shapes
        assert len(weight_grads) == 2, "Should have gradients for 2 weight matrices"
        assert len(bias_grads) == 2, "Should have gradients for 2 bias vectors"
        assert weight_grads[0].shape == nn.weights[0].shape, "Weight gradient shape mismatch"
        assert weight_grads[1].shape == nn.weights[1].shape, "Weight gradient shape mismatch"
        assert bias_grads[0].shape == nn.biases[0].shape, "Bias gradient shape mismatch"
        assert bias_grads[1].shape == nn.biases[1].shape, "Bias gradient shape mismatch"

        # Check gradients are not zero (network is learning)
        assert not np.allclose(weight_grads[0], 0), "Weight gradients should not be zero"
        assert not np.allclose(weight_grads[1], 0), "Weight gradients should not be zero"

        # Check gradients are finite (no NaN or Inf)
        assert np.all(np.isfinite(weight_grads[0])), "Weight gradients contain NaN or Inf"
        assert np.all(np.isfinite(weight_grads[1])), "Weight gradients contain NaN or Inf"
        assert np.all(np.isfinite(bias_grads[0])), "Bias gradients contain NaN or Inf"
        assert np.all(np.isfinite(bias_grads[1])), "Bias gradients contain NaN or Inf"

    def test_update_weights(self):
        """Test weight update mechanism."""
        nn = NeuralNetwork([2, 3, 1], learning_rate=0.1)

        # Store initial weights
        initial_weights = [w.copy() for w in nn.weights]
        initial_biases = [b.copy() for b in nn.biases]

        # Create dummy gradients
        weight_grads = [np.ones_like(w) * 0.5 for w in nn.weights]
        bias_grads = [np.ones_like(b) * 0.5 for b in nn.biases]

        # Update weights
        nn.update_weights(weight_grads, bias_grads)

        # Check weights changed in the right direction (gradient descent)
        for i in range(len(nn.weights)):
            expected_weight = initial_weights[i] - 0.1 * weight_grads[i]
            expected_bias = initial_biases[i] - 0.1 * bias_grads[i]

            np.testing.assert_array_almost_equal(
                nn.weights[i], expected_weight, decimal=6,
                err_msg=f"Weight {i} not updated correctly"
            )
            np.testing.assert_array_almost_equal(
                nn.biases[i], expected_bias, decimal=6,
                err_msg=f"Bias {i} not updated correctly"
            )

        # Verify weights actually changed
        for i in range(len(nn.weights)):
            assert not np.array_equal(nn.weights[i], initial_weights[i]), \
                f"Weight {i} did not change after update"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
