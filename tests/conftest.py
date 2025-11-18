"""conftest.py - Pytest fixtures for neural network challenge."""
import pytest
import numpy as np
import sys
import os

# Allow importing from src
dir_path = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(dir_path, '..', 'src'))

@pytest.fixture
def sample_data():
    """Return sample input data and labels."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = np.random.randint(0, 2, 100)
    return X, y

@pytest.fixture
def neural_network():
    """Yield a basic NeuralNetwork instance."""
    from neural_network import NeuralNetwork
    return NeuralNetwork([5, 10, 1], learning_rate=0.01)

@pytest.fixture
def trainer():
    """Yield a Trainer instance tied to a neural network."""
    from neural_network import NeuralNetwork
    from trainer import Trainer
    model = NeuralNetwork([5, 10, 1], learning_rate=0.01)
    return Trainer(model)
