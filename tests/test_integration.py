import numpy as np
import pytest
from src.neural_network import NeuralNetwork
from src.trainer import Trainer, load_data, split_data, normalize_features
from src.utils import accuracy


class TestIntegration:
    """Integration tests for the complete pipeline."""

    def test_training_pipeline(self):
        """Test the complete training pipeline."""
        print("Loading data...")
        # Load and prepare data
        X, y = load_data()
        print("Data loaded.")
        X_norm = normalize_features(X)
        print("Data normalized.")

        splits = split_data(X_norm, y, train_ratio=0.7, val_ratio=0.15)
        X_train, y_train, X_val, y_val, X_test, y_test = splits

        # Create and train model
        model = NeuralNetwork([5, 10, 1], learning_rate=0.01)
        trainer = Trainer(model)

        # Train for a few epochs
        history = trainer.train(X_train, y_train, X_val, y_val, epochs=5)

        # Check that training history is populated
        assert len(history['training_losses']) == 5
        assert len(history['validation_losses']) == 5

        # Check that losses are decreasing (at least initially)
        assert history['training_losses'][-1] <= history['training_losses'][0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
