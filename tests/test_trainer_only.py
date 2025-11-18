import numpy as np
import pytest
from src.neural_network import NeuralNetwork
from src.trainer import Trainer, load_data, split_data, normalize_features


class TestTrainer:
    """Test cases for Trainer class."""

    def test_data_loading(self):
        """Test data loading functionality."""
        X, y = load_data()

        assert X.shape[0] == 1000  # 1000 samples
        assert X.shape[1] == 5     # 5 features
        assert y.shape[0] == 1000  # 1000 labels
        assert np.all(np.isin(y, [0, 1]))  # binary labels

    def test_data_splitting(self):
        """Test data splitting functionality."""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        splits = split_data(X, y, train_ratio=0.6, val_ratio=0.2)
        X_train, y_train, X_val, y_val, X_test, y_test = splits

        # Check shapes
        assert X_train.shape[0] == 60
        assert X_val.shape[0] == 20
        assert X_test.shape[0] == 20

        # Check that all data is used
        assert X_train.shape[0] + X_val.shape[0] + X_test.shape[0] == 100

    def test_feature_normalization(self):
        """Test feature normalization."""
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        X_norm = normalize_features(X)

        # Check that normalized features have mean ~0 and std ~1
        assert abs(np.mean(X_norm)) < 1e-6
        assert abs(np.std(X_norm) - 1.0) < 1e-6

    def test_train_epoch(self):
        """Test single epoch training."""
        model = NeuralNetwork([5, 10, 1], learning_rate=0.01)
        trainer = Trainer(model)

        # Generate small training set
        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randint(0, 2, 100)

        # Train one epoch
        loss, acc = trainer.train_epoch(X_train, y_train)

        # Check returns valid metrics
        assert isinstance(loss, float), "Loss should be a float"
        assert isinstance(acc, float), "Accuracy should be a float"
        assert loss > 0, "Loss should be positive"
        assert 0 <= acc <= 1, f"Accuracy should be between 0 and 1, got {acc}"

        # Check that metrics are finite
        assert np.isfinite(loss), "Loss should be finite"
        assert np.isfinite(acc), "Accuracy should be finite"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
