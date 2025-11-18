"""
Neural Network Implementation Challenge

This demonstrates the complete pipeline from data loading to model evaluation.

Implement the required components in the src/ modules:
- neural_network.py: NeuralNetwork class with forward/backward propagation
- trainer.py: Trainer class, load_data(), split_data(), normalize_features()
- utils.py: accuracy(), precision_recall_f1(), confusion_matrix()
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def main():
    """Main function to run the neural network challenge."""
    print("NEURAL NETWORK IMPLEMENTATION CHALLENGE")
    print()
    print("To run this challenge, implement the required components:")
    print("  1. NeuralNetwork class in neural_network.py")
    print("     - forward() method")
    print("     - backward() method")
    print("     - relu() and sigmoid() activation functions")
    print("     - update_weights() method")
    print()
    print("  2. Trainer class in trainer.py")
    print("     - train() method")
    print("     - train_epoch() method")
    print("     - evaluate() method")
    print()
    print("  3. Helper functions in trainer.py")
    print("     - load_data()")
    print("     - split_data()")
    print("     - normalize_features()")
    print()
    print("  4. Utility functions in utils.py")
    print("     - accuracy()")
    print("     - precision_recall_f1()")
    print("     - confusion_matrix()")
    print()
    print("Run the tests to verify your implementation:")


if __name__ == "__main__":
    main()
