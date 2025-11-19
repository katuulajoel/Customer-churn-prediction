# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **HackerRank neural network coding challenge** focused on implementing a feedforward neural network from scratch using NumPy. The challenge involves building a binary classification model to predict customer churn from 5 features (account age, purchase frequency, average order value, support tickets, days since last purchase).

**Time limit**: 25 minutes
**Success criteria**: >75% accuracy on test set, correct forward/backward propagation, training convergence

## Core Architecture

The codebase is structured into three main modules that work together in a pipeline:

### 1. NeuralNetwork ([src/neural_network.py](src/neural_network.py))
- Feedforward architecture with configurable layer sizes
- Uses **ReLU activation** for hidden layers and **sigmoid** for output layer
- Implements He initialization for weights (`sqrt(2/n)`)
- Key methods:
  - `forward()`: Returns (output, activations, pre_activations) tuple needed for backprop
  - `backward()`: Computes gradients using activations and pre_activations from forward pass
  - `update_weights()`: Applies gradient descent with learning rate
  - `compute_loss()`: Binary cross-entropy with clipping to prevent log(0)

### 2. Trainer ([src/trainer.py](src/trainer.py))
- Orchestrates training loop with early stopping
- Methods:
  - `train_epoch()`: Single forward + backward + weight update cycle
  - `validate()`: Forward pass only (no weight updates)
  - `train()`: Full training loop that returns history dict with losses/accuracies
- Module-level functions:
  - `load_data()`: Loads [data/customer_churn.csv](data/customer_churn.csv) using pandas, returns (X, y)
  - `split_data()`: Uses fixed seed (42) for reproducible train/val/test splits
  - `normalize_features()`: Z-score normalization (zero mean, unit variance)

### 3. Utils ([src/utils.py](src/utils.py))
- Evaluation metrics: `accuracy()`, `precision_recall_f1()`, `confusion_matrix()`
- Visualization: `plot_decision_boundary()` for 2D decision boundaries

## Development Commands

### Running Tests
```bash
# Run all tests
pytest tests/

# Run specific test files
pytest tests/test_neural_network.py
pytest tests/test_trainer_only.py
pytest tests/test_utils_only.py
pytest tests/test_integration.py

# Run with verbose output
pytest tests/ -v
```

### Running the Main Script
```bash
python main.py  # Displays implementation checklist
```

### Setup
```bash
# Local setup (creates venv, installs dependencies)
bash setup.sh

# HackerRank environment setup
bash install.sh
```

## Important Constraints

### Read-Only Files (DO NOT MODIFY)
These files are for evaluation and must not be edited:
- [requirements.txt](requirements.txt)
- [src/__init__.py](src/__init__.py)
- [tests/__init__.py](tests/__init__.py)
- [tests/conftest.py](tests/conftest.py)
- All test files in `tests/`

### Implementation Files (Editable)
Only these files should be modified:
- [src/neural_network.py](src/neural_network.py)
- [src/trainer.py](src/trainer.py)
- [src/utils.py](src/utils.py)

## Key Implementation Details

### Forward/Backward Propagation Flow
1. Forward pass stores both **activations** (post-activation values) and **pre_activations** (pre-activation Z values)
2. These are passed to `backward()` which computes gradients layer-by-layer
3. Output layer uses derivative of binary cross-entropy + sigmoid: `dz = output - y`
4. Hidden layers use ReLU derivative: `(x > 0).astype(float)`

### Data Pipeline
The typical flow in integration tests:
```python
X, y = load_data()                          # Load CSV
X_norm = normalize_features(X)              # Z-score normalization
X_train, y_train, X_val, y_val, X_test, y_test = split_data(X_norm, y)
model = NeuralNetwork([5, 10, 1])           # 5 input features, 10 hidden, 1 output
trainer = Trainer(model)
history = trainer.train(X_train, y_train, X_val, y_val, epochs=100)
```

### Early Stopping
The `train()` method implements early stopping with `early_stopping_patience` parameter. It tracks best validation loss and stops if no improvement for `patience` epochs.

## Testing Strategy

- [tests/conftest.py](tests/conftest.py) provides fixtures: `sample_data`, `neural_network`, `trainer`
- Tests are isolated to specific modules (`test_neural_network.py`, `test_trainer_only.py`, `test_utils_only.py`)
- [tests/test_integration.py](tests/test_integration.py) tests the complete pipeline end-to-end
- Tests use fixed random seed (42) for reproducibility

## Dependencies

Core dependencies (NumPy-only for implementation):
- `numpy>=1.21.0` - Core array operations, matrix math
- `pandas>=2.3.3` - CSV loading only
- `matplotlib>=3.5.0` - Visualization only
- `pytest>=7.0.0` - Testing

**Important**: The neural network implementation must use **only NumPy** for forward/backward propagation. No ML frameworks (TensorFlow, PyTorch, scikit-learn) are allowed for the core network logic.
