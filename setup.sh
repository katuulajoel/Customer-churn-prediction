#!/bin/bash
set -e

# Neural Network Challenge Setup Script

# Create virtualenv if not present
if [ ! -d "venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv venv
fi

# Activate virtualenv
source venv/bin/activate

# Install core dependencies
pip install --upgrade pip
pip install numpy>=1.21.0 matplotlib>=3.5.0 pytest>=7.0.0

# Verify installation
echo "Verifying installation..."
python -c "import numpy; print(f'NumPy version: {numpy.__version__}')"
python -c "import matplotlib; print(f'Matplotlib version: {matplotlib.__version__}')"
python -c "import pytest; print(f'Pytest version: {pytest.__version__}')"

# Ensure Python packages
for pkg in src tests; do
  if [ ! -f $pkg/__init__.py ]; then
    touch $pkg/__init__.py
  fi
done

chmod +x main.py

echo "Setup complete!"
echo "Run 'python main.py' for demo, or 'pytest tests/' to run tests."
