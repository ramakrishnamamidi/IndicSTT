#!/bin/bash
# Script to setup conda environment in project root

set -e

# Use local environment path
ENV_PATH="./env"

echo "Setting up conda environment in: $ENV_PATH"

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed"
    echo "Please install Miniconda or Anaconda first"
    exit 1
fi

# Remove existing environment if present
if [ -d "$ENV_PATH" ]; then
    echo "Removing existing environment..."
    rm -rf "$ENV_PATH"
fi

# Create environment from environment.yml in root folder
if [ -f "environment.yml" ]; then
    echo "Creating local conda environment..."
    conda env create -f environment.yml --prefix "$ENV_PATH"
else
    echo "Error: environment.yml not found"
    exit 1
fi

echo ""
echo "Environment created successfully in: $ENV_PATH"
echo ""
echo "To activate the environment, run:"
echo "  conda activate ./env"
echo ""
echo "To verify installation, run:"
echo "  conda activate ./env"
echo "  indian-stt info"
