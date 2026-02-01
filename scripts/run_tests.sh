#!/bin/bash
# Script to run tests with coverage

set -e

echo "Running Indian STT test suite..."

# Run pytest with coverage
pytest tests/ \
    --cov=indian_stt \
    --cov-report=html \
    --cov-report=term \
    --cov-report=xml \
    -v

echo ""
echo "Test results:"
echo "  Coverage report: htmlcov/index.html"
echo "  XML report: coverage.xml"
