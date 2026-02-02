# IndicSTT Test Suite

This directory contains the test suite for the IndicSTT project.

## Test Structure

```
tests/
├── conftest.py              # Shared pytest fixtures
├── README.md                # This file
├── unit/                    # Unit tests
│   ├── test_audio_io.py
│   ├── test_augmentation.py
│   ├── test_config.py
│   ├── test_datasets.py
│   ├── test_decoding.py
│   ├── test_inference.py
│   ├── test_language_registry.py
│   ├── test_logging.py
│   ├── test_models.py
│   ├── test_preprocessing.py
│   └── test_timing.py
└── integration/             # Integration tests
    ├── test_api.py
    └── test_transcription.py
```

## Running Tests

### Run All Tests

```bash
pytest tests/
```

### Run Unit Tests Only

```bash
pytest tests/unit/
```

### Run Integration Tests Only

```bash
pytest tests/integration/
```

### Run Specific Test File

```bash
pytest tests/unit/test_inference.py
```

### Run Specific Test Class or Function

```bash
# Run a specific test class
pytest tests/unit/test_models.py::TestModelLoader

# Run a specific test function
pytest tests/unit/test_models.py::TestModelLoader::test_model_caching
```

### Run with Coverage

```bash
# Generate coverage report
pytest tests/ --cov=indian_stt --cov-report=html

# View coverage report
open htmlcov/index.html  # On macOS
# or
xdg-open htmlcov/index.html  # On Linux
```

### Run with Verbose Output

```bash
pytest tests/ -v
```

### Run with Print Statements

```bash
pytest tests/ -s
```

### Run Tests Matching Pattern

```bash
# Run all tests with "model" in the name
pytest tests/ -k model

# Run all tests except those marked as slow
pytest tests/ -m "not slow"
```

## Test Categories

### Unit Tests

Unit tests focus on testing individual components in isolation:

- **test_audio_io.py**: Audio loading and writing utilities
- **test_augmentation.py**: Audio augmentation functions
- **test_config.py**: Configuration management
- **test_datasets.py**: Dataset loading and processing
- **test_decoding.py**: Decoding algorithms
- **test_inference.py**: Transcription engine logic
- **test_language_registry.py**: Language and model registry
- **test_logging.py**: Logging utilities
- **test_models.py**: Model loading and management
- **test_preprocessing.py**: Audio preprocessing
- **test_timing.py**: Timing utilities

### Integration Tests

Integration tests verify that components work together:

- **test_api.py**: FastAPI endpoints and HTTP interface
- **test_transcription.py**: End-to-end transcription pipeline

## Test Fixtures

Common test fixtures are defined in `conftest.py`:

- `sample_audio_data`: Generate random audio data (1 second)
- `temp_audio_file`: Create temporary audio file
- `sample_audio_short`: Short audio sample (0.5 seconds)
- `sample_audio_long`: Long audio sample (5 seconds)
- `sample_audio_silent`: Silent audio sample
- `temp_audio_files`: Multiple temporary audio files
- `mock_model_config`: Mock model configuration
- `mock_settings`: Mock settings object
- `sample_transcription_result`: Sample transcription result

## Writing New Tests

### Test Naming Conventions

- Test files: `test_*.py`
- Test classes: `Test*`
- Test functions: `test_*`

### Example Unit Test

```python
"""Unit tests for my_module."""

import pytest
from indian_stt.my_module import MyClass


class TestMyClass:
    """Tests for MyClass."""
    
    def test_initialization(self):
        """Test that MyClass initializes correctly."""
        obj = MyClass(param="value")
        assert obj.param == "value"
    
    def test_method_with_fixture(self, sample_audio_data):
        """Test method using a fixture."""
        audio, sr = sample_audio_data
        obj = MyClass()
        result = obj.process(audio, sr)
        assert result is not None
    
    def test_error_handling(self):
        """Test that errors are handled correctly."""
        obj = MyClass()
        with pytest.raises(ValueError):
            obj.invalid_operation()
```

### Example Integration Test

```python
"""Integration tests for feature."""

import pytest


class TestFeatureIntegration:
    """Integration tests for feature."""
    
    @pytest.fixture
    def setup(self):
        """Setup for integration tests."""
        # Setup code
        yield
        # Teardown code
    
    def test_end_to_end(self, setup, temp_audio_file):
        """Test end-to-end flow."""
        # Test implementation
        pass
```

## Mocking

For unit tests that depend on external resources (models, files, APIs), use mocking:

```python
from unittest.mock import Mock, patch, MagicMock

def test_with_mock():
    """Test using mocked dependencies."""
    with patch('indian_stt.core.models.ModelLoader.load_model') as mock_load:
        mock_model = Mock()
        mock_model.transcribe = Mock(return_value="test")
        mock_load.return_value = mock_model
        
        # Test code using mocked model
        result = some_function()
        assert result == "expected"
```

## Skipping Tests

Skip tests that require external resources:

```python
@pytest.mark.skip(reason="Requires model files")
def test_with_model():
    """Test requiring actual model."""
    pass

def test_conditional_skip():
    """Test that skips conditionally."""
    if not model_available():
        pytest.skip("Model not available")
    
    # Test code
```

## Test Markers

Use markers to categorize tests:

```python
@pytest.mark.slow
def test_slow_operation():
    """Test that takes a long time."""
    pass

@pytest.mark.integration
def test_integration():
    """Integration test."""
    pass

@pytest.mark.gpu
def test_gpu_required():
    """Test requiring GPU."""
    pass
```

Run tests by marker:

```bash
# Run only slow tests
pytest -m slow

# Skip slow tests
pytest -m "not slow"

# Run GPU tests
pytest -m gpu
```

## Continuous Integration

Tests are automatically run on CI/CD pipeline on:
- Pull requests
- Pushes to main branch
- Scheduled nightly builds

See `.github/workflows/ci.yml` for CI configuration.

## Test Coverage Goals

- **Overall**: > 80%
- **Core modules**: > 90%
- **Utilities**: > 85%
- **API endpoints**: > 90%

Check current coverage:

```bash
pytest tests/ --cov=indian_stt --cov-report=term
```

## Troubleshooting

### Tests Fail with Import Errors

Make sure the package is installed in development mode:

```bash
pip install -e .
# or
pip install -e ".[dev]"
```

### Tests Fail with Missing Dependencies

Install test dependencies:

```bash
pip install -e ".[dev]"
```

### Integration Tests Fail

Integration tests may require:
- Model files downloaded
- Sufficient disk space
- GPU (for some tests)

Skip integration tests if not needed:

```bash
pytest tests/unit/
```

### Memory Issues

Some tests may consume significant memory. Run tests in smaller batches:

```bash
# Run one test file at a time
pytest tests/unit/test_models.py
pytest tests/unit/test_inference.py
```

## Best Practices

1. **Test Independence**: Tests should not depend on each other
2. **Clean State**: Use fixtures to ensure clean state
3. **Fast Tests**: Keep unit tests fast (< 1 second each)
4. **Descriptive Names**: Use descriptive test names
5. **One Assert Per Test**: Prefer single assertion per test (when practical)
6. **Mock External Dependencies**: Mock models, APIs, file I/O
7. **Test Edge Cases**: Test boundary conditions and error cases
8. **Document Complex Tests**: Add docstrings explaining complex test logic

## Resources

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [unittest.mock Documentation](https://docs.python.org/3/library/unittest.mock.html)
- [Testing Best Practices](https://docs.python-guide.org/writing/tests/)

## Contributing

When adding new features:

1. Write tests first (TDD approach) or alongside implementation
2. Ensure all tests pass before submitting PR
3. Maintain or improve test coverage
4. Add integration tests for new major features
5. Update this README if adding new test categories

## Contact

For questions about testing, open an issue or discussion on GitHub.
