# Contributing to IndicSTT

Thank you for your interest in contributing to IndicSTT! This document provides guidelines and instructions for contributing.

## 🌟 Ways to Contribute

- **Bug Reports**: Report issues and bugs
- **Feature Requests**: Suggest new features and improvements
- **Code Contributions**: Submit pull requests
- **Documentation**: Improve documentation and examples
- **Language Support**: Add new Indian languages
- **Model Integration**: Add support for new models

## 🚀 Getting Started

1. **Fork the repository**
   ```bash
   git clone https://github.com/ramakrishnamamidi/IndicSTT.git
   cd IndicSTT
   ```

2. **Set up development environment**
   ```bash
   conda env create -f environment.yml
   conda activate indian-stt
   pip install -e ".[dev]"
   ```

3. **Create a branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

## 📝 Development Guidelines

### Code Style

- Follow PEP 8 guidelines
- Use type hints for all functions
- Write docstrings for public APIs
- Keep functions focused and modular

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
bash scripts/run_tests.sh

# Run specific tests
pytest tests/unit/test_config.py -v
```

### Linting

```bash
# Format code
black src/ tests/
isort src/ tests/

# Check linting
ruff check src/ tests/
mypy src/
```

### Commit Messages

Use conventional commits format:
- `feat: Add new language support`
- `fix: Resolve audio loading issue`
- `docs: Update API documentation`
- `test: Add preprocessing tests`

## 🔧 Pull Request Process

1. Update documentation for any new features
2. Add tests for new functionality
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Submit PR with clear description

## 📚 Adding New Languages

1. Update `src/indian_stt/config/default.yaml`:
   ```yaml
   languages:
     kn:  # Kannada
       code: "kn"
       name: "Kannada"
       model: "ai4bharat/indicwav2vec"
       normalization_rules: {}
   ```

2. Add tests for the new language
3. Update README.md

## 🤝 Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Help others learn and grow

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.
