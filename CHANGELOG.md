# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial release of IndicSTT
- Multi-language support for Hindi, Tamil, Telugu, Marathi, Bengali, Gujarati
- REST API with FastAPI
- WebSocket streaming support
- Command-line interface
- Docker deployment (CPU and GPU)
- Training and evaluation pipeline
- Comprehensive test suite
- CI/CD with GitHub Actions

### Features
- Support for AI4Bharat IndicWav2Vec models
- Support for Whisper-based models
- Configurable via YAML, environment variables, or CLI
- Audio preprocessing and augmentation
- VAD-based chunking
- Beam search and greedy decoding
- Mixed precision training
- Model caching and lazy loading

## [0.1.0] - 2026-02-01

### Added
- Initial project structure
- Core ASR engine
- Configuration system with Pydantic
- Audio I/O utilities
- Language and model registries
- Training framework
- API server
- CLI interface
- Documentation

[Unreleased]: https://github.com/ramakrishnamamidi/IndicSTT/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ramakrishnamamidi/IndicSTT/releases/tag/v0.1.0
