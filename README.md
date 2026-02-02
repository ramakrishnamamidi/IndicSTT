# IndicSTT - Indian Speech-to-Text

[![CI](https://github.com/ramakrishnamamidi/IndicSTT/workflows/CI/badge.svg)](https://github.com/ramakrishnamamidi/IndicSTT/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade, open-source Speech-to-Text (ASR) system for Indian languages, with a strong focus on Hindi and extensible support for multiple Indic languages.

## 🎯 Features

- **Multi-language Support**: Hindi, Tamil, Telugu, Marathi, Bengali, Gujarati, and easily extensible to more languages
- **Multiple Models**: Support for AI4Bharat IndicWav2Vec, Whisper-based models, and custom models
- **Flexible Deployment**: 
  - REST API with FastAPI
  - WebSocket streaming for real-time transcription
  - Command-line interface (CLI)
  - Python library
- **GPU & CPU Support**: Optimized for GPU acceleration with CPU fallback
- **Production Ready**: 
  - Docker containers (CPU & GPU)
  - Health checks and monitoring
  - Comprehensive logging
  - Type hints throughout
- **Training Pipeline**: Full training and evaluation framework included

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        IndicSTT System                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │     CLI      │  │  FastAPI     │  │   Python     │     │
│  │  Interface   │  │   Server     │  │   Library    │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘     │
│         │                  │                  │             │
│         └──────────────────┴──────────────────┘             │
│                           │                                 │
│                  ┌────────▼────────┐                        │
│                  │  TranscriptionEngine                     │
│                  │  - File/Batch/Stream                     │
│                  └────────┬────────┘                        │
│                           │                                 │
│         ┌─────────────────┼─────────────────┐              │
│         │                 │                 │              │
│    ┌────▼────┐     ┌──────▼──────┐   ┌─────▼─────┐       │
│    │  Model  │     │  Language   │   │  Decoder  │       │
│    │ Registry│     │  Registry   │   │ (Beam/    │       │
│    │         │     │             │   │  Greedy)  │       │
│    └─────────┘     └─────────────┘   └───────────┘       │
│                                                            │
│  ┌────────────────────────────────────────────────────┐   │
│  │              Core Components                        │   │
│  │  - Audio I/O & Preprocessing                       │   │
│  │  - Dataset Loaders (Common Voice, AI4Bharat)      │   │
│  │  - Training & Evaluation                           │   │
│  │  - Augmentation Pipeline                           │   │
│  └────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

- **Core Layer**: Model loading, inference, decoding, language handling
- **Data Layer**: Dataset loaders, preprocessing, augmentation, feature extraction
- **Training Layer**: Training loops, evaluation, checkpointing, mixed precision
- **Serving Layer**: FastAPI REST/WebSocket endpoints with request validation
- **CLI Layer**: User-friendly command-line interface

## 🚀 Quick Start

### Installation

#### Using Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/ramakrishnamamidi/IndicSTT.git
cd IndicSTT

# Create and activate conda environment
bash scripts/setup_conda.sh
conda activate indian-stt

# Verify installation
indian-stt info
```

#### Using pip

```bash
# Clone the repository
git clone https://github.com/ramakrishnamamidi/IndicSTT.git
cd IndicSTT

# Install in development mode
pip install -e .

# Or install with all dependencies
pip install -e ".[dev,training]"
```

### Download Models

```bash
# Download default model (AI4Bharat IndicWav2Vec)
bash scripts/download_models.sh

# Or use CLI
indian-stt download-model ai4bharat/indicwav2vec
```

### Usage

#### CLI

```bash
# Transcribe a single file
indian-stt transcribe audio.wav --language hi

# Transcribe with custom settings
indian-stt transcribe audio.wav -l hi -b 10 -o transcript.txt

# Transcribe multiple files
indian-stt transcribe audio_dir/ -l hi

# List available languages
indian-stt languages

# Start API server
indian-stt serve --port 8000
```

#### Python Library

```python
from indian_stt import TranscriptionEngine

# Initialize engine
engine = TranscriptionEngine()

# Transcribe a file
result = engine.transcribe_file("audio.wav", language="hi")
print(result.text)
print(f"Duration: {result.duration:.2f}s")
print(f"Processing time: {result.processing_time:.2f}s")

# Batch transcription
results = engine.transcribe_batch(
    ["audio1.wav", "audio2.wav"],
    language="hi"
)

# List available languages
languages = engine.list_available_languages()
```

#### REST API

Start the server:
```bash
indian-stt serve --port 8000
```

Make requests:
```bash
# Health check
curl http://localhost:8000/v1/health

# List languages
curl http://localhost:8000/v1/languages

# Transcribe file
curl -X POST http://localhost:8000/v1/transcribe/file \
  -F "file=@audio.wav" \
  -F "language=hi"

# Transcribe from URL
curl -X POST http://localhost:8000/v1/transcribe/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/audio.wav", "language": "hi"}'
```

#### WebSocket Streaming

```python
import asyncio
import websockets
import json

async def stream_audio():
    uri = "ws://localhost:8000/v1/stream"
    async with websockets.connect(uri) as websocket:
        # Send initial parameters
        await websocket.send(json.dumps({"language": "hi"}))
        
        # Stream audio chunks
        with open("audio.wav", "rb") as f:
            while chunk := f.read(4096):
                await websocket.send(chunk)
        
        # Receive transcriptions
        async for message in websocket:
            result = json.loads(message)
            print(f"Transcript: {result['text']}")

asyncio.run(stream_audio())
```

## 🐳 Docker Deployment

### CPU-only

```bash
# Build and run
docker build -f docker/Dockerfile.cpu -t indian-stt:cpu .
docker run -p 8000:8000 indian-stt:cpu

# Or use docker-compose
docker-compose up indian-stt-cpu
```

### GPU-accelerated

```bash
# Build and run
docker build -f docker/Dockerfile.gpu -t indian-stt:gpu .
docker run --gpus all -p 8000:8000 indian-stt:gpu

# Or use docker-compose
docker-compose up indian-stt-gpu
```

## 📚 Supported Languages

| Language | Code | Default Model | Status |
|----------|------|---------------|--------|
| Hindi | `hi` | ai4bharat/indicwav2vec | ✅ Tested |
| Tamil | `ta` | ai4bharat/indicwav2vec | ✅ Supported |
| Telugu | `te` | ai4bharat/indicwav2vec | ✅ Supported |
| Marathi | `mr` | ai4bharat/indicwav2vec | ✅ Supported |
| Bengali | `bn` | ai4bharat/indicwav2vec | ✅ Supported |
| Gujarati | `gu` | ai4bharat/indicwav2vec | ✅ Supported |

### Adding New Languages

1. Edit `src/indian_stt/config/default.yaml`
2. Add language configuration:
```yaml
languages:
  pa:  # Punjabi
    code: "pa"
    name: "Punjabi"
    model: "ai4bharat/indicwav2vec"
    normalization_rules: {}
```

## 🔧 Configuration

Configuration can be provided via:
1. YAML file: `src/indian_stt/config/default.yaml`
2. Environment variables: `INDIAN_STT_*`
3. Command-line arguments

Example configuration:
```yaml
model:
  name: "ai4bharat/indicwav2vec"
  cache_dir: "./models"
  torch_dtype: "float16"  # Use FP16 for GPU

inference:
  device: "cuda"  # or "cpu"
  batch_size: 1
  beam_size: 5
  use_vad: true

server:
  host: "0.0.0.0"
  port: 8000
  max_upload_size: 104857600  # 100MB
```

## 🎓 Training

```bash
# Prepare your dataset (Common Voice, AI4Bharat, etc.)
# Edit training config: configs/hindi_baseline.yaml

# Start training
python -m indian_stt.training.train --config configs/hindi_baseline.yaml

# Evaluate model
python -m indian_stt.training.eval \
  --model checkpoints/best_model.pt \
  --dataset data/test.json \
  --language hi
```

## 📊 Performance

Performance varies by model and hardware:

| Model | Language | WER | RTF (GPU) | RTF (CPU) |
|-------|----------|-----|-----------|-----------|
| IndicWav2Vec | Hindi | ~15% | 0.1x | 0.5x |
| Whisper-small | Hindi | ~12% | 0.2x | 1.0x |

*RTF = Real-time Factor (lower is better)*

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
bash scripts/run_tests.sh

# Run specific test
pytest tests/unit/test_config.py -v
```

## 📝 API Documentation

When the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🛣️ Roadmap

- [x] Core ASR engine with multi-language support
- [x] REST API with FastAPI
- [x] WebSocket streaming
- [x] CLI interface
- [x] Docker deployment
- [x] Training pipeline
- [ ] Language model integration for better accuracy
- [ ] Speaker diarization
- [ ] Punctuation restoration
- [ ] More language support (Kannada, Malayalam, Odia, etc.)
- [ ] Streaming ASR with better latency
- [ ] Model quantization for edge deployment
- [ ] Web UI for demonstrations

## 📖 Documentation

- [Architecture Overview](docs/ARCHITECTURE.md) - System design and components
- [API Reference](docs/api_usage.md) - Complete API documentation
- [Training Guide](docs/training.md) - How to train custom models
- [Deployment Guide](docs/deployment.md) - Production deployment tips

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Model Licenses

- **AI4Bharat IndicWav2Vec**: MIT License
- **Whisper**: MIT License

Please check individual model licenses before use in production.

## 🙏 Acknowledgments

- [AI4Bharat](https://ai4bharat.org/) for IndicWav2Vec models
- [Hugging Face](https://huggingface.co/) for transformers library
- [OpenAI](https://openai.com/) for Whisper models
- Indian open-source community

## 📧 Contact

- GitHub Issues: [github.com/ramakrishnamamidi/IndicSTT/issues](https://github.com/ramakrishnamamidi/IndicSTT/issues)
- Email: [ramakrishnamamidi@gmail.com]

## ⭐ Star History

If you find this project useful, please consider giving it a star!

---

**Built with ❤️ for the Indian language community**
