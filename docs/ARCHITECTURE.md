# IndicSTT Architecture

This document describes the architecture and design principles of the IndicSTT system.

## System Overview

IndicSTT is designed as a modular, production-grade Speech-to-Text system with the following key characteristics:

- **Layered Architecture**: Clear separation between core logic, data handling, training, and serving
- **Language Agnostic**: Easy to add new languages through configuration
- **Model Agnostic**: Support for multiple model architectures (Wav2Vec2, Whisper, etc.)
- **Deployment Flexible**: Can run on CPU, GPU, or distributed systems
- **Extensible**: Clean interfaces for adding new features

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Client Layer                                 │
│  ┌─────────┐  ┌──────────┐  ┌────────────┐  ┌──────────────────┐  │
│  │   CLI   │  │ REST API │  │ WebSocket  │  │  Python Library  │  │
│  └────┬────┘  └─────┬────┘  └──────┬─────┘  └────────┬─────────┘  │
└───────┼────────────┼──────────────┼─────────────────┼─────────────┘
        │            │              │                 │
┌───────▼────────────▼──────────────▼─────────────────▼─────────────┐
│                     Application Layer                               │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              TranscriptionEngine                              │  │
│  │  - transcribe_file()                                         │  │
│  │  - transcribe_batch()                                        │  │
│  │  - transcribe_stream()                                       │  │
│  └────────────────┬───────────────────────────┬─────────────────┘  │
└───────────────────┼───────────────────────────┼────────────────────┘
                    │                           │
        ┌───────────▼──────────┐    ┌───────────▼────────────┐
        │   Language Registry  │    │    Model Registry      │
        │  - Get language cfg  │    │  - Get model for lang  │
        │  - Register language │    │  - Load & cache models │
        └──────────────────────┘    └────────────────────────┘
                    │                           │
┌───────────────────▼───────────────────────────▼────────────────────┐
│                         Core Layer                                  │
│  ┌──────────────┐  ┌─────────────┐  ┌──────────────────────────┐  │
│  │   Models     │  │  Decoders   │  │  Audio Processing        │  │
│  │ - Wav2Vec2   │  │ - Greedy    │  │ - Load/Preprocess        │  │
│  │ - Whisper    │  │ - Beam      │  │ - VAD                    │  │
│  │ - Custom     │  │ - CTC Beam  │  │ - Chunking               │  │
│  └──────────────┘  └─────────────┘  └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                    │                           │
┌───────────────────▼───────────────────────────▼────────────────────┐
│                         Data Layer                                  │
│  ┌──────────────┐  ┌─────────────┐  ┌──────────────────────────┐  │
│  │  Datasets    │  │ Preprocessing│  │    Augmentation         │  │
│  │ - CommonVoice│  │ - Normalize  │  │ - Noise injection       │  │
│  │ - AI4Bharat  │  │ - Resample   │  │ - Speed perturbation    │  │
│  │ - Custom     │  │ - Trim       │  │ - Pitch shift           │  │
│  └──────────────┘  └─────────────┘  └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────────────────────┐
│                      Infrastructure Layer                            │
│  ┌──────────────┐  ┌─────────────┐  ┌──────────────────────────┐  │
│  │   Training   │  │   Serving   │  │     Utilities            │  │
│  │ - Trainer    │  │ - FastAPI   │  │ - Logging                │  │
│  │ - Callbacks  │  │ - Middleware│  │ - Timing                 │  │
│  │ - Schedulers │  │ - Validation│  │ - Config management      │  │
│  └──────────────┘  └─────────────┘  └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Core Layer (`src/indian_stt/core/`)

**Purpose**: Core ASR functionality - model loading, inference, and decoding.

#### Components:

- **`models.py`**: Model abstraction and loading
  - `ASRModel`: Base class for all models
  - `Wav2Vec2Model`: CTC-based models
  - `WhisperModel`: Seq2Seq models
  - `ModelLoader`: Factory with caching

- **`inference.py`**: Main transcription engine
  - `TranscriptionEngine`: High-level API
  - `TranscriptionResult`: Result container
  - Supports file, batch, and streaming transcription

- **`decoding.py`**: Decoding strategies
  - `GreedyDecoder`: Fast baseline
  - `BeamSearchDecoder`: Better quality
  - `CTCBeamSearchDecoder`: CTC-specific

- **`language_registry.py`**: Language management
  - `LanguageRegistry`: Language configurations
  - `ModelRegistry`: Language-to-model mapping

**Design Principles**:
- **Singleton Pattern**: Models cached per (model_name, device)
- **Strategy Pattern**: Pluggable decoders
- **Factory Pattern**: Model loading
- **Lazy Loading**: Models loaded on first use

### 2. Data Layer (`src/indian_stt/data/`)

**Purpose**: Dataset loading, preprocessing, and augmentation.

#### Components:

- **`datasets.py`**: Dataset loaders
  - `ASRDataset`: Base dataset class
  - `CommonVoiceDataset`: Mozilla Common Voice
  - `AI4BharatDataset`: AI4Bharat datasets
  - `collate_fn`: Batch collation with padding

- **`preprocessing.py`**: Audio preprocessing
  - Resampling, normalization
  - Silence trimming
  - VAD computation
  - Audio chunking for long-form

- **`augmentation.py`**: Data augmentation
  - Noise injection
  - Speed/pitch perturbation
  - SpecAugment (time/freq masking)

- **`vocab.py`**: Vocabulary management
  - Character-level vocabularies
  - Token encoding/decoding

**Design Principles**:
- **Composition**: Preprocessor + Augmenter pipeline
- **Generator Pattern**: Efficient data streaming
- **Extensibility**: Easy to add new datasets

### 3. Training Layer (`src/indian_stt/training/`)

**Purpose**: Model training and evaluation.

#### Components:

- **`train.py`**: Training loop
  - `Trainer`: Main trainer class
  - Mixed precision support
  - Gradient accumulation
  - Checkpointing

- **`eval.py`**: Evaluation utilities
  - WER/CER computation
  - Batch evaluation
  - Report generation

- **`schedules.py`**: Learning rate schedulers
  - Linear warmup
  - Cosine annealing

- **`callbacks.py`**: Training callbacks
  - `Checkpoint`: Model saving
  - `EarlyStopping`: Stop on plateau
  - `WandbLogger`: W&B integration
  - `TensorBoardLogger`: TensorBoard logging

**Design Principles**:
- **Observer Pattern**: Callbacks for extensibility
- **Template Method**: Training loop structure
- **Separation of Concerns**: Training vs evaluation

### 4. Serving Layer (`src/indian_stt/serving/`)

**Purpose**: REST and WebSocket API for production deployment.

#### Components:

- **`api.py`**: FastAPI application
  - REST endpoints (file, URL)
  - WebSocket streaming
  - Health checks
  - Error handling

- **`schemas.py`**: Pydantic models
  - Request/response validation
  - Type safety
  - Auto-generated docs

- **`streaming.py`**: Streaming utilities
  - `StreamBuffer`: Audio buffering
  - `StreamProcessor`: Real-time processing

- **`deps.py`**: Dependency injection
  - API key verification
  - Rate limiting hooks

**Design Principles**:
- **Dependency Injection**: Reusable components
- **Request Validation**: Pydantic schemas
- **Stateless**: Easy horizontal scaling
- **Clean Architecture**: API layer separate from core

### 5. CLI Layer (`src/indian_stt/cli/`)

**Purpose**: User-friendly command-line interface.

#### Components:

- **`main.py`**: CLI commands
  - `transcribe`: Transcribe audio
  - `serve`: Start API server
  - `languages`: List languages
  - `download-model`: Cache models
  - `info`: System information

**Design Principles**:
- **Typer**: Modern CLI framework
- **Rich**: Beautiful terminal output
- **Progressive Disclosure**: Simple defaults, advanced options

### 6. Configuration (`src/indian_stt/config/`)

**Purpose**: Centralized configuration management.

#### Components:

- **`settings.py`**: Pydantic settings
  - `ModelConfig`: Model settings
  - `InferenceConfig`: Inference settings
  - `TrainingConfig`: Training settings
  - `ServerConfig`: API server settings
  - `Settings`: Main config aggregator

- **`default.yaml`**: Default configuration
- **`logging.yaml`**: Logging configuration

**Design Principles**:
- **12-Factor App**: Config via environment
- **Type Safety**: Pydantic validation
- **Hierarchy**: Override precedence (YAML → Env → CLI)

### 7. Utilities (`src/indian_stt/utils/`)

**Purpose**: Cross-cutting utilities.

#### Components:

- **`audio_io.py`**: Audio loading/saving
- **`logging.py`**: Structured logging
- **`timing.py`**: Performance measurement

## Design Patterns Used

1. **Singleton**: Model caching, registry instances
2. **Factory**: Model loader, dataset loader
3. **Strategy**: Decoders, schedulers
4. **Observer**: Training callbacks
5. **Builder**: Configuration construction
6. **Template Method**: Training loop
7. **Dependency Injection**: FastAPI dependencies

## Extension Points

### Adding a New Language

1. Update `config/default.yaml`:
   ```yaml
   languages:
     kn:
       code: "kn"
       name: "Kannada"
       model: "ai4bharat/indicwav2vec"
   ```

2. Add language-specific normalization if needed

### Adding a New Model

1. Implement model class in `core/models.py`:
   ```python
   class CustomModel(ASRModel):
       def load(self): ...
       def transcribe(self, audio, sr): ...
   ```

2. Update `ModelLoader._detect_model_type()`

3. Register in configuration

### Adding a New Dataset

1. Implement dataset class in `data/datasets.py`:
   ```python
   class CustomDataset(ASRDataset):
       @classmethod
       def from_manifest(cls, ...): ...
   ```

2. Update `get_dataset()` factory function

### Adding a New Decoder

1. Implement decoder in `core/decoding.py`:
   ```python
   class CustomDecoder(Decoder):
       def decode(self, logits, processor): ...
   ```

2. Update `get_decoder()` factory function

## Performance Considerations

### Model Caching

- Models cached per (model_name, device)
- Lazy loading on first use
- Memory management for limited resources

### Batch Processing

- Efficient batching for multiple files
- Padding to handle variable lengths
- Optional batching in API layer

### Streaming

- Buffer management for real-time
- Configurable chunk sizes
- VAD for silence skipping

### Mixed Precision

- FP16/BF16 for GPU acceleration
- Gradient scaling for stability
- 2x speedup typical

## Scalability

### Horizontal Scaling

- Stateless API design
- External model cache (S3/NFS)
- Load balancer compatible

### Vertical Scaling

- GPU utilization
- Batch processing
- Model quantization

### Monitoring

- Health check endpoints
- Prometheus-compatible metrics
- Structured logging

## Security Considerations

- API key authentication hooks
- Rate limiting support
- Input validation (file size, format)
- CORS configuration
- No data retention by default

## Testing Strategy

- **Unit Tests**: Core logic, utilities
- **Integration Tests**: API endpoints, workflows
- **Mocking**: External dependencies (models)
- **Coverage Target**: >80%

## Deployment Options

1. **Development**: Direct Python execution
2. **Production**: Docker containers (CPU/GPU)
3. **Cloud**: Kubernetes, AWS ECS, Azure ACI
4. **Edge**: Quantized models on edge devices

## Future Enhancements

- **Language Model Integration**: Better accuracy
- **Diarization**: Speaker identification
- **Punctuation**: Automatic punctuation
- **Streaming ASR**: Lower latency
- **Model Quantization**: Edge deployment
- **Distributed Training**: Multi-GPU/multi-node
