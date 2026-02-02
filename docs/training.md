# Training Guide

This guide covers how to train custom ASR models for Indian languages using IndicSTT.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Dataset Preparation](#dataset-preparation)
- [Training Configuration](#training-configuration)
- [Training Process](#training-process)
- [Model Evaluation](#model-evaluation)
- [Fine-tuning Pre-trained Models](#fine-tuning-pre-trained-models)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

## Prerequisites

### Hardware Requirements

**Minimum:**
- CPU: 8 cores
- RAM: 16GB
- Storage: 50GB free space

**Recommended for Training:**
- GPU: NVIDIA GPU with 16GB+ VRAM (RTX 3090, A100, etc.)
- CPU: 16+ cores
- RAM: 32GB+
- Storage: 100GB+ SSD

### Software Requirements

```bash
# Install with training dependencies
pip install -e ".[training]"

# Or with conda
conda env create -f environment.yml
conda activate indian-stt
```

### Additional Dependencies

```bash
# For dataset processing
pip install datasets soundfile librosa

# For experiment tracking (optional)
pip install wandb  # Weights & Biases
pip install tensorboard  # TensorBoard
```

## Dataset Preparation

### Supported Dataset Formats

IndicSTT supports several dataset formats:

#### 1. Common Voice Format

```
data/
├── train.tsv
├── dev.tsv
├── test.tsv
└── clips/
    ├── audio1.mp3
    ├── audio2.mp3
    └── ...
```

#### 2. AI4Bharat Format

```json
[
  {
    "audio_filepath": "path/to/audio1.wav",
    "text": "transcript text here",
    "duration": 3.5
  },
  {
    "audio_filepath": "path/to/audio2.wav",
    "text": "another transcript",
    "duration": 2.8
  }
]
```

#### 3. Custom JSON Format

```json
{
  "data": [
    {
      "audio": "path/to/audio.wav",
      "transcript": "text transcript",
      "language": "hi",
      "speaker_id": "speaker_001"
    }
  ]
}
```

### Preparing Your Dataset

#### Using Common Voice

```bash
# Download Common Voice dataset
# Visit: https://commonvoice.mozilla.org/

# Extract and organize
mkdir -p data/common_voice_hi
cd data/common_voice_hi
tar -xvf cv-corpus-*.tar.gz

# Verify structure
python -c "from indian_stt.data.datasets import CommonVoiceDataset; \
           ds = CommonVoiceDataset('data/common_voice_hi', 'train'); \
           print(f'Dataset size: {len(ds)}')"
```

#### Using AI4Bharat Datasets

```python
from indian_stt.data.datasets import AI4BharatDataset

# Load from Hugging Face
dataset = AI4BharatDataset.from_huggingface(
    "ai4bharat/indic_voices",
    language="hi",
    split="train"
)
```

#### Creating Custom Dataset

```python
from pathlib import Path
import json

# Prepare data
data = []
audio_dir = Path("my_audio_files")

for audio_file in audio_dir.glob("*.wav"):
    # Read corresponding transcript
    transcript_file = audio_file.with_suffix(".txt")
    transcript = transcript_file.read_text().strip()
    
    data.append({
        "audio_filepath": str(audio_file),
        "text": transcript,
        "duration": get_audio_duration(audio_file)  # Implement this
    })

# Save as JSON
with open("data/my_dataset.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
```

### Data Preprocessing

```python
from indian_stt.data.preprocessing import AudioPreprocessor

preprocessor = AudioPreprocessor(
    target_sample_rate=16000,
    normalize=True,
    trim_silence=True
)

# Preprocess single file
audio = preprocessor.process_file("audio.wav")

# Batch preprocessing
preprocessor.batch_process(
    input_dir="data/raw",
    output_dir="data/processed",
    num_workers=4
)
```

### Data Augmentation

```python
from indian_stt.data.augmentation import AudioAugmentation

augmenter = AudioAugmentation(
    noise_prob=0.3,
    speed_perturb_prob=0.3,
    volume_perturb_prob=0.2
)

# Apply augmentation during training
augmented_audio = augmenter.apply(audio)
```

## Training Configuration

### Basic Configuration

Create a training configuration file `configs/hindi_training.yaml`:

```yaml
# Model configuration
model:
  name: "vasista22/whisper-hindi-large-v2"
  cache_dir: "./models"
  torch_dtype: "float16"
  freeze_encoder: false  # Set to true for faster fine-tuning

# Training hyperparameters
training:
  output_dir: "./checkpoints/hindi_model"
  num_epochs: 10
  batch_size: 16
  eval_batch_size: 32
  learning_rate: 3e-5
  warmup_steps: 500
  weight_decay: 0.01
  gradient_accumulation_steps: 2
  max_grad_norm: 1.0
  mixed_precision: "fp16"
  
  # Evaluation
  eval_steps: 500
  save_steps: 500
  logging_steps: 10
  
  # Experiment tracking
  use_wandb: true
  wandb_project: "indic-stt"
  wandb_run_name: "hindi-whisper-finetune"

# Data configuration
data:
  train_manifest: "data/train.json"
  val_manifest: "data/val.json"
  test_manifest: "data/test.json"
  max_duration: 20.0  # Maximum audio duration in seconds
  min_duration: 0.5
  num_workers: 4
  pin_memory: true

# Augmentation
augmentation:
  enabled: true
  noise_prob: 0.3
  speed_perturb: [0.9, 1.0, 1.1]
  volume_perturb: [0.8, 1.2]

# Language
language: "hi"
```

### Advanced Configuration

For production models with better quality:

```yaml
model:
  name: "openai/whisper-large-v3"
  torch_dtype: "bfloat16"  # Better precision on Ampere GPUs
  use_flash_attention: true  # Faster training

training:
  num_epochs: 20
  batch_size: 8
  gradient_accumulation_steps: 4  # Effective batch size = 32
  learning_rate: 1e-5
  warmup_ratio: 0.1
  lr_scheduler: "cosine"
  early_stopping_patience: 3
  
  # Advanced optimization
  optimizer: "adamw"
  adam_beta1: 0.9
  adam_beta2: 0.999
  adam_epsilon: 1e-8
  
  # Gradient checkpointing for memory efficiency
  gradient_checkpointing: true
```

## Training Process

### Starting Training

```bash
# Basic training
python -m indian_stt.training.train \
  --config configs/hindi_training.yaml

# Training with custom parameters
python -m indian_stt.training.train \
  --config configs/hindi_training.yaml \
  --output_dir checkpoints/my_model \
  --batch_size 8 \
  --learning_rate 1e-5

# Resume from checkpoint
python -m indian_stt.training.train \
  --config configs/hindi_training.yaml \
  --resume_from_checkpoint checkpoints/hindi_model/checkpoint-1000
```

### Multi-GPU Training

```bash
# Using PyTorch DDP
torchrun --nproc_per_node=4 \
  -m indian_stt.training.train \
  --config configs/hindi_training.yaml

# Using DeepSpeed (for large models)
deepspeed -m indian_stt.training.train \
  --config configs/hindi_training.yaml \
  --deepspeed_config configs/deepspeed_config.json
```

### Monitoring Training

#### Using TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir checkpoints/hindi_model/logs

# View at http://localhost:6006
```

#### Using Weights & Biases

```python
# Configure in training config
training:
  use_wandb: true
  wandb_project: "indic-stt"
  wandb_entity: "your-team"
  wandb_run_name: "experiment-name"
```

Visit your W&B dashboard to monitor:
- Training/validation loss
- WER and CER metrics
- Learning rate schedule
- GPU utilization
- Sample predictions

### Training Logs

Monitor training progress:

```bash
# Follow training logs
tail -f checkpoints/hindi_model/train.log

# Check latest metrics
cat checkpoints/hindi_model/metrics.json
```

## Model Evaluation

### Evaluate on Test Set

```bash
# Evaluate trained model
python -m indian_stt.training.eval \
  --model checkpoints/hindi_model/best_model.pt \
  --data data/test.json \
  --language hi \
  --output_file results/evaluation.json

# Evaluate with beam search
python -m indian_stt.training.eval \
  --model checkpoints/hindi_model/best_model.pt \
  --data data/test.json \
  --language hi \
  --beam_size 10 \
  --output_file results/evaluation_beam10.json
```

### Evaluation Script

```python
from indian_stt.training.eval import evaluate_model, compute_wer, compute_cer
from indian_stt.core.inference import TranscriptionEngine
from indian_stt.data.datasets import load_dataset

# Load model
engine = TranscriptionEngine(model_path="checkpoints/hindi_model/best_model.pt")

# Load test data
test_data = load_dataset("data/test.json")

predictions = []
references = []

for sample in test_data:
    result = engine.transcribe_file(sample["audio"], language="hi")
    predictions.append(result.text)
    references.append(sample["transcript"])

# Compute metrics
wer_score = compute_wer(predictions, references)
cer_score = compute_cer(predictions, references)

print(f"WER: {wer_score:.2f}%")
print(f"CER: {cer_score:.2f}%")
```

### Cross-validation

```bash
# K-fold cross-validation
python -m indian_stt.training.cross_validate \
  --config configs/hindi_training.yaml \
  --num_folds 5 \
  --data data/full_dataset.json
```

## Fine-tuning Pre-trained Models

### Fine-tuning Whisper

```python
from indian_stt.training.train import train_model
from indian_stt.config.settings import Settings

# Load config
settings = Settings.from_yaml("configs/whisper_finetune.yaml")

# Configure fine-tuning
settings.model.name = "openai/whisper-small"
settings.model.freeze_encoder = True  # Freeze encoder, train only decoder
settings.training.learning_rate = 1e-5
settings.training.num_epochs = 5

# Start fine-tuning
train_model(settings)
```

### Fine-tuning IndicWav2Vec

```python
# Configure for IndicWav2Vec
settings.model.name = "ai4bharat/indicwav2vec"
settings.model.freeze_feature_extractor = True
settings.training.learning_rate = 3e-5
settings.training.num_epochs = 10

train_model(settings)
```

### Transfer Learning Strategies

1. **Freeze Encoder, Train Decoder** (Fastest)
   ```yaml
   model:
     freeze_encoder: true
   training:
     num_epochs: 5
     learning_rate: 1e-5
   ```

2. **Progressive Unfreezing**
   ```python
   # Epoch 1-2: Train decoder only
   # Epoch 3-5: Unfreeze last encoder layers
   # Epoch 6-10: Fine-tune entire model
   ```

3. **Full Fine-tuning** (Best Quality)
   ```yaml
   model:
     freeze_encoder: false
   training:
     num_epochs: 15
     learning_rate: 1e-6  # Lower LR for stability
   ```

## Best Practices

### Data Best Practices

1. **Dataset Quality**
   - Clean transcripts (no typos, consistent formatting)
   - Balanced speakers and accents
   - Diverse acoustic conditions
   - Minimum 10 hours for fine-tuning, 100+ hours for training from scratch

2. **Data Split**
   - Train: 80%
   - Validation: 10%
   - Test: 10%
   - Ensure no speaker overlap between splits

3. **Audio Quality**
   - Sample rate: 16kHz (standard for ASR)
   - Format: WAV or FLAC (lossless)
   - Remove background music
   - Normalize volume levels

### Training Best Practices

1. **Learning Rate**
   - Fine-tuning: 1e-5 to 3e-5
   - Training from scratch: 3e-4 to 1e-3
   - Use warmup (5-10% of total steps)
   - Cosine or linear decay

2. **Batch Size**
   - Larger is generally better (within GPU limits)
   - Use gradient accumulation for effective large batches
   - Adjust learning rate with batch size: LR × sqrt(batch_size_ratio)

3. **Regularization**
   - Weight decay: 0.01
   - Gradient clipping: 1.0
   - Dropout: 0.1 (if training from scratch)
   - Data augmentation: Speed (0.9-1.1), noise

4. **Checkpointing**
   - Save every 500-1000 steps
   - Keep top 3 checkpoints by validation WER
   - Save optimizer state for resuming

### Hardware Optimization

```yaml
# For 16GB GPU
training:
  batch_size: 8
  gradient_accumulation_steps: 2
  mixed_precision: "fp16"
  gradient_checkpointing: true

# For 24GB GPU
training:
  batch_size: 16
  gradient_accumulation_steps: 1
  mixed_precision: "fp16"

# For 40GB+ GPU
training:
  batch_size: 32
  gradient_accumulation_steps: 1
  mixed_precision: "bf16"
```

## Troubleshooting

### Common Issues

#### Out of Memory (OOM)

```yaml
# Solutions:
training:
  batch_size: 4  # Reduce batch size
  gradient_accumulation_steps: 8  # Compensate with accumulation
  gradient_checkpointing: true  # Trade compute for memory
  mixed_precision: "fp16"  # Use half precision
```

#### Loss Not Decreasing

1. Check learning rate (try 10x smaller/larger)
2. Verify data loading (print samples)
3. Check gradient flow (print gradient norms)
4. Increase warmup steps
5. Reduce batch size if too large

#### Poor Validation Performance

1. Reduce overfitting:
   - Increase weight decay
   - Add data augmentation
   - Use dropout
   - Reduce model complexity

2. Improve generalization:
   - More diverse training data
   - Longer training
   - Better data quality

#### Training Instability

```yaml
# Stabilization techniques
training:
  learning_rate: 1e-6  # Lower LR
  max_grad_norm: 0.5  # Stronger clipping
  warmup_steps: 1000  # More warmup
  mixed_precision: "fp32"  # Disable mixed precision temporarily
```

### Getting Help

- Check training logs: `checkpoints/*/train.log`
- Enable debug logging: `INDIAN_STT_LOGGING__LEVEL=DEBUG`
- File issue: [GitHub Issues](https://github.com/ramakrishnamamidi/IndicSTT/issues)
- Community: [Discussions](https://github.com/ramakrishnamamidi/IndicSTT/discussions)

## Example: Complete Training Pipeline

```bash
#!/bin/bash
# complete_training.sh - Full training pipeline

# 1. Prepare environment
conda activate indian-stt

# 2. Download and prepare data
python scripts/download_commonvoice.py --language hi --output data/cv_hi
python -m indian_stt.data.preprocessing --input data/cv_hi --output data/processed_hi

# 3. Create data splits
python -m indian_stt.data.create_splits \
  --input data/processed_hi \
  --output data/splits \
  --train_ratio 0.8 \
  --val_ratio 0.1 \
  --test_ratio 0.1

# 4. Train model
python -m indian_stt.training.train \
  --config configs/hindi_training.yaml \
  --output_dir checkpoints/hindi_v1

# 5. Evaluate
python -m indian_stt.training.eval \
  --model checkpoints/hindi_v1/best_model.pt \
  --data data/splits/test.json \
  --language hi

# 6. Export for production
python -m indian_stt.training.export \
  --checkpoint checkpoints/hindi_v1/best_model.pt \
  --output models/hindi_production.pt \
  --optimize
```

## Next Steps

- Review [Architecture Documentation](ARCHITECTURE.md) for system details
- Check [API Reference](api_usage.md) for inference usage
- See [Deployment Guide](deployment.md) for production deployment
- Explore [Contributing Guide](../CONTRIBUTING.md) to contribute models

---

**Need Help?** Join our community discussions or file an issue on GitHub!
