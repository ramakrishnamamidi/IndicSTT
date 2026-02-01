#!/bin/bash
# Script to download and cache models

set -e

echo "Downloading Indian STT models..."

# Default cache directory
CACHE_DIR="${CACHE_DIR:-./models}"

# Create cache directory
mkdir -p "$CACHE_DIR"

# Download AI4Bharat IndicWav2Vec model (default)
echo "Downloading AI4Bharat IndicWav2Vec..."
python -c "
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
model_name = 'ai4bharat/indicwav2vec'
cache_dir = '$CACHE_DIR'
print(f'Downloading {model_name} to {cache_dir}...')
processor = Wav2Vec2Processor.from_pretrained(model_name, cache_dir=cache_dir)
model = Wav2Vec2ForCTC.from_pretrained(model_name, cache_dir=cache_dir)
print('Download complete!')
"

echo "Models downloaded successfully to $CACHE_DIR"
