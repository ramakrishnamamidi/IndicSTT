#!/usr/bin/env python
"""
Script to download and cache models.

This is a Python version of download_models.sh that works on all platforms.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_stt.config.settings import ModelConfig
from indian_stt.core.models import ModelLoader


def main():
    """Download default models."""
    print("Downloading Indian STT models...")
    print()
    
    # Default cache directory
    cache_dir = Path("./models")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Models to download
    models = [
        "vasista22/whisper-hindi-large-v2",  # Hindi Whisper model
        # Add more models here if needed
    ]
    
    for model_name in models:
        print(f"Downloading: {model_name}")
        print("This may take several minutes...")
        print()
        
        try:
            model_config = ModelConfig(
                name=model_name,
                cache_dir=cache_dir,
            )
            
            # This will download and cache the model
            ModelLoader.load_model(model_config)
            
            print(f"✅ Successfully downloaded: {model_name}")
            print()
            
        except Exception as e:
            print(f"❌ Failed to download {model_name}: {e}")
            print()
    
    print(f"Models cached in: {cache_dir.absolute()}")
    print("Done!")


if __name__ == "__main__":
    main()
