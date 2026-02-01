"""Pytest configuration and fixtures."""

import pytest


@pytest.fixture
def sample_audio_data():
    """Create sample audio data for testing."""
    import numpy as np
    
    # Generate 1 second of random audio at 16kHz
    sample_rate = 16000
    duration = 1.0
    audio = np.random.randn(int(sample_rate * duration)).astype(np.float32)
    
    return audio, sample_rate


@pytest.fixture
def temp_audio_file(tmp_path, sample_audio_data):
    """Create temporary audio file for testing."""
    import soundfile as sf
    
    audio, sr = sample_audio_data
    audio_path = tmp_path / "test_audio.wav"
    
    sf.write(str(audio_path), audio, sr)
    
    return audio_path
