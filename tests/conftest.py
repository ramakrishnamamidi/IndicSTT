"""Pytest configuration and fixtures."""

import pytest
import numpy as np
from pathlib import Path


@pytest.fixture
def sample_audio_data():
    """Create sample audio data for testing."""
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


@pytest.fixture
def sample_audio_short():
    """Create short audio sample (0.5 seconds)."""
    sample_rate = 16000
    duration = 0.5
    audio = np.random.randn(int(sample_rate * duration)).astype(np.float32)
    return audio, sample_rate


@pytest.fixture
def sample_audio_long():
    """Create longer audio sample (5 seconds)."""
    sample_rate = 16000
    duration = 5.0
    audio = np.random.randn(int(sample_rate * duration)).astype(np.float32)
    return audio, sample_rate


@pytest.fixture
def sample_audio_silent():
    """Create silent audio for testing."""
    sample_rate = 16000
    duration = 1.0
    audio = np.zeros(int(sample_rate * duration), dtype=np.float32)
    return audio, sample_rate


@pytest.fixture
def temp_audio_files(tmp_path, sample_audio_data):
    """Create multiple temporary audio files for batch testing."""
    import soundfile as sf
    
    audio, sr = sample_audio_data
    files = []
    
    for i in range(3):
        audio_path = tmp_path / f"test_audio_{i}.wav"
        sf.write(str(audio_path), audio, sr)
        files.append(audio_path)
    
    return files


@pytest.fixture
def mock_model_config():
    """Create mock model configuration."""
    from indian_stt.config.settings import ModelConfig
    
    return ModelConfig(
        name="test/model",
        cache_dir=None,
        torch_dtype="float32",
    )


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    from unittest.mock import Mock
    from indian_stt.config.settings import Settings
    
    settings = Mock(spec=Settings)
    settings.default_language = "hi"
    settings.inference = Mock()
    settings.inference.device = "cpu"
    settings.inference.use_vad = False
    settings.inference.batch_size = 1
    settings.inference.beam_size = 5
    settings.model = Mock()
    settings.model.cache_dir = None
    settings.model.torch_dtype = "float32"
    settings.languages = {
        "hi": Mock(code="hi", name="Hindi", model="test/hindi-model"),
        "te": Mock(code="te", name="Telugu", model="test/telugu-model"),
        "ta": Mock(code="ta", name="Tamil", model="test/tamil-model"),
    }
    
    return settings


@pytest.fixture
def sample_transcription_result():
    """Create sample transcription result for testing."""
    from indian_stt.core.inference import TranscriptionResult
    
    return TranscriptionResult(
        text="This is a test transcription",
        language="hi",
        duration=2.5,
        processing_time=0.5,
        confidence=0.95,
    )
