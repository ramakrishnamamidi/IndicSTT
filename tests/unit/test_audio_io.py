"""Unit tests for audio I/O utilities."""

import numpy as np
import pytest

from indian_stt.utils.audio_io import AudioLoader, AudioWriter


class TestAudioLoader:
    """Tests for AudioLoader."""
    
    def test_init(self):
        """Test AudioLoader initialization."""
        loader = AudioLoader(target_sr=16000, mono=True)
        assert loader.target_sr == 16000
        assert loader.mono is True
    
    def test_supported_formats(self):
        """Test supported formats."""
        loader = AudioLoader()
        assert ".wav" in loader.SUPPORTED_FORMATS
        assert ".mp3" in loader.SUPPORTED_FORMATS
        assert ".m4a" in loader.SUPPORTED_FORMATS


class TestAudioWriter:
    """Tests for AudioWriter."""
    
    def test_init(self):
        """Test AudioWriter initialization."""
        writer = AudioWriter(backend="soundfile")
        assert writer.backend == "soundfile"
    
    def test_invalid_backend(self):
        """Test invalid backend raises error."""
        with pytest.raises(ValueError):
            AudioWriter(backend="invalid")
