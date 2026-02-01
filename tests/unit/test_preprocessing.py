"""Unit tests for audio preprocessing."""

import numpy as np
import pytest

from indian_stt.data.preprocessing import AudioPreprocessor


class TestAudioPreprocessor:
    """Tests for AudioPreprocessor."""
    
    def test_init(self):
        """Test preprocessor initialization."""
        preprocessor = AudioPreprocessor(
            target_sr=16000,
            normalize=True,
            trim_silence=True,
        )
        assert preprocessor.target_sr == 16000
        assert preprocessor.normalize is True
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        preprocessor = AudioPreprocessor(normalize=True)
        
        # Create test audio
        audio = np.random.randn(16000) * 0.5
        
        # Normalize
        normalized = preprocessor._normalize_audio(audio)
        
        # Check that output is clipped to [-1, 1]
        assert normalized.max() <= 1.0
        assert normalized.min() >= -1.0
    
    def test_chunk_audio(self):
        """Test audio chunking."""
        preprocessor = AudioPreprocessor()
        
        # Create 10 second audio
        audio = np.random.randn(160000)
        
        # Chunk into 3 second segments with 1 second stride
        chunks = preprocessor.chunk_audio(
            audio,
            sr=16000,
            chunk_length_s=3.0,
            stride_length_s=1.0,
        )
        
        # Should have multiple chunks
        assert len(chunks) > 1
        
        # Each chunk should be 3 seconds (48000 samples)
        for chunk in chunks:
            assert len(chunk) == 48000
