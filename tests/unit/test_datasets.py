"""Unit tests for dataset handling."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, mock_open

from indian_stt.data.datasets import ASRDataset


class TestASRDataset:
    """Tests for ASRDataset."""
    
    def test_init(self):
        """Test dataset initialization."""
        audio_paths = ["audio1.wav", "audio2.wav"]
        transcripts = ["test 1", "test 2"]
        
        dataset = ASRDataset(
            audio_paths=audio_paths,
            transcripts=transcripts,
            target_sr=16000,
        )
        
        assert len(dataset) == 2
        assert dataset.target_sr == 16000
    
    def test_len(self):
        """Test dataset length."""
        audio_paths = ["audio1.wav", "audio2.wav", "audio3.wav"]
        transcripts = ["test 1", "test 2", "test 3"]
        
        dataset = ASRDataset(
            audio_paths=audio_paths,
            transcripts=transcripts,
        )
        
        assert len(dataset) == 3
    
    def test_mismatched_lengths_raises_error(self):
        """Test that mismatched audio/transcript lengths raise error."""
        audio_paths = ["audio1.wav", "audio2.wav"]
        transcripts = ["test 1"]  # Only one transcript
        
        with pytest.raises(ValueError):
            ASRDataset(
                audio_paths=audio_paths,
                transcripts=transcripts,
            )
    
    def test_empty_dataset(self):
        """Test creating empty dataset."""
        dataset = ASRDataset(
            audio_paths=[],
            transcripts=[],
        )
        
        assert len(dataset) == 0
    
    def test_dataset_with_transform(self):
        """Test dataset with custom transform."""
        audio_paths = ["audio1.wav"]
        transcripts = ["test"]
        
        def custom_transform(audio, sr):
            # Simple identity transform
            return audio
        
        dataset = ASRDataset(
            audio_paths=audio_paths,
            transcripts=transcripts,
            transform=custom_transform,
        )
        
        assert dataset.transform is not None
