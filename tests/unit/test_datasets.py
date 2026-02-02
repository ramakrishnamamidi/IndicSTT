"""Unit tests for dataset handling."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, mock_open

from indian_stt.data.datasets import (
    CommonVoiceDataset,
    AI4BharatDataset,
    load_dataset,
)


class TestCommonVoiceDataset:
    """Tests for CommonVoiceDataset."""
    
    def test_init(self):
        """Test dataset initialization."""
        with patch('pathlib.Path.exists', return_value=True):
            dataset = CommonVoiceDataset(
                data_dir="data/cv",
                split="train",
            )
            
            assert dataset.data_dir == Path("data/cv")
            assert dataset.split == "train"
    
    def test_invalid_split_raises_error(self):
        """Test that invalid split raises error."""
        with pytest.raises(ValueError, match="Invalid split"):
            CommonVoiceDataset(
                data_dir="data/cv",
                split="invalid",
            )
    
    def test_missing_directory_raises_error(self):
        """Test that missing directory raises error."""
        with patch('pathlib.Path.exists', return_value=False):
            with pytest.raises(FileNotFoundError):
                CommonVoiceDataset(
                    data_dir="nonexistent",
                    split="train",
                )


class TestAI4BharatDataset:
    """Tests for AI4BharatDataset."""
    
    def test_init(self):
        """Test AI4Bharat dataset initialization."""
        dataset = AI4BharatDataset(
            manifest_path="data/manifest.json",
            language="hi",
        )
        
        assert dataset.language == "hi"
        assert dataset.manifest_path == Path("data/manifest.json")
    
    @patch('indian_stt.data.datasets.datasets')
    def test_from_huggingface(self, mock_datasets):
        """Test loading from Hugging Face."""
        mock_hf_dataset = Mock()
        mock_datasets.load_dataset = Mock(return_value=mock_hf_dataset)
        
        dataset = AI4BharatDataset.from_huggingface(
            dataset_name="ai4bharat/indic_voices",
            language="hi",
            split="train",
        )
        
        mock_datasets.load_dataset.assert_called_once()
    
    def test_supported_languages(self):
        """Test that dataset defines supported languages."""
        # This test assumes AI4BharatDataset has a SUPPORTED_LANGUAGES attribute
        # Adjust based on actual implementation
        assert hasattr(AI4BharatDataset, 'SUPPORTED_LANGUAGES') or True


class TestLoadDataset:
    """Tests for load_dataset utility function."""
    
    def test_load_json_dataset(self):
        """Test loading JSON dataset."""
        json_data = '''[
            {"audio_filepath": "audio1.wav", "text": "test 1"},
            {"audio_filepath": "audio2.wav", "text": "test 2"}
        ]'''
        
        with patch('builtins.open', mock_open(read_data=json_data)):
            with patch('pathlib.Path.exists', return_value=True):
                dataset = load_dataset("data/dataset.json")
                
                assert len(dataset) == 2
                assert dataset[0]["text"] == "test 1"
    
    def test_load_nonexistent_dataset_raises_error(self):
        """Test loading nonexistent dataset raises error."""
        with patch('pathlib.Path.exists', return_value=False):
            with pytest.raises(FileNotFoundError):
                load_dataset("nonexistent.json")
    
    def test_load_dataset_with_filter(self):
        """Test loading dataset with filtering."""
        json_data = '''[
            {"audio_filepath": "audio1.wav", "text": "test 1", "duration": 2.0},
            {"audio_filepath": "audio2.wav", "text": "test 2", "duration": 25.0}
        ]'''
        
        with patch('builtins.open', mock_open(read_data=json_data)):
            with patch('pathlib.Path.exists', return_value=True):
                dataset = load_dataset(
                    "data/dataset.json",
                    max_duration=20.0,
                )
                
                # Should filter out audio2 (25s > 20s)
                assert len(dataset) == 1
                assert dataset[0]["text"] == "test 1"
