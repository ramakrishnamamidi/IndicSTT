"""Unit tests for inference engine."""

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock, Mock, patch

from indian_stt.core.inference import TranscriptionEngine, TranscriptionResult
from indian_stt.config.settings import Settings


class TestTranscriptionResult:
    """Tests for TranscriptionResult."""
    
    def test_init(self):
        """Test TranscriptionResult initialization."""
        result = TranscriptionResult(
            text="Hello world",
            language="hi",
            duration=5.0,
            processing_time=1.0,
            confidence=0.95,
        )
        
        assert result.text == "Hello world"
        assert result.language == "hi"
        assert result.duration == 5.0
        assert result.processing_time == 1.0
        assert result.confidence == 0.95
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        result = TranscriptionResult(
            text="Test",
            language="hi",
            duration=1.0,
            processing_time=0.5,
        )
        
        data = result.to_dict()
        assert isinstance(data, dict)
        assert data["text"] == "Test"
        assert data["language"] == "hi"
        assert data["duration"] == 1.0
        assert data["processing_time"] == 0.5
    
    def test_str_repr(self):
        """Test string representations."""
        result = TranscriptionResult(
            text="Hello",
            language="hi",
            duration=1.0,
            processing_time=0.5,
        )
        
        assert str(result) == "Hello"
        assert "TranscriptionResult" in repr(result)
        assert "hi" in repr(result)


class TestTranscriptionEngine:
    """Tests for TranscriptionEngine."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Mock(spec=Settings)
        settings.default_language = "hi"
        settings.inference = Mock()
        settings.inference.device = "cpu"
        settings.inference.use_vad = False
        settings.model = Mock()
        settings.model.cache_dir = None
        settings.model.torch_dtype = "float32"
        return settings
    
    @pytest.fixture
    def engine(self, mock_settings):
        """Create TranscriptionEngine with mocked dependencies."""
        with patch('indian_stt.core.inference.get_language_registry'), \
             patch('indian_stt.core.inference.get_model_registry'):
            engine = TranscriptionEngine(settings=mock_settings, device="cpu")
            return engine
    
    def test_init(self, mock_settings):
        """Test engine initialization."""
        with patch('indian_stt.core.inference.get_language_registry'), \
             patch('indian_stt.core.inference.get_model_registry'):
            engine = TranscriptionEngine(settings=mock_settings, device="cpu")
            
            assert engine.device == "cpu"
            assert engine.settings == mock_settings
            assert engine.audio_loader is not None
    
    def test_auto_device_selection(self, mock_settings):
        """Test automatic device selection."""
        mock_settings.inference.device = "auto"
        
        with patch('indian_stt.core.inference.get_language_registry'), \
             patch('indian_stt.core.inference.get_model_registry'), \
             patch('torch.cuda.is_available', return_value=False):
            engine = TranscriptionEngine(settings=mock_settings)
            assert engine.device == "cpu"
    
    def test_list_available_languages(self, engine):
        """Test listing available languages."""
        engine.language_registry.list_languages = Mock(return_value=["hi", "te", "ta"])
        
        languages = engine.list_available_languages()
        assert isinstance(languages, list)
        assert len(languages) == 3
        assert "hi" in languages
    
    def test_get_language_info(self, engine):
        """Test getting language information."""
        mock_lang_config = Mock()
        mock_lang_config.code = "hi"
        mock_lang_config.name = "Hindi"
        mock_lang_config.model = "test/model"
        
        engine.language_registry.get_language = Mock(return_value=mock_lang_config)
        
        info = engine.get_language_info("hi")
        assert info["code"] == "hi"
        assert info["name"] == "Hindi"
        assert info["model"] == "test/model"
    
    def test_transcribe_file_unsupported_language(self, engine):
        """Test transcribing with unsupported language raises error."""
        engine.language_registry.is_language_registered = Mock(return_value=False)
        
        with pytest.raises(ValueError, match="not supported"):
            engine.transcribe_file("test.wav", language="unsupported")
    
    def test_transcribe_batch(self, engine, temp_audio_file):
        """Test batch transcription."""
        # Mock transcribe_file to return results
        mock_result = TranscriptionResult(
            text="Test",
            language="hi",
            duration=1.0,
            processing_time=0.5,
        )
        
        engine.transcribe_file = Mock(return_value=mock_result)
        
        audio_files = [temp_audio_file, temp_audio_file]
        results = engine.transcribe_batch(audio_files, language="hi")
        
        assert len(results) == 2
        assert all(isinstance(r, TranscriptionResult) for r in results)
    
    def test_transcribe_batch_handles_errors(self, engine):
        """Test batch transcription handles individual file errors."""
        def mock_transcribe(path, **kwargs):
            if "error" in str(path):
                raise ValueError("Test error")
            return TranscriptionResult(
                text="Success",
                language="hi",
                duration=1.0,
                processing_time=0.5,
            )
        
        engine.transcribe_file = Mock(side_effect=mock_transcribe)
        
        audio_files = ["good.wav", "error.wav", "good2.wav"]
        results = engine.transcribe_batch(audio_files, language="hi")
        
        assert len(results) == 3
        assert "Success" in results[0].text
        assert "ERROR" in results[1].text
        assert "Success" in results[2].text
    
    def test_model_caching(self, engine):
        """Test that models are cached after first load."""
        mock_model = Mock()
        mock_model.transcribe = Mock(return_value="test")
        
        with patch('indian_stt.core.inference.ModelLoader.load_model', return_value=mock_model):
            # First call - should load
            model1 = engine._get_or_load_model("test/model")
            
            # Second call - should use cache
            model2 = engine._get_or_load_model("test/model")
            
            assert model1 is model2
            assert len(engine._model_cache) == 1


class TestTranscriptionEngineIntegration:
    """Integration tests requiring actual audio processing."""
    
    def test_transcribe_file_with_mock_model(self, temp_audio_file):
        """Test transcribing a file with mocked model."""
        # This would require full integration with models
        # Skipped for unit tests - should be in integration tests
        pytest.skip("Requires full model integration")
    
    def test_streaming_transcription(self):
        """Test streaming transcription."""
        # This would require streaming audio setup
        pytest.skip("Requires streaming audio setup")
