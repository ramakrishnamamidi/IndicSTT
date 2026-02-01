"""Unit tests for configuration."""

from pathlib import Path

import pytest

from indian_stt.config.settings import (
    InferenceConfig,
    ModelConfig,
    Settings,
    TrainingConfig,
)


class TestModelConfig:
    """Tests for ModelConfig."""
    
    def test_default_values(self):
        """Test default configuration values."""
        config = ModelConfig()
        assert config.name == "ai4bharat/indicwav2vec"
        assert config.torch_dtype == "float32"
        assert config.use_flash_attention is False


class TestInferenceConfig:
    """Tests for InferenceConfig."""
    
    def test_default_values(self):
        """Test default inference config."""
        config = InferenceConfig()
        assert config.device == "auto"
        assert config.batch_size == 1
        assert config.beam_size == 5
        assert config.use_vad is True
    
    def test_validation(self):
        """Test config validation."""
        # Valid config
        config = InferenceConfig(beam_size=10)
        assert config.beam_size == 10
        
        # Invalid beam_size (should fail)
        with pytest.raises(Exception):
            InferenceConfig(beam_size=0)


class TestTrainingConfig:
    """Tests for TrainingConfig."""
    
    def test_default_values(self):
        """Test default training config."""
        config = TrainingConfig()
        assert config.num_epochs == 10
        assert config.batch_size == 16
        assert config.learning_rate == 3e-4
        assert config.mixed_precision == "fp16"


class TestSettings:
    """Tests for Settings."""
    
    def test_default_settings(self):
        """Test default settings."""
        settings = Settings()
        assert settings.default_language == "hi"
        assert isinstance(settings.model, ModelConfig)
        assert isinstance(settings.inference, InferenceConfig)
        assert isinstance(settings.training, TrainingConfig)
    
    def test_language_registry(self):
        """Test language configuration."""
        settings = Settings()
        assert "hi" in settings.languages
        assert settings.languages["hi"].name == "Hindi"
