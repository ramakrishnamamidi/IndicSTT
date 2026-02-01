"""Unit tests for language registry."""

import pytest

from indian_stt.config.settings import LanguageConfig, Settings
from indian_stt.core.language_registry import LanguageRegistry, ModelRegistry


class TestLanguageRegistry:
    """Tests for LanguageRegistry."""
    
    def test_init(self):
        """Test registry initialization."""
        settings = Settings()
        registry = LanguageRegistry(settings)
        
        # Should have loaded languages from settings
        assert len(registry.list_languages()) > 0
        assert "hi" in registry.list_languages()
    
    def test_get_language(self):
        """Test getting language config."""
        settings = Settings()
        registry = LanguageRegistry(settings)
        
        # Get Hindi config
        hindi = registry.get_language("hi")
        assert hindi.code == "hi"
        assert hindi.name == "Hindi"
    
    def test_invalid_language(self):
        """Test getting invalid language raises error."""
        settings = Settings()
        registry = LanguageRegistry(settings)
        
        with pytest.raises(ValueError):
            registry.get_language("invalid")
    
    def test_register_language(self):
        """Test registering new language."""
        settings = Settings()
        registry = LanguageRegistry(settings)
        
        # Register new language
        lang_config = LanguageConfig(
            code="pa",
            name="Punjabi",
            model="test/model",
        )
        registry.register_language("pa", lang_config)
        
        # Should be registered
        assert "pa" in registry.list_languages()


class TestModelRegistry:
    """Tests for ModelRegistry."""
    
    def test_init(self):
        """Test model registry initialization."""
        settings = Settings()
        registry = ModelRegistry(settings=settings)
        
        # Should have models from language configs
        assert registry.get_model_for_language("hi") is not None
    
    def test_get_model_for_language(self):
        """Test getting model for language."""
        settings = Settings()
        registry = ModelRegistry(settings=settings)
        
        # Get default model for Hindi
        model = registry.get_model_for_language("hi")
        assert model is not None
        assert isinstance(model, str)
    
    def test_register_model(self):
        """Test registering custom model."""
        settings = Settings()
        registry = ModelRegistry(settings=settings)
        
        # Register custom model
        registry.register_model("hi", "custom", "custom/model/path")
        
        # Should be able to get it
        models = registry.list_models_for_language("hi")
        assert "custom/model/path" in models
