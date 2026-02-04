"""Unit tests for language registry."""

import pytest

from indian_stt.config.settings import LanguageConfig, Settings
from indian_stt.core.language_registry import LanguageRegistry, ModelRegistry


@pytest.fixture
def settings_with_languages():
    """Create settings with sample languages configured."""
    return Settings(
        languages={
            "hi": LanguageConfig(
                code="hi",
                name="Hindi",
                model="ai4bharat/indicwav2vec-hindi"
            ),
            "te": LanguageConfig(
                code="te",
                name="Telugu",
                model="ai4bharat/indicwav2vec-telugu"
            ),
            "ta": LanguageConfig(
                code="ta",
                name="Tamil",
                model="ai4bharat/indicwav2vec-tamil"
            ),
        }
    )


class TestLanguageRegistry:
    """Tests for LanguageRegistry."""
    
    def test_init(self, settings_with_languages):
        """Test registry initialization."""
        registry = LanguageRegistry(settings_with_languages)
        
        # Should have loaded languages from settings
        assert len(registry.list_languages()) > 0
        assert "hi" in registry.list_languages()
    
    def test_get_language(self, settings_with_languages):
        """Test getting language config."""
        registry = LanguageRegistry(settings_with_languages)
        
        # Get Hindi config
        hindi = registry.get_language("hi")
        assert hindi.code == "hi"
        assert hindi.name == "Hindi"
    
    def test_invalid_language(self, settings_with_languages):
        """Test getting invalid language raises error."""
        registry = LanguageRegistry(settings_with_languages)
        
        with pytest.raises(ValueError):
            registry.get_language("invalid")
    
    def test_register_language(self, settings_with_languages):
        """Test registering new language."""
        registry = LanguageRegistry(settings_with_languages)
        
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
    
    def test_init(self, settings_with_languages):
        """Test model registry initialization."""
        registry = ModelRegistry(settings=settings_with_languages)
        
        # Should have models from language configs
        assert registry.get_model_for_language("hi") is not None
    
    def test_get_model_for_language(self, settings_with_languages):
        """Test getting model for language."""
        registry = ModelRegistry(settings=settings_with_languages)
        
        # Get default model for Hindi
        model = registry.get_model_for_language("hi")
        assert model is not None
        assert isinstance(model, str)
    
    def test_register_model(self, settings_with_languages):
        """Test registering custom model."""
        registry = ModelRegistry(settings=settings_with_languages)
        
        # Register custom model
        registry.register_model("hi", "custom", "custom/model/path")
        
        # Should be able to get it
        models = registry.list_models_for_language("hi")
        assert "custom/model/path" in models
