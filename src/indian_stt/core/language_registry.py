"""
Language and model registry for multi-language support.

Provides centralized management of language configurations and model mappings.
Each language can have its own model, tokenizer, and normalization rules.
"""

from typing import Dict, Optional

from indian_stt.config.settings import LanguageConfig, Settings, get_settings
from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class LanguageRegistry:
    """
    Registry for language configurations.
    
    Manages language-specific settings including models, tokenizers,
    and normalization rules.
    """
    
    def __init__(self, settings: Optional[Settings] = None) -> None:
        """
        Initialize language registry.
        
        Args:
            settings: Settings instance (uses global settings if None)
        """
        self._settings = settings or get_settings()
        self._languages: Dict[str, LanguageConfig] = {}
        self._load_languages()
    
    def _load_languages(self) -> None:
        """Load language configurations from settings."""
        for lang_code, lang_config in self._settings.languages.items():
            self._languages[lang_code] = lang_config
            logger.debug(f"Registered language: {lang_config.name} ({lang_code})")
    
    def get_language(self, language_code: str) -> LanguageConfig:
        """
        Get language configuration.
        
        Args:
            language_code: ISO 639-1 language code
            
        Returns:
            Language configuration
            
        Raises:
            ValueError: If language is not registered
        """
        if language_code not in self._languages:
            available = ", ".join(self._languages.keys())
            raise ValueError(
                f"Language '{language_code}' not registered. "
                f"Available languages: {available}"
            )
        return self._languages[language_code]
    
    def register_language(
        self,
        language_code: str,
        language_config: LanguageConfig,
    ) -> None:
        """
        Register a new language.
        
        Args:
            language_code: ISO 639-1 language code
            language_config: Language configuration
        """
        if language_code in self._languages:
            logger.warning(f"Overwriting existing language: {language_code}")
        
        self._languages[language_code] = language_config
        logger.info(f"Registered language: {language_config.name} ({language_code})")
    
    def list_languages(self) -> list[str]:
        """
        List all registered language codes.
        
        Returns:
            List of language codes
        """
        return list(self._languages.keys())
    
    def get_default_language(self) -> str:
        """
        Get default language code.
        
        Returns:
            Default language code
        """
        return self._settings.default_language
    
    def is_language_registered(self, language_code: str) -> bool:
        """
        Check if language is registered.
        
        Args:
            language_code: ISO 639-1 language code
            
        Returns:
            True if language is registered
        """
        return language_code in self._languages


class ModelRegistry:
    """
    Registry for model configurations.
    
    Maps (language, model_name) to model configurations and provides
    utilities for model selection.
    """
    
    def __init__(
        self,
        language_registry: Optional[LanguageRegistry] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """
        Initialize model registry.
        
        Args:
            language_registry: Language registry instance
            settings: Settings instance
        """
        self._settings = settings or get_settings()
        self._language_registry = language_registry or LanguageRegistry(settings)
        self._model_cache: Dict[tuple[str, str], str] = {}
        self._build_model_map()
    
    def _build_model_map(self) -> None:
        """Build model mapping from language configurations."""
        for lang_code in self._language_registry.list_languages():
            lang_config = self._language_registry.get_language(lang_code)
            cache_key = (lang_code, "default")
            self._model_cache[cache_key] = lang_config.model
            logger.debug(
                f"Mapped {lang_code}/default -> {lang_config.model}"
            )
    
    def get_model_for_language(
        self,
        language_code: str,
        model_name: Optional[str] = None,
    ) -> str:
        """
        Get model identifier for a language.
        
        Args:
            language_code: ISO 639-1 language code
            model_name: Specific model name (uses default if None)
            
        Returns:
            Model identifier
            
        Raises:
            ValueError: If language is not registered
        """
        if not self._language_registry.is_language_registered(language_code):
            raise ValueError(f"Language '{language_code}' not registered")
        
        # If specific model requested, return it
        if model_name:
            return model_name
        
        # Otherwise, get default model for language
        cache_key = (language_code, "default")
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]
        
        # Fallback to language config
        lang_config = self._language_registry.get_language(language_code)
        return lang_config.model
    
    def register_model(
        self,
        language_code: str,
        model_name: str,
        model_identifier: str,
    ) -> None:
        """
        Register a model for a language.
        
        Args:
            language_code: ISO 639-1 language code
            model_name: Model name (e.g., 'default', 'large', 'small')
            model_identifier: Hugging Face model ID or path
        """
        cache_key = (language_code, model_name)
        self._model_cache[cache_key] = model_identifier
        logger.info(
            f"Registered model: {language_code}/{model_name} -> {model_identifier}"
        )
    
    def list_models_for_language(self, language_code: str) -> list[str]:
        """
        List all registered models for a language.
        
        Args:
            language_code: ISO 639-1 language code
            
        Returns:
            List of model identifiers
        """
        models = []
        for (lang, _), model_id in self._model_cache.items():
            if lang == language_code:
                models.append(model_id)
        return models
    
    def get_language_registry(self) -> LanguageRegistry:
        """
        Get the associated language registry.
        
        Returns:
            Language registry instance
        """
        return self._language_registry


# Global registry instances (singleton pattern)
_language_registry: Optional[LanguageRegistry] = None
_model_registry: Optional[ModelRegistry] = None


def get_language_registry(settings: Optional[Settings] = None) -> LanguageRegistry:
    """
    Get or create global language registry.
    
    Args:
        settings: Settings instance
        
    Returns:
        Language registry instance
    """
    global _language_registry
    if _language_registry is None:
        _language_registry = LanguageRegistry(settings)
    return _language_registry


def get_model_registry(settings: Optional[Settings] = None) -> ModelRegistry:
    """
    Get or create global model registry.
    
    Args:
        settings: Settings instance
        
    Returns:
        Model registry instance
    """
    global _model_registry
    if _model_registry is None:
        lang_registry = get_language_registry(settings)
        _model_registry = ModelRegistry(lang_registry, settings)
    return _model_registry
