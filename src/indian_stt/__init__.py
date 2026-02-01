"""
Indian Speech-to-Text (IndicSTT)
==================================

A production-grade, open-source Indian Speech-to-Text system with multi-language support.

Main components:
- core: Model loading, inference, decoding, language handling
- data: Dataset loaders, preprocessing, augmentation
- training: Training loops, evaluation, checkpointing
- serving: FastAPI service with REST and WebSocket endpoints
- cli: Command-line interface
"""

__version__ = "0.1.0"
__author__ = "IndicSTT Contributors"
__license__ = "MIT"

from indian_stt.core.inference import TranscriptionEngine
from indian_stt.core.language_registry import LanguageRegistry, ModelRegistry

__all__ = [
    "TranscriptionEngine",
    "LanguageRegistry",
    "ModelRegistry",
    "__version__",
]
