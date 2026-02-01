"""
Model loading and management for Indian STT system.

Supports multiple model architectures:
- Wav2Vec2-based models (AI4Bharat IndicWav2Vec, Vakyansh)
- Whisper-based models
- Conformer-based models

Models are cached and loaded lazily with singleton pattern per (model, device).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
from transformers import (
    AutoModelForCTC,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from indian_stt.config.settings import ModelConfig
from indian_stt.utils.logging import LoggerMixin, get_logger

logger = get_logger(__name__)


class ASRModel(ABC, LoggerMixin):
    """Abstract base class for ASR models."""
    
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize ASR model.
        
        Args:
            model_name: Model identifier or path
            device: Device to load model on
            torch_dtype: Model precision
        """
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.model: Optional[Any] = None
        self.processor: Optional[Any] = None
    
    @abstractmethod
    def load(self) -> None:
        """Load model and processor."""
        pass
    
    @abstractmethod
    def transcribe(
        self,
        audio: torch.Tensor,
        sampling_rate: int,
        **kwargs: Any,
    ) -> str:
        """
        Transcribe audio.
        
        Args:
            audio: Audio tensor
            sampling_rate: Audio sample rate
            **kwargs: Additional transcription parameters
            
        Returns:
            Transcription text
        """
        pass
    
    def to(self, device: str) -> "ASRModel":
        """Move model to device."""
        self.device = device
        if self.model is not None:
            self.model = self.model.to(device)
        return self
    
    def eval(self) -> "ASRModel":
        """Set model to evaluation mode."""
        if self.model is not None:
            self.model.eval()
        return self
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None and self.processor is not None


class Wav2Vec2Model(ASRModel):
    """Wav2Vec2-based ASR model (CTC)."""
    
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float32,
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(model_name, device, torch_dtype)
        self.cache_dir = cache_dir
    
    def load(self) -> None:
        """Load Wav2Vec2 model and processor."""
        self.logger.info(f"Loading Wav2Vec2 model: {self.model_name}")
        
        try:
            self.processor = Wav2Vec2Processor.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
            )
            self.model = Wav2Vec2ForCTC.from_pretrained(
                self.model_name,
                torch_dtype=self.torch_dtype,
                cache_dir=self.cache_dir,
            ).to(self.device)
            
            self.model.eval()
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    @torch.no_grad()
    def transcribe(
        self,
        audio: torch.Tensor,
        sampling_rate: int,
        return_timestamps: bool = False,
        **kwargs: Any,
    ) -> Union[str, Dict[str, Any]]:
        """
        Transcribe audio using Wav2Vec2.
        
        Args:
            audio: Audio tensor
            sampling_rate: Audio sample rate
            return_timestamps: Return word-level timestamps
            **kwargs: Additional parameters
            
        Returns:
            Transcription text or dict with text and timestamps
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Process audio
        inputs = self.processor(
            audio,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        
        input_values = inputs.input_values.to(self.device)
        
        # Get logits
        logits = self.model(input_values).logits
        
        # Decode
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]
        
        if return_timestamps:
            # TODO: Implement timestamp extraction
            return {
                "text": transcription,
                "timestamps": [],
            }
        
        return transcription


class WhisperModel(ASRModel):
    """Whisper-based ASR model (Seq2Seq)."""
    
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float32,
        cache_dir: Optional[Path] = None,
        language: Optional[str] = None,
    ) -> None:
        super().__init__(model_name, device, torch_dtype)
        self.cache_dir = cache_dir
        self.language = language
    
    def load(self) -> None:
        """Load Whisper model and processor."""
        self.logger.info(f"Loading Whisper model: {self.model_name}")
        
        try:
            self.processor = WhisperProcessor.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
            )
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=self.torch_dtype,
                cache_dir=self.cache_dir,
            ).to(self.device)
            
            self.model.eval()
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    @torch.no_grad()
    def transcribe(
        self,
        audio: torch.Tensor,
        sampling_rate: int,
        language: Optional[str] = None,
        task: str = "transcribe",
        **kwargs: Any,
    ) -> str:
        """
        Transcribe audio using Whisper.
        
        Args:
            audio: Audio tensor
            sampling_rate: Audio sample rate
            language: Language code
            task: Task type ('transcribe' or 'translate')
            **kwargs: Additional parameters
            
        Returns:
            Transcription text
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Process audio
        inputs = self.processor(
            audio,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        )
        
        input_features = inputs.input_features.to(self.device)
        
        # Generate
        lang = language or self.language
        forced_decoder_ids = None
        if lang:
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=lang,
                task=task,
            )
        
        predicted_ids = self.model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            **kwargs,
        )
        
        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )[0]
        
        return transcription


class ModelLoader:
    """
    Factory for loading ASR models.
    
    Implements singleton pattern to cache loaded models per (model_name, device).
    """
    
    _cache: Dict[tuple[str, str], ASRModel] = {}
    
    @classmethod
    def load_model(
        cls,
        model_config: ModelConfig,
        device: Optional[str] = None,
        model_type: str = "auto",
    ) -> ASRModel:
        """
        Load ASR model with caching.
        
        Args:
            model_config: Model configuration
            device: Device to load model on (overrides config)
            model_type: Model type ('wav2vec2', 'whisper', 'auto')
            
        Returns:
            Loaded ASR model
        """
        device = device or "cuda" if torch.cuda.is_available() else "cpu"
        cache_key = (model_config.name, device)
        
        # Return cached model if available
        if cache_key in cls._cache:
            logger.info(f"Using cached model: {model_config.name} on {device}")
            return cls._cache[cache_key]
        
        # Determine model type
        if model_type == "auto":
            model_type = cls._detect_model_type(model_config.name)
        
        # Map torch_dtype string to torch.dtype
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(model_config.torch_dtype, torch.float32)
        
        # Load model
        logger.info(f"Loading {model_type} model: {model_config.name}")
        
        if model_type == "wav2vec2":
            model = Wav2Vec2Model(
                model_name=model_config.name,
                device=device,
                torch_dtype=torch_dtype,
                cache_dir=model_config.cache_dir,
            )
        elif model_type == "whisper":
            model = WhisperModel(
                model_name=model_config.name,
                device=device,
                torch_dtype=torch_dtype,
                cache_dir=model_config.cache_dir,
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        model.load()
        
        # Cache model
        cls._cache[cache_key] = model
        
        return model
    
    @staticmethod
    def _detect_model_type(model_name: str) -> str:
        """
        Detect model type from model name.
        
        Args:
            model_name: Model identifier
            
        Returns:
            Model type ('wav2vec2', 'whisper', etc.)
        """
        model_name_lower = model_name.lower()
        
        if "wav2vec" in model_name_lower or "indicwav2vec" in model_name_lower:
            return "wav2vec2"
        elif "whisper" in model_name_lower:
            return "whisper"
        elif "conformer" in model_name_lower:
            return "wav2vec2"  # Often CTC-based
        else:
            # Default to wav2vec2 for Indic models
            logger.warning(
                f"Could not detect model type for {model_name}, defaulting to wav2vec2"
            )
            return "wav2vec2"
    
    @classmethod
    def clear_cache(cls) -> None:
        """Clear model cache."""
        logger.info("Clearing model cache")
        cls._cache.clear()
