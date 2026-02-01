"""
Main transcription engine for Indian STT system.

Provides high-level API for transcribing audio files, batches, and streams
with support for multiple languages and models.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import torch
import webrtcvad

from indian_stt.config.settings import Settings, get_settings
from indian_stt.core.decoding import get_decoder
from indian_stt.core.language_registry import get_language_registry, get_model_registry
from indian_stt.core.models import ModelLoader
from indian_stt.utils.audio_io import AudioLoader
from indian_stt.utils.logging import LoggerMixin
from indian_stt.utils.timing import Timer

# VAD for voice activity detection
try:
    import webrtcvad
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False


class TranscriptionResult:
    """Container for transcription results with metadata."""
    
    def __init__(
        self,
        text: str,
        language: str,
        duration: float,
        processing_time: float,
        confidence: Optional[float] = None,
        timestamps: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Initialize transcription result.
        
        Args:
            text: Transcribed text
            language: Language code
            duration: Audio duration in seconds
            processing_time: Processing time in seconds
            confidence: Optional confidence score
            timestamps: Optional word-level timestamps
        """
        self.text = text
        self.language = language
        self.duration = duration
        self.processing_time = processing_time
        self.confidence = confidence
        self.timestamps = timestamps
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "language": self.language,
            "duration": self.duration,
            "processing_time": self.processing_time,
            "confidence": self.confidence,
            "timestamps": self.timestamps,
        }
    
    def __str__(self) -> str:
        return self.text
    
    def __repr__(self) -> str:
        return (
            f"TranscriptionResult(text='{self.text[:50]}...', "
            f"language='{self.language}', duration={self.duration:.2f}s)"
        )


class TranscriptionEngine(LoggerMixin):
    """
    Main transcription engine.
    
    Provides methods for transcribing audio files, batches, and streams
    with support for multiple languages and models.
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialize transcription engine.
        
        Args:
            settings: Settings instance
            device: Device override ('cuda', 'cpu', or None for auto)
        """
        self.settings = settings or get_settings()
        self.device = device or self.settings.inference.device
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.language_registry = get_language_registry(self.settings)
        self.model_registry = get_model_registry(self.settings)
        
        # Audio loader
        self.audio_loader = AudioLoader(
            target_sr=16000,  # Standard for most ASR models
            mono=True,
            backend="librosa",
        )
        
        # VAD if available
        self.vad = None
        if self.settings.inference.use_vad and VAD_AVAILABLE:
            self.vad = webrtcvad.Vad(mode=3)  # Aggressive mode
            self.logger.info("VAD enabled")
        
        # Model cache
        self._model_cache: Dict[str, Any] = {}
        
        self.logger.info(f"TranscriptionEngine initialized on {self.device}")
    
    def transcribe_file(
        self,
        audio_path: Union[str, Path],
        language: Optional[str] = None,
        model_name: Optional[str] = None,
        beam_size: Optional[int] = None,
        return_timestamps: bool = False,
        **kwargs: Any,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file
            language: Language code (uses default if None)
            model_name: Model name override
            beam_size: Beam size override
            return_timestamps: Return word-level timestamps
            **kwargs: Additional transcription parameters
            
        Returns:
            TranscriptionResult with text and metadata
        """
        timer = Timer(name="transcribe_file")
        
        # Resolve language
        language = language or self.settings.default_language
        if not self.language_registry.is_language_registered(language):
            raise ValueError(f"Language '{language}' not supported")
        
        self.logger.info(f"Transcribing {audio_path} (language={language})")
        
        # Load audio
        audio, sr = self.audio_loader.load(audio_path)
        duration = len(audio) / sr
        
        # Get model
        model_id = self.model_registry.get_model_for_language(language, model_name)
        model = self._get_or_load_model(model_id)
        
        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float()
        
        # Transcribe
        if hasattr(model, 'transcribe'):
            text = model.transcribe(
                audio_tensor,
                sampling_rate=sr,
                return_timestamps=return_timestamps,
                **kwargs,
            )
        else:
            raise ValueError(f"Model {model_id} does not support transcription")
        
        processing_time = timer.stop()
        
        # Handle timestamps
        timestamps = None
        if isinstance(text, dict):
            timestamps = text.get("timestamps")
            text = text.get("text", "")
        
        result = TranscriptionResult(
            text=text,
            language=language,
            duration=duration,
            processing_time=processing_time,
            timestamps=timestamps,
        )
        
        self.logger.info(
            f"Transcription complete: {len(text)} chars, "
            f"{processing_time:.2f}s (RTF={processing_time/duration:.2f})"
        )
        
        return result
    
    def transcribe_batch(
        self,
        audio_paths: List[Union[str, Path]],
        language: Optional[str] = None,
        model_name: Optional[str] = None,
        **kwargs: Any,
    ) -> List[TranscriptionResult]:
        """
        Transcribe multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            language: Language code (uses default if None)
            model_name: Model name override
            **kwargs: Additional transcription parameters
            
        Returns:
            List of TranscriptionResult objects
        """
        self.logger.info(f"Batch transcription: {len(audio_paths)} files")
        
        results = []
        for audio_path in audio_paths:
            try:
                result = self.transcribe_file(
                    audio_path,
                    language=language,
                    model_name=model_name,
                    **kwargs,
                )
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to transcribe {audio_path}: {e}")
                # Add failed result
                results.append(
                    TranscriptionResult(
                        text=f"ERROR: {str(e)}",
                        language=language or self.settings.default_language,
                        duration=0.0,
                        processing_time=0.0,
                    )
                )
        
        return results
    
    def transcribe_stream(
        self,
        audio_chunks: Iterable[bytes],
        language: Optional[str] = None,
        model_name: Optional[str] = None,
        chunk_duration_ms: int = 1000,
        **kwargs: Any,
    ) -> Iterable[str]:
        """
        Transcribe streaming audio.
        
        Args:
            audio_chunks: Iterator of audio chunks (bytes)
            language: Language code (uses default if None)
            model_name: Model name override
            chunk_duration_ms: Duration of each chunk in milliseconds
            **kwargs: Additional transcription parameters
            
        Yields:
            Partial transcription strings
            
        Note:
            This is a simplified streaming implementation.
            For production, consider using a proper streaming ASR model
            or chunking strategy with overlap.
        """
        language = language or self.settings.default_language
        model_id = self.model_registry.get_model_for_language(language, model_name)
        model = self._get_or_load_model(model_id)
        
        self.logger.info(f"Starting streaming transcription (language={language})")
        
        buffer = b""
        chunk_count = 0
        
        for chunk in audio_chunks:
            buffer += chunk
            chunk_count += 1
            
            # Process when we have enough data
            # This is simplified - production would need proper buffering
            if len(buffer) >= 32000:  # ~1 second at 16kHz, 16-bit
                try:
                    # Convert bytes to audio
                    audio = np.frombuffer(buffer, dtype=np.int16).astype(np.float32) / 32768.0
                    audio_tensor = torch.from_numpy(audio).float()
                    
                    # Transcribe
                    text = model.transcribe(
                        audio_tensor,
                        sampling_rate=16000,
                        **kwargs,
                    )
                    
                    if isinstance(text, dict):
                        text = text.get("text", "")
                    
                    if text.strip():
                        yield text
                    
                    # Clear buffer
                    buffer = b""
                    
                except Exception as e:
                    self.logger.error(f"Error processing chunk {chunk_count}: {e}")
        
        # Process remaining buffer
        if buffer:
            try:
                audio = np.frombuffer(buffer, dtype=np.int16).astype(np.float32) / 32768.0
                audio_tensor = torch.from_numpy(audio).float()
                
                text = model.transcribe(
                    audio_tensor,
                    sampling_rate=16000,
                    **kwargs,
                )
                
                if isinstance(text, dict):
                    text = text.get("text", "")
                
                if text.strip():
                    yield text
                    
            except Exception as e:
                self.logger.error(f"Error processing final chunk: {e}")
    
    def _get_or_load_model(self, model_id: str) -> Any:
        """
        Get or load model from cache.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Loaded model
        """
        cache_key = (model_id, self.device)
        
        if cache_key not in self._model_cache:
            self.logger.info(f"Loading model: {model_id}")
            
            # Create model config
            from indian_stt.config.settings import ModelConfig
            model_config = ModelConfig(
                name=model_id,
                cache_dir=self.settings.model.cache_dir,
                torch_dtype=self.settings.model.torch_dtype,
            )
            
            # Load model
            model = ModelLoader.load_model(
                model_config=model_config,
                device=self.device,
            )
            
            self._model_cache[cache_key] = model
        
        return self._model_cache[cache_key]
    
    def list_available_languages(self) -> List[str]:
        """
        List available languages.
        
        Returns:
            List of language codes
        """
        return self.language_registry.list_languages()
    
    def get_language_info(self, language_code: str) -> Dict[str, Any]:
        """
        Get language information.
        
        Args:
            language_code: Language code
            
        Returns:
            Dictionary with language info
        """
        lang_config = self.language_registry.get_language(language_code)
        return {
            "code": lang_config.code,
            "name": lang_config.name,
            "model": lang_config.model,
        }
