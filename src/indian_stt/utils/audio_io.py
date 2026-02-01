"""
Audio I/O utilities for loading and saving audio files.

Supports multiple formats (wav, mp3, m4a, flac, ogg) with automatic
resampling and format conversion.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class AudioLoader:
    """Audio file loader with format conversion and resampling."""
    
    SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}
    
    def __init__(
        self,
        target_sr: int = 16000,
        mono: bool = True,
        backend: str = "librosa",
    ) -> None:
        """
        Initialize audio loader.
        
        Args:
            target_sr: Target sample rate for resampling
            mono: Convert to mono audio
            backend: Audio loading backend ('librosa' or 'torchaudio')
        """
        self.target_sr = target_sr
        self.mono = mono
        self.backend = backend
        
        if backend not in {"librosa", "torchaudio"}:
            raise ValueError(f"Unsupported backend: {backend}")
    
    def load(
        self,
        audio_path: Union[str, Path],
        sr: Optional[int] = None,
        offset: float = 0.0,
        duration: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate (uses target_sr if None)
            offset: Start reading after this time (in seconds)
            duration: Only load up to this duration (in seconds)
            
        Returns:
            Tuple of (audio_array, sample_rate)
            
        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If audio format is not supported
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if audio_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported audio format: {audio_path.suffix}. "
                f"Supported formats: {self.SUPPORTED_FORMATS}"
            )
        
        sr = sr or self.target_sr
        
        logger.debug(f"Loading audio: {audio_path} (backend={self.backend})")
        
        if self.backend == "librosa":
            audio, sample_rate = self._load_librosa(
                audio_path, sr=sr, offset=offset, duration=duration
            )
        else:
            audio, sample_rate = self._load_torchaudio(
                audio_path, sr=sr, offset=offset, duration=duration
            )
        
        logger.debug(
            f"Loaded audio: shape={audio.shape}, sr={sample_rate}, "
            f"duration={len(audio) / sample_rate:.2f}s"
        )
        
        return audio, sample_rate
    
    def _load_librosa(
        self,
        audio_path: Path,
        sr: int,
        offset: float,
        duration: Optional[float],
    ) -> Tuple[np.ndarray, int]:
        """Load audio using librosa."""
        audio, sample_rate = librosa.load(
            str(audio_path),
            sr=sr,
            mono=self.mono,
            offset=offset,
            duration=duration,
        )
        return audio, sample_rate
    
    def _load_torchaudio(
        self,
        audio_path: Path,
        sr: int,
        offset: float,
        duration: Optional[float],
    ) -> Tuple[np.ndarray, int]:
        """Load audio using torchaudio."""
        waveform, sample_rate = torchaudio.load(str(audio_path))
        
        # Convert to mono if needed
        if self.mono and waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Apply offset and duration
        if offset > 0:
            start_frame = int(offset * sample_rate)
            waveform = waveform[:, start_frame:]
        
        if duration is not None:
            end_frame = int(duration * sample_rate)
            waveform = waveform[:, :end_frame]
        
        # Resample if needed
        if sample_rate != sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=sr
            )
            waveform = resampler(waveform)
            sample_rate = sr
        
        # Convert to numpy
        audio = waveform.squeeze().numpy()
        
        return audio, sample_rate
    
    def load_batch(
        self,
        audio_paths: list[Union[str, Path]],
        sr: Optional[int] = None,
    ) -> list[Tuple[np.ndarray, int]]:
        """
        Load multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            sr: Sample rate (uses target_sr if None)
            
        Returns:
            List of (audio_array, sample_rate) tuples
        """
        return [self.load(path, sr=sr) for path in audio_paths]


class AudioWriter:
    """Audio file writer with format conversion."""
    
    def __init__(self, backend: str = "soundfile") -> None:
        """
        Initialize audio writer.
        
        Args:
            backend: Audio writing backend ('soundfile' or 'torchaudio')
        """
        self.backend = backend
        
        if backend not in {"soundfile", "torchaudio"}:
            raise ValueError(f"Unsupported backend: {backend}")
    
    def write(
        self,
        audio: Union[np.ndarray, torch.Tensor],
        output_path: Union[str, Path],
        sr: int,
        format: Optional[str] = None,
        subtype: Optional[str] = None,
    ) -> None:
        """
        Write audio to file.
        
        Args:
            audio: Audio array or tensor
            output_path: Output file path
            sr: Sample rate
            format: Audio format (inferred from extension if None)
            subtype: Audio subtype (e.g., 'PCM_16' for WAV)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.debug(f"Writing audio: {output_path} (backend={self.backend})")
        
        if self.backend == "soundfile":
            self._write_soundfile(audio, output_path, sr, format, subtype)
        else:
            self._write_torchaudio(audio, output_path, sr, format)
    
    def _write_soundfile(
        self,
        audio: Union[np.ndarray, torch.Tensor],
        output_path: Path,
        sr: int,
        format: Optional[str],
        subtype: Optional[str],
    ) -> None:
        """Write audio using soundfile."""
        if isinstance(audio, torch.Tensor):
            audio = audio.numpy()
        
        sf.write(
            str(output_path),
            audio,
            sr,
            format=format,
            subtype=subtype,
        )
    
    def _write_torchaudio(
        self,
        audio: Union[np.ndarray, torch.Tensor],
        output_path: Path,
        sr: int,
        format: Optional[str],
    ) -> None:
        """Write audio using torchaudio."""
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        
        torchaudio.save(
            str(output_path),
            audio,
            sr,
            format=format,
        )
