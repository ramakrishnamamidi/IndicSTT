"""
Audio preprocessing pipeline.

Provides utilities for audio normalization, resampling, silence removal,
and feature extraction.
"""

from typing import Optional, Tuple

import librosa
import numpy as np
import torch
import torchaudio

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class AudioPreprocessor:
    """
    Audio preprocessing pipeline.
    
    Handles resampling, normalization, silence trimming, and other
    preprocessing steps for ASR.
    """
    
    def __init__(
        self,
        target_sr: int = 16000,
        normalize: bool = True,
        trim_silence: bool = True,
        trim_db: float = 20.0,
        to_mono: bool = True,
    ) -> None:
        """
        Initialize audio preprocessor.
        
        Args:
            target_sr: Target sample rate
            normalize: Apply loudness normalization
            trim_silence: Trim leading/trailing silence
            trim_db: Threshold in dB for silence trimming
            to_mono: Convert to mono
        """
        self.target_sr = target_sr
        self.normalize = normalize
        self.trim_silence = trim_silence
        self.trim_db = trim_db
        self.to_mono = to_mono
    
    def preprocess(
        self,
        audio: np.ndarray,
        sr: int,
    ) -> Tuple[np.ndarray, int]:
        """
        Preprocess audio.
        
        Args:
            audio: Audio array
            sr: Sample rate
            
        Returns:
            Tuple of (preprocessed_audio, sample_rate)
        """
        # Resample if needed
        if sr != self.target_sr:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=self.target_sr,
            )
            sr = self.target_sr
        
        # Convert to mono if needed
        if self.to_mono and audio.ndim > 1:
            audio = librosa.to_mono(audio)
        
        # Trim silence
        if self.trim_silence:
            audio, _ = librosa.effects.trim(
                audio,
                top_db=self.trim_db,
            )
        
        # Normalize
        if self.normalize:
            audio = self._normalize_audio(audio)
        
        return audio, sr
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to standard loudness.
        
        Args:
            audio: Audio array
            
        Returns:
            Normalized audio
        """
        # RMS normalization
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > 0:
            audio = audio / rms * 0.1  # Target RMS of 0.1
        
        # Clip to [-1, 1]
        audio = np.clip(audio, -1.0, 1.0)
        
        return audio
    
    def extract_features(
        self,
        audio: np.ndarray,
        sr: int,
        feature_type: str = "mfcc",
        n_mfcc: int = 40,
        n_mels: int = 80,
    ) -> np.ndarray:
        """
        Extract audio features.
        
        Args:
            audio: Audio array
            sr: Sample rate
            feature_type: Feature type ('mfcc', 'mel_spectrogram', 'spectrogram')
            n_mfcc: Number of MFCC coefficients
            n_mels: Number of mel bands
            
        Returns:
            Feature array
        """
        if feature_type == "mfcc":
            features = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=n_mfcc,
            )
        elif feature_type == "mel_spectrogram":
            features = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=n_mels,
            )
            # Convert to log scale
            features = librosa.power_to_db(features, ref=np.max)
        elif feature_type == "spectrogram":
            features = np.abs(librosa.stft(audio))
            features = librosa.amplitude_to_db(features, ref=np.max)
        else:
            raise ValueError(f"Unsupported feature type: {feature_type}")
        
        return features
    
    def compute_vad(
        self,
        audio: np.ndarray,
        sr: int,
        frame_length_ms: int = 30,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Compute Voice Activity Detection.
        
        Args:
            audio: Audio array
            sr: Sample rate
            frame_length_ms: Frame length in milliseconds
            threshold: Energy threshold
            
        Returns:
            Boolean array indicating voice activity
        """
        # Simple energy-based VAD
        frame_length = int(sr * frame_length_ms / 1000)
        hop_length = frame_length // 2
        
        # Compute frame-level energy
        energy = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length,
        )[0]
        
        # Normalize
        if energy.max() > 0:
            energy = energy / energy.max()
        
        # Threshold
        vad = energy > threshold
        
        return vad
    
    def chunk_audio(
        self,
        audio: np.ndarray,
        sr: int,
        chunk_length_s: float = 30.0,
        stride_length_s: float = 5.0,
    ) -> list[np.ndarray]:
        """
        Chunk long audio into overlapping segments.
        
        Args:
            audio: Audio array
            sr: Sample rate
            chunk_length_s: Chunk length in seconds
            stride_length_s: Stride between chunks in seconds
            
        Returns:
            List of audio chunks
        """
        chunk_samples = int(chunk_length_s * sr)
        stride_samples = int(stride_length_s * sr)
        
        chunks = []
        start = 0
        
        while start < len(audio):
            end = min(start + chunk_samples, len(audio))
            chunk = audio[start:end]
            
            # Pad last chunk if needed
            if len(chunk) < chunk_samples:
                chunk = np.pad(
                    chunk,
                    (0, chunk_samples - len(chunk)),
                    mode='constant',
                )
            
            chunks.append(chunk)
            
            start += stride_samples
            
            # Break if we've covered the entire audio
            if end >= len(audio):
                break
        
        return chunks
