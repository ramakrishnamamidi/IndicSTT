"""
Audio augmentation for training data.

Provides various augmentation techniques to improve model robustness:
- Noise injection
- Speed perturbation
- Pitch shifting
- Time stretching
- Volume adjustment
"""

import random
from typing import Optional

import numpy as np
import torch
import torchaudio

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class AudioAugmenter:
    """
    Audio augmentation pipeline for training.
    
    Applies various augmentations to improve model robustness and
    reduce overfitting.
    """
    
    def __init__(
        self,
        noise_prob: float = 0.3,
        noise_snr_db: tuple[float, float] = (5.0, 20.0),
        speed_prob: float = 0.3,
        speed_range: tuple[float, float] = (0.9, 1.1),
        pitch_prob: float = 0.2,
        pitch_steps: tuple[int, int] = (-2, 2),
        volume_prob: float = 0.3,
        volume_range: tuple[float, float] = (0.8, 1.2),
        time_mask_prob: float = 0.2,
        time_mask_max_frames: int = 50,
        freq_mask_prob: float = 0.2,
        freq_mask_max_bands: int = 10,
    ) -> None:
        """
        Initialize audio augmenter.
        
        Args:
            noise_prob: Probability of adding noise
            noise_snr_db: SNR range for noise (min, max) in dB
            speed_prob: Probability of speed perturbation
            speed_range: Speed factor range (min, max)
            pitch_prob: Probability of pitch shift
            pitch_steps: Pitch shift range in semitones (min, max)
            volume_prob: Probability of volume adjustment
            volume_range: Volume factor range (min, max)
            time_mask_prob: Probability of time masking
            time_mask_max_frames: Maximum frames to mask
            freq_mask_prob: Probability of frequency masking
            freq_mask_max_bands: Maximum frequency bands to mask
        """
        self.noise_prob = noise_prob
        self.noise_snr_db = noise_snr_db
        self.speed_prob = speed_prob
        self.speed_range = speed_range
        self.pitch_prob = pitch_prob
        self.pitch_steps = pitch_steps
        self.volume_prob = volume_prob
        self.volume_range = volume_range
        self.time_mask_prob = time_mask_prob
        self.time_mask_max_frames = time_mask_max_frames
        self.freq_mask_prob = freq_mask_prob
        self.freq_mask_max_bands = freq_mask_max_bands
    
    def augment(
        self,
        audio: np.ndarray,
        sr: int,
    ) -> np.ndarray:
        """
        Apply random augmentations to audio.
        
        Args:
            audio: Audio array
            sr: Sample rate
            
        Returns:
            Augmented audio
        """
        # Add noise
        if random.random() < self.noise_prob:
            audio = self.add_noise(audio, self.noise_snr_db)
        
        # Speed perturbation
        if random.random() < self.speed_prob:
            audio = self.change_speed(audio, sr, self.speed_range)
        
        # Pitch shift
        if random.random() < self.pitch_prob:
            audio = self.shift_pitch(audio, sr, self.pitch_steps)
        
        # Volume adjustment
        if random.random() < self.volume_prob:
            audio = self.adjust_volume(audio, self.volume_range)
        
        return audio
    
    def add_noise(
        self,
        audio: np.ndarray,
        snr_db: tuple[float, float],
    ) -> np.ndarray:
        """
        Add random noise to audio.
        
        Args:
            audio: Audio array
            snr_db: SNR range (min, max) in dB
            
        Returns:
            Noisy audio
        """
        # Generate noise
        noise = np.random.normal(0, 1, audio.shape)
        
        # Calculate desired SNR
        target_snr_db = random.uniform(*snr_db)
        
        # Calculate signal and noise power
        signal_power = np.mean(audio ** 2)
        noise_power = np.mean(noise ** 2)
        
        # Calculate required noise scaling
        if noise_power > 0:
            target_noise_power = signal_power / (10 ** (target_snr_db / 10))
            noise_scale = np.sqrt(target_noise_power / noise_power)
            noise = noise * noise_scale
        
        # Add noise
        noisy_audio = audio + noise
        
        # Normalize to prevent clipping
        max_val = np.abs(noisy_audio).max()
        if max_val > 1.0:
            noisy_audio = noisy_audio / max_val
        
        return noisy_audio
    
    def change_speed(
        self,
        audio: np.ndarray,
        sr: int,
        speed_range: tuple[float, float],
    ) -> np.ndarray:
        """
        Change audio speed.
        
        Args:
            audio: Audio array
            sr: Sample rate
            speed_range: Speed factor range (min, max)
            
        Returns:
            Speed-perturbed audio
        """
        speed_factor = random.uniform(*speed_range)
        
        # Convert to tensor
        if isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)
        else:
            audio_tensor = audio.unsqueeze(0)
        
        # Apply speed change
        effects = [
            ["speed", str(speed_factor)],
            ["rate", str(sr)],
        ]
        
        # Note: This requires sox to be installed
        # For a pure Python alternative, use librosa.effects.time_stretch
        try:
            augmented, _ = torchaudio.sox_effects.apply_effects_tensor(
                audio_tensor,
                sr,
                effects,
            )
            return augmented.squeeze().numpy()
        except Exception as e:
            logger.warning(f"Speed change failed, using librosa: {e}")
            import librosa
            rate = 1.0 / speed_factor
            return librosa.effects.time_stretch(audio, rate=rate)
    
    def shift_pitch(
        self,
        audio: np.ndarray,
        sr: int,
        pitch_steps: tuple[int, int],
    ) -> np.ndarray:
        """
        Shift audio pitch.
        
        Args:
            audio: Audio array
            sr: Sample rate
            pitch_steps: Pitch shift range in semitones (min, max)
            
        Returns:
            Pitch-shifted audio
        """
        n_steps = random.randint(*pitch_steps)
        
        # Use librosa for pitch shifting
        import librosa
        return librosa.effects.pitch_shift(
            audio,
            sr=sr,
            n_steps=n_steps,
        )
    
    def adjust_volume(
        self,
        audio: np.ndarray,
        volume_range: tuple[float, float],
    ) -> np.ndarray:
        """
        Adjust audio volume.
        
        Args:
            audio: Audio array
            volume_range: Volume factor range (min, max)
            
        Returns:
            Volume-adjusted audio
        """
        volume_factor = random.uniform(*volume_range)
        adjusted = audio * volume_factor
        
        # Clip to prevent overflow
        adjusted = np.clip(adjusted, -1.0, 1.0)
        
        return adjusted
    
    def time_mask(
        self,
        spectrogram: np.ndarray,
        max_frames: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply time masking to spectrogram (SpecAugment).
        
        Args:
            spectrogram: Spectrogram array [freq, time]
            max_frames: Maximum frames to mask
            
        Returns:
            Masked spectrogram
        """
        max_frames = max_frames or self.time_mask_max_frames
        n_frames = spectrogram.shape[1]
        
        # Random mask length
        mask_length = random.randint(0, min(max_frames, n_frames))
        
        if mask_length > 0:
            # Random start position
            start = random.randint(0, n_frames - mask_length)
            
            # Apply mask
            spectrogram[:, start:start + mask_length] = 0
        
        return spectrogram
    
    def freq_mask(
        self,
        spectrogram: np.ndarray,
        max_bands: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply frequency masking to spectrogram (SpecAugment).
        
        Args:
            spectrogram: Spectrogram array [freq, time]
            max_bands: Maximum frequency bands to mask
            
        Returns:
            Masked spectrogram
        """
        max_bands = max_bands or self.freq_mask_max_bands
        n_bands = spectrogram.shape[0]
        
        # Random mask length
        mask_length = random.randint(0, min(max_bands, n_bands))
        
        if mask_length > 0:
            # Random start position
            start = random.randint(0, n_bands - mask_length)
            
            # Apply mask
            spectrogram[start:start + mask_length, :] = 0
        
        return spectrogram
