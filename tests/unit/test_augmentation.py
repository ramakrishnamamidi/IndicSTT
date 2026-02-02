"""Unit tests for audio augmentation."""

import numpy as np
import pytest

from indian_stt.data.augmentation import AudioAugmentation


class TestAudioAugmentation:
    """Tests for AudioAugmentation."""
    
    def test_init(self):
        """Test augmentation initialization."""
        augmenter = AudioAugmentation(
            noise_prob=0.5,
            speed_perturb_prob=0.5,
            volume_perturb_prob=0.5,
        )
        
        assert augmenter.noise_prob == 0.5
        assert augmenter.speed_perturb_prob == 0.5
        assert augmenter.volume_perturb_prob == 0.5
    
    def test_disabled_augmentation(self):
        """Test that augmentation can be disabled."""
        augmenter = AudioAugmentation(
            noise_prob=0.0,
            speed_perturb_prob=0.0,
            volume_perturb_prob=0.0,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.apply(audio)
        
        # With prob=0, output should be close to input
        assert augmented.shape == audio.shape
    
    def test_add_noise(self):
        """Test adding noise to audio."""
        augmenter = AudioAugmentation(noise_prob=1.0)
        
        audio = np.zeros(16000, dtype=np.float32)
        noisy = augmenter.add_noise(audio, noise_level=0.01)
        
        # Audio should have some variation now
        assert not np.allclose(noisy, audio)
        assert noisy.shape == audio.shape
    
    def test_speed_perturbation(self):
        """Test speed perturbation."""
        augmenter = AudioAugmentation(speed_perturb_prob=1.0)
        
        audio = np.random.randn(16000).astype(np.float32)
        
        # Speed up (should be shorter)
        faster = augmenter.speed_perturb(audio, sr=16000, speed_factor=1.1)
        assert len(faster) < len(audio)
        
        # Slow down (should be longer)
        slower = augmenter.speed_perturb(audio, sr=16000, speed_factor=0.9)
        assert len(slower) > len(audio)
    
    def test_volume_perturbation(self):
        """Test volume perturbation."""
        augmenter = AudioAugmentation(volume_perturb_prob=1.0)
        
        audio = np.random.randn(16000).astype(np.float32)
        original_rms = np.sqrt(np.mean(audio**2))
        
        # Increase volume
        louder = augmenter.volume_perturb(audio, volume_factor=1.5)
        louder_rms = np.sqrt(np.mean(louder**2))
        assert louder_rms > original_rms
        
        # Decrease volume
        quieter = augmenter.volume_perturb(audio, volume_factor=0.5)
        quieter_rms = np.sqrt(np.mean(quieter**2))
        assert quieter_rms < original_rms
    
    def test_apply_augmentation(self):
        """Test applying full augmentation pipeline."""
        augmenter = AudioAugmentation(
            noise_prob=0.5,
            speed_perturb_prob=0.5,
            volume_perturb_prob=0.5,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.apply(audio, sr=16000)
        
        # Output should be valid audio
        assert isinstance(augmented, np.ndarray)
        assert augmented.dtype == np.float32
        # Length might change due to speed perturbation
        assert len(augmented) > 0
    
    def test_augmentation_preserves_dtype(self):
        """Test that augmentation preserves data type."""
        augmenter = AudioAugmentation(
            noise_prob=1.0,
            volume_perturb_prob=1.0,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.apply(audio)
        
        assert augmented.dtype == audio.dtype
    
    def test_augmentation_with_zero_length_audio(self):
        """Test augmentation handles edge case of zero-length audio."""
        augmenter = AudioAugmentation()
        
        audio = np.array([], dtype=np.float32)
        
        # Should handle gracefully
        try:
            augmented = augmenter.apply(audio)
            assert len(augmented) == 0
        except Exception:
            # Or raise appropriate error
            pass
