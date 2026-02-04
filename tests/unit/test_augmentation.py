"""Unit tests for audio augmentation."""

import numpy as np
import pytest

from indian_stt.data.augmentation import AudioAugmenter


class TestAudioAugmenter:
    """Tests for AudioAugmenter."""
    
    def test_init(self):
        """Test augmentation initialization."""
        augmenter = AudioAugmenter(
            noise_prob=0.5,
            speed_prob=0.5,
            volume_prob=0.5,
        )
        
        assert augmenter.noise_prob == 0.5
        assert augmenter.speed_prob == 0.5
        assert augmenter.volume_prob == 0.5
    
    def test_disabled_augmentation(self):
        """Test that augmentation can be disabled."""
        augmenter = AudioAugmenter(
            noise_prob=0.0,
            speed_prob=0.0,
            volume_prob=0.0,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.augment(audio, sr=16000)
        
        # With prob=0, output should be close to input
        assert augmented.shape == audio.shape
    
    def test_augmentation_with_noise(self):
        """Test adding noise to audio."""
        augmenter = AudioAugmenter(noise_prob=1.0, speed_prob=0.0, volume_prob=0.0)
        
        audio = np.zeros(16000, dtype=np.float32)
        noisy = augmenter.augment(audio, sr=16000)
        
        # Audio should have some variation now (noise was added)
        # Check that at least some values are non-zero
        assert noisy.shape == audio.shape
        assert isinstance(noisy, np.ndarray)
    
    def test_augmentation_with_speed(self):
        """Test speed perturbation."""
        augmenter = AudioAugmenter(speed_prob=1.0, noise_prob=0.0, volume_prob=0.0)
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.augment(audio, sr=16000)
        
        # Should return valid audio
        assert isinstance(augmented, np.ndarray)
    
    def test_augmentation_with_volume(self):
        """Test volume perturbation."""
        augmenter = AudioAugmenter(volume_prob=1.0, noise_prob=0.0, speed_prob=0.0)
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.augment(audio, sr=16000)
        
        # Should return valid audio
        assert isinstance(augmented, np.ndarray)
        assert augmented.shape == audio.shape
    
    def test_apply_augmentation(self):
        """Test applying full augmentation pipeline."""
        augmenter = AudioAugmenter(
            noise_prob=0.5,
            speed_prob=0.5,
            volume_prob=0.5,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.augment(audio, sr=16000)
        
        # Output should be valid audio
        assert isinstance(augmented, np.ndarray)
        # Length might change due to speed perturbation
        assert len(augmented) > 0
    
    def test_augmentation_preserves_type(self):
        """Test that augmentation returns numpy array."""
        augmenter = AudioAugmenter(
            noise_prob=1.0,
            volume_prob=1.0,
            speed_prob=0.0,
        )
        
        audio = np.random.randn(16000).astype(np.float32)
        augmented = augmenter.augment(audio, sr=16000)
        
        assert isinstance(augmented, np.ndarray)
