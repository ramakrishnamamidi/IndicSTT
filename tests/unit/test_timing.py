"""Unit tests for timing utilities."""

import time
import pytest

from indian_stt.utils.timing import Timer


class TestTimer:
    """Tests for Timer utility."""
    
    def test_timer_basic(self):
        """Test basic timer functionality."""
        timer = Timer(name="test")
        
        # Timer should start automatically
        assert timer.start_time is not None
        
        time.sleep(0.1)
        elapsed = timer.stop()
        
        assert elapsed >= 0.1
        assert elapsed < 0.2  # Allow some margin
    
    def test_timer_context_manager(self):
        """Test timer as context manager."""
        with Timer(name="test") as timer:
            time.sleep(0.1)
        
        assert timer.elapsed >= 0.1
        assert timer.elapsed < 0.2
    
    def test_timer_without_name(self):
        """Test timer without explicit name."""
        timer = Timer()
        time.sleep(0.05)
        elapsed = timer.stop()
        
        assert elapsed >= 0.05
    
    def test_timer_reset(self):
        """Test timer reset functionality."""
        timer = Timer(name="test")
        time.sleep(0.1)
        
        # Reset timer
        timer.reset()
        
        # Should start from 0 again
        time.sleep(0.05)
        elapsed = timer.stop()
        
        assert elapsed >= 0.05
        assert elapsed < 0.15  # Should be closer to 0.05 than 0.15
    
    def test_timer_lap(self):
        """Test timer lap functionality."""
        timer = Timer(name="test")
        
        time.sleep(0.05)
        lap1 = timer.lap()
        
        time.sleep(0.05)
        lap2 = timer.lap()
        
        assert lap1 >= 0.05
        assert lap2 >= lap1
        assert lap2 - lap1 >= 0.05
    
    def test_timer_repr(self):
        """Test timer string representation."""
        timer = Timer(name="test_timer")
        assert "test_timer" in repr(timer)
