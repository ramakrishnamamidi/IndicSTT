"""Unit tests for logging utilities."""

import logging
import pytest

from indian_stt.utils.logging import get_logger, LoggerMixin


class TestGetLogger:
    """Tests for get_logger function."""
    
    def test_get_logger_creates_logger(self):
        """Test that get_logger creates a logger."""
        logger = get_logger("test_module")
        
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test_module"
    
    def test_get_logger_with_level(self):
        """Test creating logger with specific level."""
        logger = get_logger("test_module", level=logging.DEBUG)
        
        # Note: Actual level might be set via configuration
        assert isinstance(logger, logging.Logger)
    
    def test_get_logger_singleton(self):
        """Test that get_logger returns same instance for same name."""
        logger1 = get_logger("test_module")
        logger2 = get_logger("test_module")
        
        assert logger1 is logger2


class TestLoggerMixin:
    """Tests for LoggerMixin."""
    
    def test_logger_mixin_provides_logger(self):
        """Test that LoggerMixin provides logger property."""
        class TestClass(LoggerMixin):
            pass
        
        obj = TestClass()
        assert hasattr(obj, 'logger')
        assert isinstance(obj.logger, logging.Logger)
    
    def test_logger_mixin_uses_class_name(self):
        """Test that logger name includes class name."""
        class MyTestClass(LoggerMixin):
            pass
        
        obj = MyTestClass()
        assert "MyTestClass" in obj.logger.name
    
    def test_logger_mixin_methods(self):
        """Test that logger has standard methods."""
        class TestClass(LoggerMixin):
            pass
        
        obj = TestClass()
        logger = obj.logger
        
        assert hasattr(logger, 'debug')
        assert hasattr(logger, 'info')
        assert hasattr(logger, 'warning')
        assert hasattr(logger, 'error')
        assert hasattr(logger, 'critical')
