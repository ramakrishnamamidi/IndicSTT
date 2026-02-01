"""
Logging utilities for Indian STT system.

Provides centralized logging configuration and helpers.
"""

import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional

import yaml


def setup_logging(
    config_path: Optional[Path] = None,
    default_level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> None:
    """
    Setup logging configuration.
    
    Args:
        config_path: Path to logging YAML config file
        default_level: Default logging level if config not found
        log_file: Optional log file path
    """
    if config_path and config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        # Create log directory if needed
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            # Override file handler filename
            if "handlers" in config and "file" in config["handlers"]:
                config["handlers"]["file"]["filename"] = str(log_file)
        
        logging.config.dictConfig(config)
    else:
        # Fallback to basic config
        logging.basicConfig(
            level=default_level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
            ],
        )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class LoggerMixin:
    """Mixin class to add logging capability to any class."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return get_logger(self.__class__.__module__ + "." + self.__class__.__name__)
