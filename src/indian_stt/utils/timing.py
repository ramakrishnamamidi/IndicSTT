"""
Timing utilities for performance measurement.

Provides decorators and context managers for timing operations.
"""

import functools
import time
from contextlib import contextmanager
from typing import Any, Callable, Generator, Optional

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class Timer:
    """Simple timer class for measuring elapsed time."""
    
    def __init__(self, name: str = "Timer", auto_start: bool = True) -> None:
        """
        Initialize timer.
        
        Args:
            name: Timer name for logging
            auto_start: Start timer automatically
        """
        self.name = name
        self._start_time: Optional[float] = None
        self._elapsed: float = 0.0
        
        if auto_start:
            self.start()
    
    def start(self) -> None:
        """Start the timer."""
        self._start_time = time.perf_counter()
    
    def stop(self) -> float:
        """
        Stop the timer and return elapsed time.
        
        Returns:
            Elapsed time in seconds
        """
        if self._start_time is None:
            raise RuntimeError("Timer not started")
        
        self._elapsed = time.perf_counter() - self._start_time
        self._start_time = None
        return self._elapsed
    
    @property
    def elapsed(self) -> float:
        """
        Get elapsed time.
        
        Returns:
            Elapsed time in seconds (ongoing if timer is running)
        """
        if self._start_time is not None:
            return time.perf_counter() - self._start_time
        return self._elapsed
    
    def __enter__(self) -> "Timer":
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Context manager exit."""
        elapsed = self.stop()
        logger.info(f"{self.name}: {elapsed:.4f}s")


@contextmanager
def timer_context(name: str = "Operation") -> Generator[Timer, None, None]:
    """
    Context manager for timing operations.
    
    Args:
        name: Operation name for logging
        
    Yields:
        Timer instance
        
    Example:
        >>> with timer_context("Model inference") as t:
        ...     result = model.predict(data)
        >>> print(f"Took {t.elapsed:.4f}s")
    """
    timer = Timer(name=name, auto_start=True)
    try:
        yield timer
    finally:
        elapsed = timer.stop()
        logger.info(f"{name}: {elapsed:.4f}s")


def timed(func: Optional[Callable[..., Any]] = None, name: Optional[str] = None) -> Callable[..., Any]:
    """
    Decorator to time function execution.
    
    Args:
        func: Function to decorate
        name: Optional custom name for logging
        
    Returns:
        Decorated function
        
    Example:
        >>> @timed
        ... def slow_function():
        ...     time.sleep(1)
        
        >>> @timed(name="Custom operation")
        ... def another_function():
        ...     pass
    """
    def decorator(f: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            operation_name = name or f"{f.__module__}.{f.__name__}"
            timer = Timer(name=operation_name)
            try:
                result = f(*args, **kwargs)
                elapsed = timer.stop()
                logger.debug(f"{operation_name}: {elapsed:.4f}s")
                return result
            except Exception:
                timer.stop()
                raise
        return wrapper
    
    if func is None:
        return decorator
    return decorator(func)
