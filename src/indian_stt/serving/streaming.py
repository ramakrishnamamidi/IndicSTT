"""
Streaming utilities for real-time transcription.

Provides helpers for WebSocket-based streaming ASR.
"""

import asyncio
from typing import AsyncIterator, Optional

import numpy as np

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class StreamBuffer:
    """
    Buffer for streaming audio data.
    
    Handles buffering and chunking of incoming audio for streaming ASR.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 1000,
        buffer_duration_ms: int = 3000,
    ) -> None:
        """
        Initialize stream buffer.
        
        Args:
            sample_rate: Audio sample rate
            chunk_duration_ms: Duration of each chunk in milliseconds
            buffer_duration_ms: Total buffer duration in milliseconds
        """
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.buffer_duration_ms = buffer_duration_ms
        
        # Calculate sizes
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        self.buffer_size = int(sample_rate * buffer_duration_ms / 1000)
        
        # Initialize buffer
        self.buffer = np.array([], dtype=np.float32)
        self.overflow = np.array([], dtype=np.float32)
    
    def add_chunk(self, audio: np.ndarray) -> None:
        """
        Add audio chunk to buffer.
        
        Args:
            audio: Audio array to add
        """
        self.buffer = np.concatenate([self.buffer, audio])
        
        # Handle overflow
        if len(self.buffer) > self.buffer_size:
            self.overflow = self.buffer[self.buffer_size:]
            self.buffer = self.buffer[:self.buffer_size]
    
    def get_chunk(self) -> Optional[np.ndarray]:
        """
        Get a chunk from buffer.
        
        Returns:
            Audio chunk or None if buffer is not full enough
        """
        if len(self.buffer) < self.chunk_size:
            return None
        
        chunk = self.buffer[:self.chunk_size]
        self.buffer = self.buffer[self.chunk_size:]
        
        # Add overflow back
        if len(self.overflow) > 0:
            to_add = min(len(self.overflow), self.buffer_size - len(self.buffer))
            self.buffer = np.concatenate([self.buffer, self.overflow[:to_add]])
            self.overflow = self.overflow[to_add:]
        
        return chunk
    
    def clear(self) -> None:
        """Clear buffer."""
        self.buffer = np.array([], dtype=np.float32)
        self.overflow = np.array([], dtype=np.float32)


class StreamProcessor:
    """
    Processor for streaming ASR.
    
    Handles buffering, VAD, and chunk management for real-time transcription.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 1000,
        use_vad: bool = True,
    ) -> None:
        """
        Initialize stream processor.
        
        Args:
            sample_rate: Audio sample rate
            chunk_duration_ms: Chunk duration in milliseconds
            use_vad: Use Voice Activity Detection
        """
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.use_vad = use_vad
        
        self.buffer = StreamBuffer(
            sample_rate=sample_rate,
            chunk_duration_ms=chunk_duration_ms,
        )
        
        logger.info(
            f"StreamProcessor initialized (sr={sample_rate}, "
            f"chunk_ms={chunk_duration_ms}, vad={use_vad})"
        )
    
    async def process_stream(
        self,
        audio_stream: AsyncIterator[bytes],
    ) -> AsyncIterator[np.ndarray]:
        """
        Process streaming audio.
        
        Args:
            audio_stream: Async iterator of audio bytes
            
        Yields:
            Audio chunks ready for transcription
        """
        async for audio_bytes in audio_stream:
            # Convert bytes to audio
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Add to buffer
            self.buffer.add_chunk(audio)
            
            # Get chunk if available
            chunk = self.buffer.get_chunk()
            if chunk is not None:
                # TODO: Apply VAD if enabled
                yield chunk
    
    def reset(self) -> None:
        """Reset processor state."""
        self.buffer.clear()
