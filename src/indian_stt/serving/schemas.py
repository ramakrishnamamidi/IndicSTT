"""
Pydantic schemas for API requests and responses.

Provides type-safe request/response models for all API endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class TranscriptionRequest(BaseModel):
    """Request schema for file transcription."""
    
    language: Optional[str] = Field(
        default=None,
        description="Language code (e.g., 'hi', 'ta'). Uses default if not specified.",
    )
    model: Optional[str] = Field(
        default=None,
        description="Model name to use. Uses default for language if not specified.",
    )
    beam_size: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="Beam size for decoding",
    )
    return_timestamps: bool = Field(
        default=False,
        description="Return word-level timestamps",
    )


class URLTranscriptionRequest(BaseModel):
    """Request schema for URL-based transcription."""
    
    url: HttpUrl = Field(
        description="URL of audio file to transcribe"
    )
    language: Optional[str] = Field(
        default=None,
        description="Language code",
    )
    model: Optional[str] = Field(
        default=None,
        description="Model name",
    )
    beam_size: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="Beam size",
    )


class TranscriptionResponse(BaseModel):
    """Response schema for transcription."""
    
    text: str = Field(
        description="Transcribed text"
    )
    language: str = Field(
        description="Language code used"
    )
    duration: float = Field(
        description="Audio duration in seconds"
    )
    processing_time: float = Field(
        description="Processing time in seconds"
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Confidence score",
    )
    timestamps: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Word-level timestamps",
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "नमस्ते, यह एक परीक्षण है",
                "language": "hi",
                "duration": 3.5,
                "processing_time": 0.8,
                "confidence": 0.95,
                "timestamps": None,
            }
        }


class StreamChunkResponse(BaseModel):
    """Response schema for streaming transcription chunks."""
    
    text: str = Field(
        description="Partial or final transcription"
    )
    is_final: bool = Field(
        default=False,
        description="Whether this is the final chunk",
    )
    timestamp: float = Field(
        description="Timestamp of this chunk"
    )


class HealthResponse(BaseModel):
    """Response schema for health check."""
    
    status: str = Field(
        description="Service status"
    )
    version: str = Field(
        description="API version"
    )
    available_languages: List[str] = Field(
        description="List of available language codes"
    )
    device: str = Field(
        description="Device being used (cuda/cpu)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "0.1.0",
                "available_languages": ["hi", "ta", "te", "mr"],
                "device": "cuda",
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    
    error: str = Field(
        description="Error type"
    )
    message: str = Field(
        description="Error message"
    )
    detail: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional error details",
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid audio file format",
                "detail": {"supported_formats": [".wav", ".mp3", ".m4a"]},
            }
        }


class LanguageInfoResponse(BaseModel):
    """Response schema for language information."""
    
    code: str = Field(description="Language code")
    name: str = Field(description="Language name")
    model: str = Field(description="Default model")
    
    class Config:
        json_schema_extra = {
            "example": {
                "code": "hi",
                "name": "Hindi",
                "model": "ai4bharat/indicwav2vec",
            }
        }
