"""
FastAPI application for Indian STT service.

Provides REST and WebSocket endpoints for speech-to-text transcription.
"""

import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from indian_stt import __version__
from indian_stt.config.settings import get_settings
from indian_stt.core.inference import TranscriptionEngine
from indian_stt.serving.schemas import (
    ErrorResponse,
    HealthResponse,
    LanguageInfoResponse,
    StreamChunkResponse,
    TranscriptionResponse,
    URLTranscriptionRequest,
)
from indian_stt.utils.logging import get_logger, setup_logging

# Setup logging
setup_logging()
logger = get_logger(__name__)

# Load settings
settings = get_settings()

# Initialize app
app = FastAPI(
    title="Indian STT API",
    description="Production-grade Speech-to-Text API for Indian languages",
    version=__version__,
    docs_url="/docs" if settings.server.enable_docs else None,
    redoc_url="/redoc" if settings.server.enable_docs else None,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize transcription engine
engine: Optional[TranscriptionEngine] = None


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize services on startup."""
    global engine
    
    logger.info("Starting Indian STT API...")
    logger.info(f"Version: {__version__}")
    logger.info(f"Device: {settings.inference.device}")
    
    # Initialize transcription engine
    engine = TranscriptionEngine(settings=settings)
    
    logger.info("API ready")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Cleanup on shutdown."""
    logger.info("Shutting down Indian STT API...")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="InternalServerError",
            message=str(exc),
        ).model_dump(),
    )


@app.get("/v1/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns service status and available languages.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return HealthResponse(
        status="healthy",
        version=__version__,
        available_languages=engine.list_available_languages(),
        device=engine.device,
    )


@app.get("/v1/languages", response_model=list[LanguageInfoResponse])
async def list_languages() -> list[LanguageInfoResponse]:
    """
    List available languages.
    
    Returns information about all supported languages.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    languages = []
    for lang_code in engine.list_available_languages():
        info = engine.get_language_info(lang_code)
        languages.append(LanguageInfoResponse(**info))
    
    return languages


@app.get("/v1/languages/{language_code}", response_model=LanguageInfoResponse)
async def get_language_info(language_code: str) -> LanguageInfoResponse:
    """
    Get information about a specific language.
    
    Args:
        language_code: ISO 639-1 language code
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        info = engine.get_language_info(language_code)
        return LanguageInfoResponse(**info)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/v1/transcribe/file", response_model=TranscriptionResponse)
async def transcribe_file(
    file: UploadFile = File(..., description="Audio file to transcribe"),
    language: Optional[str] = Form(None, description="Language code"),
    model: Optional[str] = Form(None, description="Model name"),
    beam_size: Optional[int] = Form(5, description="Beam size"),
    return_timestamps: bool = Form(False, description="Return timestamps"),
) -> TranscriptionResponse:
    """
    Transcribe an audio file.
    
    Accepts audio files in various formats (wav, mp3, m4a, flac, ogg).
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    # Check file size
    file_size = 0
    content = await file.read()
    file_size = len(content)
    
    if file_size > settings.server.max_upload_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.server.max_upload_size} bytes",
        )
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Transcribe
        logger.info(f"Transcribing file: {file.filename} (language={language})")
        
        result = engine.transcribe_file(
            audio_path=tmp_path,
            language=language,
            model_name=model,
            beam_size=beam_size,
            return_timestamps=return_timestamps,
        )
        
        return TranscriptionResponse(
            text=result.text,
            language=result.language,
            duration=result.duration,
            processing_time=result.processing_time,
            confidence=result.confidence,
            timestamps=result.timestamps,
        )
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Cleanup
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/v1/transcribe/url", response_model=TranscriptionResponse)
async def transcribe_url(request: URLTranscriptionRequest) -> TranscriptionResponse:
    """
    Transcribe audio from a URL.
    
    Downloads the audio file and transcribes it.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    # Download file
    try:
        async with httpx.AsyncClient(timeout=settings.server.request_timeout) as client:
            response = await client.get(str(request.url))
            response.raise_for_status()
            
            # Check size
            content_length = response.headers.get("content-length")
            if content_length and int(content_length) > settings.server.max_upload_size:
                raise HTTPException(
                    status_code=413,
                    detail="File too large",
                )
            
            content = response.content
            
    except httpx.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Failed to download audio: {e}")
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Transcribe
        logger.info(f"Transcribing URL: {request.url} (language={request.language})")
        
        result = engine.transcribe_file(
            audio_path=tmp_path,
            language=request.language,
            model_name=request.model,
            beam_size=request.beam_size,
        )
        
        return TranscriptionResponse(
            text=result.text,
            language=result.language,
            duration=result.duration,
            processing_time=result.processing_time,
            confidence=result.confidence,
            timestamps=result.timestamps,
        )
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Cleanup
        Path(tmp_path).unlink(missing_ok=True)


@app.websocket("/v1/stream")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for streaming transcription.
    
    Client sends audio chunks and receives partial/final transcriptions.
    
    Protocol:
        Client -> Server: Binary audio data chunks
        Server -> Client: JSON with partial/final transcripts
    """
    await websocket.accept()
    
    if engine is None:
        await websocket.close(code=1011, reason="Service not ready")
        return
    
    logger.info("WebSocket connection established")
    
    try:
        # Get initial parameters (optional)
        params = await websocket.receive_json()
        language = params.get("language")
        model = params.get("model")
        
        logger.info(f"Streaming transcription started (language={language})")
        
        # Buffer for audio chunks
        audio_chunks = []
        
        while True:
            try:
                # Receive audio chunk
                data = await websocket.receive_bytes()
                audio_chunks.append(data)
                
                # Process when we have enough data
                # This is a simplified implementation
                # For production, use proper streaming ASR
                
                if len(audio_chunks) >= 10:  # Process every 10 chunks
                    # Create generator from buffered chunks
                    def chunk_generator():
                        for chunk in audio_chunks:
                            yield chunk
                        audio_chunks.clear()
                    
                    # Transcribe
                    for text in engine.transcribe_stream(
                        chunk_generator(),
                        language=language,
                        model_name=model,
                    ):
                        # Send partial result
                        response = StreamChunkResponse(
                            text=text,
                            is_final=False,
                            timestamp=time.time(),
                        )
                        await websocket.send_json(response.model_dump())
                
            except WebSocketDisconnect:
                logger.info("WebSocket connection closed by client")
                break
                
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        await websocket.close(code=1011, reason=str(e))
    
    finally:
        logger.info("WebSocket connection closed")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Indian STT API",
        "version": __version__,
        "docs": "/docs" if settings.server.enable_docs else None,
    }
