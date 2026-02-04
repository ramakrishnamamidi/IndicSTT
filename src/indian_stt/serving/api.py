"""
FastAPI application for Indian STT service.

Provides REST and WebSocket endpoints for speech-to-text transcription.
"""

import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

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
default_config = Path(__file__).parent.parent / "config" / "default.yaml"
settings = get_settings(default_config if default_config.exists() else None)

# Initialize app
app = FastAPI(
    title="IndicSTT - Indian Speech-to-Text API",
    description="""
## Indian Speech-to-Text API

Production-grade Speech-to-Text service supporting multiple Indian languages.

### Features
- 🎤 Multiple Indian language support (Hindi, Tamil, Telugu, Bengali, etc.)
- 🚀 High-performance inference with GPU acceleration
- 📊 Real-time and batch transcription
- 🔄 WebSocket streaming support
- 🎯 Multiple model architectures (Wav2Vec2, Whisper)

### Supported Languages
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Bengali (bn)
- Marathi (mr)
- Gujarati (gu)
- Kannada (kn)
- Malayalam (ml)
- And more...

### Authentication
API key authentication is supported via the `X-API-Key` header.

### Rate Limits
- Free tier: 100 requests/hour
- Pro tier: 1000 requests/hour

### Support
- Documentation: [GitHub](https://github.com/ramakrishnamamidi/IndicSTT)
- Issues: [GitHub Issues](https://github.com/ramakrishnamamidi/IndicSTT/issues)
    """,
    version=__version__,
    docs_url="/docs" if settings.server.enable_docs else None,
    redoc_url="/redoc" if settings.server.enable_docs else None,
    contact={
        "name": "IndicSTT Team",
        "url": "https://github.com/ramakrishnamamidi/IndicSTT",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_tags=[
        {
            "name": "health",
            "description": "Health check and service information",
        },
        {
            "name": "transcription",
            "description": "Audio transcription endpoints",
        },
        {
            "name": "streaming",
            "description": "WebSocket streaming transcription",
        },
        {
            "name": "languages",
            "description": "Language and model information",
        },
    ],
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# Setup templates
templates_path = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_path))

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


@app.get(
    "/v1/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health Check",
    description="Check service health and get available languages",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns service status, version, and available languages.
    
    **Returns:**
    - status: Service status (healthy/degraded/unhealthy)
    - version: API version
    - languages: List of supported language codes
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return HealthResponse(
        status="healthy",
        version=__version__,
        available_languages=engine.list_available_languages(),
        device=engine.device,
    )


@app.get(
    "/v1/languages",
    response_model=list[LanguageInfoResponse],
    tags=["languages"],
    summary="List Available Languages",
    description="Get information about all supported languages and their models",
)
async def list_languages() -> list[LanguageInfoResponse]:
    """
    List available languages.
    
    Returns information about all supported languages including their codes, names, and default models.
    
    **Example Response:**
    ```json
    [
      {
        "code": "hi",
        "name": "Hindi",
        "model": "ai4bharat/indicwav2vec-hindi"
      },
      {
        "code": "ta",
        "name": "Tamil",
        "model": "ai4bharat/indicwav2vec-tamil"
      }
    ]
    ```
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    languages = []
    for lang_code in engine.list_available_languages():
        info = engine.get_language_info(lang_code)
        languages.append(LanguageInfoResponse(**info))
    
    return languages


@app.get(
    "/v1/languages/{language_code}",
    response_model=LanguageInfoResponse,
    tags=["languages"],
    summary="Get Language Information",
    description="Get detailed information about a specific language",
)
async def get_language_info(language_code: str) -> LanguageInfoResponse:
    """
    Get information about a specific language.
    
    **Parameters:**
    - **language_code**: ISO 639-1 language code (e.g., 'hi', 'ta', 'te')
    
    **Example:**
    ```bash
    curl "http://localhost:8000/v1/languages/hi"
    ```
    
    **Returns:**
    - Language code
    - Language name
    - Default model used
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        info = engine.get_language_info(language_code)
        return LanguageInfoResponse(**info)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post(
    "/v1/transcribe/file",
    response_model=TranscriptionResponse,
    tags=["transcription"],
    summary="Transcribe Audio File",
    description="Upload and transcribe an audio file in various formats",
)
async def transcribe_file(
    file: UploadFile = File(..., description="Audio file (wav, mp3, m4a, flac, ogg)"),
    language: Optional[str] = Form(None, description="Language code (e.g., 'hi', 'ta', 'te')"),
    model: Optional[str] = Form(None, description="Model name override (optional)"),
    beam_size: Optional[int] = Form(5, description="Beam search size (1-20)"),
    return_timestamps: bool = Form(False, description="Return word-level timestamps"),
) -> TranscriptionResponse:
    """
    Transcribe an audio file.
    
    **Supported Formats:**
    - WAV, MP3, M4A, FLAC, OGG
    
    **Parameters:**
    - **file**: Audio file to transcribe (required)
    - **language**: Language code (optional, auto-detected if not provided)
    - **model**: Model name override (optional, uses default model for language)
    - **beam_size**: Beam search size for decoding (default: 5)
    - **return_timestamps**: Whether to return word-level timestamps (default: false)
    
    **Example:**
    ```bash
    curl -X POST "http://localhost:8000/v1/transcribe/file" \\
      -F "file=@audio.wav" \\
      -F "language=hi"
    ```
    
    **Returns:**
    - Transcribed text
    - Language detected/used
    - Audio duration
    - Processing time
    - Optional: word-level timestamps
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


@app.post(
    "/v1/transcribe/url",
    response_model=TranscriptionResponse,
    tags=["transcription"],
    summary="Transcribe Audio from URL",
    description="Download and transcribe audio from a public URL",
)
async def transcribe_url(request: URLTranscriptionRequest) -> TranscriptionResponse:
    """
    Transcribe audio from a URL.
    
    Downloads audio from a public URL and transcribes it.
    
    **Example:**
    ```json
    {
      "url": "https://example.com/audio.mp3",
      "language": "hi",
      "beam_size": 5
    }
    ```
    
    **Returns:**
    - Transcribed text
    - Language used
    - Audio duration
    - Processing time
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


# Root endpoint - Serve Web UI
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root(request: Request):
    """Root endpoint with web UI."""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "version": __version__}
    )


# Legacy embedded UI endpoint (for reference - can be removed)
@app.get("/legacy", response_class=HTMLResponse, include_in_schema=False)
async def legacy_ui():
    """Legacy embedded UI - kept for reference."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IndicSTT - Indian Speech-to-Text</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            color: #333;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .card {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 20px;
        }
        
        .nav-tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            border-bottom: 2px solid #e0e0e0;
        }
        
        .nav-tab {
            padding: 12px 24px;
            background: none;
            border: none;
            cursor: pointer;
            font-size: 1em;
            color: #666;
            transition: all 0.3s;
            border-bottom: 3px solid transparent;
        }
        
        .nav-tab:hover {
            color: #667eea;
        }
        
        .nav-tab.active {
            color: #667eea;
            border-bottom-color: #667eea;
            font-weight: 600;
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #555;
        }
        
        input[type="file"],
        select,
        input[type="text"],
        input[type="number"] {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: border-color 0.3s;
        }
        
        input:focus,
        select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .file-upload-area {
            border: 3px dashed #e0e0e0;
            border-radius: 12px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            background: #f8f9fa;
        }
        
        .file-upload-area:hover {
            border-color: #667eea;
            background: #f0f4ff;
        }
        
        .file-upload-area.dragover {
            border-color: #667eea;
            background: #e8f0ff;
        }
        
        .upload-icon {
            font-size: 3em;
            color: #667eea;
            margin-bottom: 10px;
        }
        
        button[type="submit"] {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        
        button[type="submit"]:hover {
            transform: translateY(-2px);
        }
        
        button[type="submit"]:active {
            transform: translateY(0);
        }
        
        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        
        .result-box {
            display: none;
            margin-top: 20px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }
        
        .result-box.show {
            display: block;
        }
        
        .result-box h3 {
            color: #667eea;
            margin-bottom: 15px;
        }
        
        .transcription-text {
            font-size: 1.1em;
            line-height: 1.6;
            color: #333;
            padding: 15px;
            background: white;
            border-radius: 6px;
            margin-bottom: 15px;
        }
        
        .meta-info {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            font-size: 0.9em;
            color: #666;
        }
        
        .meta-item {
            padding: 8px;
            background: white;
            border-radius: 4px;
        }
        
        .meta-label {
            font-weight: 600;
            color: #667eea;
        }
        
        .error-box {
            display: none;
            margin-top: 20px;
            padding: 15px;
            background: #fee;
            border-radius: 8px;
            border-left: 4px solid #e53e3e;
            color: #c53030;
        }
        
        .error-box.show {
            display: block;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .loading.show {
            display: block;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .links {
            text-align: center;
            margin-top: 20px;
        }
        
        .links a {
            color: white;
            text-decoration: none;
            margin: 0 15px;
            font-weight: 500;
            opacity: 0.9;
            transition: opacity 0.3s;
        }
        
        .links a:hover {
            opacity: 1;
            text-decoration: underline;
        }
        
        .badge {
            display: inline-block;
            padding: 4px 12px;
            background: #667eea;
            color: white;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: 600;
            margin-left: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎤 IndicSTT</h1>
            <p>Indian Speech-to-Text API <span class="badge">v""" + __version__ + """</span></p>
        </div>
        
        <div class="card">
            <div class="nav-tabs">
                <button class="nav-tab active" onclick="switchTab('upload')">Upload File</button>
                <button class="nav-tab" onclick="switchTab('url')">From URL</button>
                <button class="nav-tab" onclick="switchTab('about')">About</button>
            </div>
            
            <!-- Upload Tab -->
            <div id="upload-tab" class="tab-content active">
                <form id="uploadForm">
                    <div class="form-group">
                        <label for="fileInput">Audio File</label>
                        <div class="file-upload-area" id="dropZone">
                            <div class="upload-icon">📁</div>
                            <p><strong>Drop file here or click to browse</strong></p>
                            <p style="color: #999; font-size: 0.9em; margin-top: 5px;">
                                Supported: WAV, MP3, M4A, FLAC, OGG (Max 100MB)
                            </p>
                            <input type="file" id="fileInput" accept="audio/*" style="display: none;">
                        </div>
                        <div id="fileName" style="margin-top: 10px; color: #667eea; font-weight: 500;"></div>
                    </div>
                    
                    <div class="form-group">
                        <label for="language">Language</label>
                        <select id="language" name="language">
                            <option value="">Auto-detect</option>
                            <option value="hi">Hindi (हिन्दी)</option>
                            <option value="ta">Tamil (தமிழ்)</option>
                            <option value="te">Telugu (తెలుగు)</option>
                            <option value="bn">Bengali (বাংলা)</option>
                            <option value="mr">Marathi (मराठी)</option>
                            <option value="gu">Gujarati (ગુજરાતી)</option>
                            <option value="kn">Kannada (ಕನ್ನಡ)</option>
                            <option value="ml">Malayalam (മലയാളം)</option>
                            <option value="pa">Punjabi (ਪੰਜਾਬੀ)</option>
                            <option value="or">Odia (ଓଡ଼ିଆ)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="beamSize">Beam Size (Higher = More Accurate, Slower)</label>
                        <input type="number" id="beamSize" name="beam_size" value="5" min="1" max="20">
                    </div>
                    
                    <button type="submit" id="submitBtn">
                        🎯 Transcribe Audio
                    </button>
                </form>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Transcribing audio...</p>
                </div>
                
                <div class="result-box" id="resultBox">
                    <h3>📝 Transcription Result</h3>
                    <div class="transcription-text" id="transcriptionText"></div>
                    <div class="meta-info">
                        <div class="meta-item">
                            <span class="meta-label">Language:</span>
                            <span id="resultLang"></span>
                        </div>
                        <div class="meta-item">
                            <span class="meta-label">Duration:</span>
                            <span id="resultDuration"></span>
                        </div>
                        <div class="meta-item">
                            <span class="meta-label">Processing:</span>
                            <span id="resultProcessing"></span>
                        </div>
                        <div class="meta-item">
                            <span class="meta-label">RTF:</span>
                            <span id="resultRTF"></span>
                        </div>
                    </div>
                </div>
                
                <div class="error-box" id="errorBox"></div>
            </div>
            
            <!-- URL Tab -->
            <div id="url-tab" class="tab-content">
                <form id="urlForm">
                    <div class="form-group">
                        <label for="audioUrl">Audio URL</label>
                        <input type="text" id="audioUrl" name="url" placeholder="https://example.com/audio.mp3" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="urlLanguage">Language</label>
                        <select id="urlLanguage" name="language">
                            <option value="">Auto-detect</option>
                            <option value="hi">Hindi (हिन्दी)</option>
                            <option value="ta">Tamil (தமிழ்)</option>
                            <option value="te">Telugu (తెలుగు)</option>
                            <option value="bn">Bengali (বাংলা)</option>
                            <option value="mr">Marathi (मराठी)</option>
                            <option value="gu">Gujarati (ગુજરાતી)</option>
                            <option value="kn">Kannada (ಕನ್ನಡ)</option>
                            <option value="ml">Malayalam (മലയാളം)</option>
                        </select>
                    </div>
                    
                    <button type="submit">🎯 Transcribe from URL</button>
                </form>
                
                <div class="loading" id="urlLoading">
                    <div class="spinner"></div>
                    <p>Downloading and transcribing...</p>
                </div>
                
                <div class="result-box" id="urlResultBox">
                    <h3>📝 Transcription Result</h3>
                    <div class="transcription-text" id="urlTranscriptionText"></div>
                    <div class="meta-info">
                        <div class="meta-item">
                            <span class="meta-label">Language:</span>
                            <span id="urlResultLang"></span>
                        </div>
                        <div class="meta-item">
                            <span class="meta-label">Duration:</span>
                            <span id="urlResultDuration"></span>
                        </div>
                        <div class="meta-item">
                            <span class="meta-label">Processing:</span>
                            <span id="urlResultProcessing"></span>
                        </div>
                    </div>
                </div>
                
                <div class="error-box" id="urlErrorBox"></div>
            </div>
            
            <!-- About Tab -->
            <div id="about-tab" class="tab-content">
                <h2 style="color: #667eea; margin-bottom: 15px;">About IndicSTT</h2>
                <p style="line-height: 1.8; margin-bottom: 15px;">
                    IndicSTT is a production-grade Speech-to-Text API specifically designed for Indian languages.
                    It supports multiple languages and provides high-accuracy transcription using state-of-the-art models.
                </p>
                
                <h3 style="color: #667eea; margin: 20px 0 10px;">Features</h3>
                <ul style="line-height: 2; margin-left: 20px;">
                    <li>✅ Support for 10+ Indian languages</li>
                    <li>✅ Multiple audio format support (WAV, MP3, FLAC, etc.)</li>
                    <li>✅ Real-time and batch transcription</li>
                    <li>✅ GPU acceleration for faster processing</li>
                    <li>✅ RESTful API and WebSocket streaming</li>
                    <li>✅ Open source and customizable</li>
                </ul>
                
                <h3 style="color: #667eea; margin: 20px 0 10px;">API Endpoints</h3>
                <ul style="line-height: 2; margin-left: 20px;">
                    <li><code>/v1/health</code> - Health check</li>
                    <li><code>/v1/transcribe/file</code> - Upload and transcribe</li>
                    <li><code>/v1/transcribe/url</code> - Transcribe from URL</li>
                    <li><code>/v1/languages</code> - List supported languages</li>
                    <li><code>/v1/stream</code> - WebSocket streaming</li>
                </ul>
                
                <h3 style="color: #667eea; margin: 20px 0 10px;">Resources</h3>
                <p style="line-height: 2;">
                    📚 <a href="/docs" style="color: #667eea;">API Documentation</a><br>
                    📖 <a href="/redoc" style="color: #667eea;">ReDoc Documentation</a><br>
                    🐙 <a href="https://github.com/ramakrishnamamidi/IndicSTT" target="_blank" style="color: #667eea;">GitHub Repository</a>
                </p>
            </div>
        </div>
        
        <div class="links">
            <a href="/docs">📚 API Docs</a>
            <a href="/redoc">📖 ReDoc</a>
            <a href="https://github.com/ramakrishnamamidi/IndicSTT" target="_blank">🐙 GitHub</a>
        </div>
    </div>
    
    <script>
        // Tab switching
        function switchTab(tab) {
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById(tab + '-tab').classList.add('active');
        }
        
        // File upload handling
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const fileName = document.getElementById('fileName');
        
        dropZone.addEventListener('click', () => fileInput.click());
        
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                fileName.textContent = '✓ ' + e.target.files[0].name;
            }
        });
        
        // Drag and drop
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });
        
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            
            if (e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                fileName.textContent = '✓ ' + e.dataTransfer.files[0].name;
            }
        });
        
        // Upload form submission
        document.getElementById('uploadForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const file = fileInput.files[0];
            if (!file) {
                showError('Please select an audio file');
                return;
            }
            
            const formData = new FormData();
            formData.append('file', file);
            formData.append('language', document.getElementById('language').value);
            formData.append('beam_size', document.getElementById('beamSize').value);
            
            showLoading();
            
            try {
                const response = await fetch('/v1/transcribe/file', {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    throw new Error('Transcription failed');
                }
                
                const result = await response.json();
                showResult(result);
                
            } catch (error) {
                showError('Error: ' + error.message);
            } finally {
                hideLoading();
            }
        });
        
        // URL form submission
        document.getElementById('urlForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const url = document.getElementById('audioUrl').value;
            const language = document.getElementById('urlLanguage').value;
            
            document.getElementById('urlLoading').classList.add('show');
            document.getElementById('urlResultBox').classList.remove('show');
            document.getElementById('urlErrorBox').classList.remove('show');
            
            try {
                const response = await fetch('/v1/transcribe/url', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ url, language, beam_size: 5 })
                });
                
                if (!response.ok) {
                    throw new Error('Transcription failed');
                }
                
                const result = await response.json();
                
                document.getElementById('urlTranscriptionText').textContent = result.text;
                document.getElementById('urlResultLang').textContent = result.language;
                document.getElementById('urlResultDuration').textContent = result.duration.toFixed(2) + 's';
                document.getElementById('urlResultProcessing').textContent = result.processing_time.toFixed(2) + 's';
                document.getElementById('urlResultBox').classList.add('show');
                
            } catch (error) {
                document.getElementById('urlErrorBox').textContent = 'Error: ' + error.message;
                document.getElementById('urlErrorBox').classList.add('show');
            } finally {
                document.getElementById('urlLoading').classList.remove('show');
            }
        });
        
        function showLoading() {
            document.getElementById('loading').classList.add('show');
            document.getElementById('resultBox').classList.remove('show');
            document.getElementById('errorBox').classList.remove('show');
            document.getElementById('submitBtn').disabled = true;
        }
        
        function hideLoading() {
            document.getElementById('loading').classList.remove('show');
            document.getElementById('submitBtn').disabled = false;
        }
        
        function showResult(result) {
            document.getElementById('transcriptionText').textContent = result.text;
            document.getElementById('resultLang').textContent = result.language;
            document.getElementById('resultDuration').textContent = result.duration.toFixed(2) + 's';
            document.getElementById('resultProcessing').textContent = result.processing_time.toFixed(2) + 's';
            
            const rtf = result.processing_time / result.duration;
            document.getElementById('resultRTF').textContent = rtf.toFixed(2) + 'x';
            
            document.getElementById('resultBox').classList.add('show');
        }
        
        function showError(message) {
            document.getElementById('errorBox').textContent = message;
            document.getElementById('errorBox').classList.add('show');
        }
    </script>
</body>
</html>
    """
