# API Usage Examples

This document provides examples of using the IndicSTT REST API.

## Starting the Server

```bash
# Start with default settings
indian-stt serve

# Start with custom port and workers
indian-stt serve --port 8080 --workers 4

# Development mode with auto-reload
indian-stt serve --reload
```

## REST API Examples

### Health Check

```bash
curl http://localhost:8000/v1/health
```

Response:
```json
{
  "status": "healthy",
  "version": "0.1.0",
  "available_languages": ["hi", "ta", "te", "mr", "bn", "gu"],
  "device": "cuda"
}
```

### List Languages

```bash
curl http://localhost:8000/v1/languages
```

Response:
```json
[
  {
    "code": "hi",
    "name": "Hindi",
    "model": "ai4bharat/indicwav2vec"
  },
  {
    "code": "ta",
    "name": "Tamil",
    "model": "ai4bharat/indicwav2vec"
  }
]
```

### Transcribe File

```bash
curl -X POST http://localhost:8000/v1/transcribe/file \
  -F "file=@audio.wav" \
  -F "language=hi" \
  -F "beam_size=5"
```

Response:
```json
{
  "text": "नमस्ते, यह एक परीक्षण है",
  "language": "hi",
  "duration": 3.5,
  "processing_time": 0.8,
  "confidence": null,
  "timestamps": null
}
```

### Transcribe from URL

```bash
curl -X POST http://localhost:8000/v1/transcribe/url \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/audio.wav",
    "language": "hi",
    "beam_size": 5
  }'
```

### Get Language Info

```bash
curl http://localhost:8000/v1/languages/hi
```

Response:
```json
{
  "code": "hi",
  "name": "Hindi",
  "model": "ai4bharat/indicwav2vec"
}
```

## WebSocket Streaming

### Python Client

```python
import asyncio
import websockets
import json

async def stream_transcription():
    uri = "ws://localhost:8000/v1/stream"
    
    async with websockets.connect(uri) as websocket:
        # Send initial parameters
        await websocket.send(json.dumps({
            "language": "hi",
            "model": None
        }))
        
        # Stream audio chunks
        with open("audio.wav", "rb") as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                await websocket.send(chunk)
                
                # Try to receive transcription
                try:
                    response = await asyncio.wait_for(
                        websocket.recv(),
                        timeout=0.1
                    )
                    result = json.loads(response)
                    print(f"Partial: {result['text']}")
                except asyncio.TimeoutError:
                    continue

asyncio.run(stream_transcription())
```

### JavaScript Client

```javascript
const ws = new WebSocket('ws://localhost:8000/v1/stream');

ws.onopen = () => {
    // Send parameters
    ws.send(JSON.stringify({
        language: 'hi',
        model: null
    }));
    
    // Stream audio
    const audio = document.getElementById('audioFile').files[0];
    const reader = new FileReader();
    
    reader.onload = (e) => {
        const buffer = e.target.result;
        const chunkSize = 4096;
        
        for (let i = 0; i < buffer.byteLength; i += chunkSize) {
            const chunk = buffer.slice(i, i + chunkSize);
            ws.send(chunk);
        }
    };
    
    reader.readAsArrayBuffer(audio);
};

ws.onmessage = (event) => {
    const result = JSON.parse(event.data);
    console.log('Transcription:', result.text);
    console.log('Is final:', result.is_final);
};
```

## Python `requests` Library

```python
import requests

# Health check
response = requests.get('http://localhost:8000/v1/health')
print(response.json())

# Transcribe file
with open('audio.wav', 'rb') as f:
    files = {'file': f}
    data = {'language': 'hi', 'beam_size': 5}
    response = requests.post(
        'http://localhost:8000/v1/transcribe/file',
        files=files,
        data=data
    )
    print(response.json())

# Transcribe from URL
response = requests.post(
    'http://localhost:8000/v1/transcribe/url',
    json={
        'url': 'https://example.com/audio.wav',
        'language': 'hi'
    }
)
print(response.json())
```

## Error Handling

### Invalid Language

```bash
curl -X POST http://localhost:8000/v1/transcribe/file \
  -F "file=@audio.wav" \
  -F "language=invalid"
```

Response (400):
```json
{
  "error": "ValidationError",
  "message": "Language 'invalid' not registered",
  "detail": {
    "available_languages": ["hi", "ta", "te", "mr", "bn", "gu"]
  }
}
```

### File Too Large

Response (413):
```json
{
  "detail": "File too large. Maximum size: 104857600 bytes"
}
```

## Rate Limiting

The API includes hooks for rate limiting. To implement:

1. Add Redis backend
2. Configure rate limits in `src/indian_stt/serving/deps.py`
3. Apply to endpoints using dependency injection

## Authentication

To add API key authentication:

1. Generate API keys for users
2. Store in database or environment
3. Update `verify_api_key` in `src/indian_stt/serving/deps.py`
4. Add dependency to protected endpoints

Example with API key:
```bash
curl -X POST http://localhost:8000/v1/transcribe/file \
  -H "X-API-Key: your-api-key-here" \
  -F "file=@audio.wav" \
  -F "language=hi"
```
