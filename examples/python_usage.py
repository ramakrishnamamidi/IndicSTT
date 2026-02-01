"""
Example Python usage of Indian STT library.

This script demonstrates various ways to use the IndicSTT library
for speech-to-text transcription.
"""

from pathlib import Path

from indian_stt import TranscriptionEngine
from indian_stt.config.settings import Settings


def example_basic_transcription():
    """Basic transcription example."""
    print("=== Basic Transcription ===")
    
    # Initialize engine
    engine = TranscriptionEngine()
    
    # Transcribe a file
    result = engine.transcribe_file("audio.wav", language="hi")
    
    print(f"Text: {result.text}")
    print(f"Language: {result.language}")
    print(f"Duration: {result.duration:.2f}s")
    print(f"Processing time: {result.processing_time:.2f}s")
    print(f"RTF: {result.processing_time / result.duration:.2f}x")
    print()


def example_custom_settings():
    """Example with custom settings."""
    print("=== Custom Settings ===")
    
    # Load custom config
    settings = Settings.from_yaml(Path("config.yaml"))
    
    # Initialize with custom settings
    engine = TranscriptionEngine(settings=settings, device="cuda")
    
    # Transcribe
    result = engine.transcribe_file(
        "audio.wav",
        language="hi",
        beam_size=10,  # Higher beam size for better quality
    )
    
    print(f"Text: {result.text}")
    print()


def example_batch_transcription():
    """Batch transcription example."""
    print("=== Batch Transcription ===")
    
    engine = TranscriptionEngine()
    
    # Transcribe multiple files
    audio_files = [
        "audio1.wav",
        "audio2.wav",
        "audio3.wav",
    ]
    
    results = engine.transcribe_batch(audio_files, language="hi")
    
    for i, result in enumerate(results, 1):
        print(f"File {i}: {result.text[:50]}...")
    print()


def example_streaming():
    """Streaming transcription example."""
    print("=== Streaming Transcription ===")
    
    engine = TranscriptionEngine()
    
    # Simulate streaming by reading file in chunks
    def audio_chunk_generator():
        with open("audio.wav", "rb") as f:
            while chunk := f.read(4096):
                yield chunk
    
    # Transcribe stream
    for partial_text in engine.transcribe_stream(
        audio_chunk_generator(),
        language="hi",
    ):
        print(f"Partial: {partial_text}")
    print()


def example_language_info():
    """Example of querying language information."""
    print("=== Language Information ===")
    
    engine = TranscriptionEngine()
    
    # List available languages
    languages = engine.list_available_languages()
    print(f"Available languages: {', '.join(languages)}")
    
    # Get language info
    for lang in languages:
        info = engine.get_language_info(lang)
        print(f"{info['name']} ({info['code']}): {info['model']}")
    print()


def example_with_timestamps():
    """Example with word-level timestamps."""
    print("=== Transcription with Timestamps ===")
    
    engine = TranscriptionEngine()
    
    result = engine.transcribe_file(
        "audio.wav",
        language="hi",
        return_timestamps=True,
    )
    
    print(f"Text: {result.text}")
    
    if result.timestamps:
        print("Timestamps:")
        for ts in result.timestamps:
            print(f"  {ts['start']:.2f}s - {ts['end']:.2f}s: {ts['word']}")
    print()


if __name__ == "__main__":
    # Run examples
    # Note: You need actual audio files for these to work
    
    print("Indian STT - Python Usage Examples\n")
    
    # Uncomment the examples you want to run:
    # example_basic_transcription()
    # example_custom_settings()
    # example_batch_transcription()
    # example_streaming()
    example_language_info()
    # example_with_timestamps()
