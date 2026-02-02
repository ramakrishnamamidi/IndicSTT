"""Integration tests for end-to-end transcription."""

import pytest
import numpy as np
from pathlib import Path

from indian_stt.core.inference import TranscriptionEngine
from indian_stt.config.settings import Settings


class TestTranscriptionIntegration:
    """Integration tests for transcription pipeline."""
    
    @pytest.fixture
    def engine(self):
        """Create transcription engine for testing."""
        # Use minimal settings for testing
        settings = Settings()
        settings.inference.device = "cpu"
        settings.inference.use_vad = False
        
        # Skip if no models available
        pytest.skip("Requires actual model files - run manually with models")
        
        return TranscriptionEngine(settings=settings, device="cpu")
    
    def test_transcribe_hindi_audio(self, engine, temp_audio_file):
        """Test transcribing Hindi audio file."""
        result = engine.transcribe_file(
            temp_audio_file,
            language="hi",
        )
        
        assert result.text is not None
        assert result.language == "hi"
        assert result.duration > 0
        assert result.processing_time > 0
    
    def test_transcribe_multiple_languages(self, engine, temp_audio_file):
        """Test transcribing audio in multiple languages."""
        languages = ["hi", "te", "ta"]
        
        for lang in languages:
            if lang in engine.list_available_languages():
                result = engine.transcribe_file(
                    temp_audio_file,
                    language=lang,
                )
                assert result.language == lang
    
    def test_batch_transcription(self, engine, temp_audio_file):
        """Test batch transcription."""
        audio_files = [temp_audio_file] * 3
        
        results = engine.transcribe_batch(
            audio_files,
            language="hi",
        )
        
        assert len(results) == 3
        assert all(r.language == "hi" for r in results)
    
    def test_transcription_with_timestamps(self, engine, temp_audio_file):
        """Test transcription with word-level timestamps."""
        result = engine.transcribe_file(
            temp_audio_file,
            language="hi",
            return_timestamps=True,
        )
        
        assert result.text is not None
        # Timestamps might be None if not supported by model
        # Just verify no errors
    
    def test_transcription_performance(self, engine, temp_audio_file):
        """Test transcription performance (RTF)."""
        result = engine.transcribe_file(
            temp_audio_file,
            language="hi",
        )
        
        # Real-time factor (processing_time / audio_duration)
        rtf = result.processing_time / result.duration
        
        # RTF should be reasonable (< 1.0 for real-time)
        # On CPU might be higher, so we use a lenient threshold
        assert rtf < 10.0  # Very lenient for test environment


class TestStreamingTranscription:
    """Integration tests for streaming transcription."""
    
    @pytest.fixture
    def engine(self):
        """Create transcription engine."""
        pytest.skip("Requires actual model files")
        settings = Settings()
        settings.inference.device = "cpu"
        return TranscriptionEngine(settings=settings)
    
    def test_streaming_transcription(self, engine):
        """Test streaming transcription."""
        # Generate fake audio chunks
        def audio_stream():
            for _ in range(5):
                # 1 second of audio as bytes
                audio = np.random.randint(-32768, 32767, 16000, dtype=np.int16)
                yield audio.tobytes()
        
        results = list(engine.transcribe_stream(
            audio_stream(),
            language="hi",
        ))
        
        # Should get some transcription results
        assert isinstance(results, list)


class TestModelLoading:
    """Integration tests for model loading."""
    
    def test_load_multiple_models(self):
        """Test loading multiple models simultaneously."""
        pytest.skip("Requires actual model files")
        
        from indian_stt.core.models import ModelLoader
        from indian_stt.config.settings import ModelConfig
        
        # Load multiple models
        models = []
        for model_name in ["ai4bharat/indicwav2vec", "openai/whisper-small"]:
            config = ModelConfig(name=model_name)
            model = ModelLoader.load_model(config, device="cpu")
            models.append(model)
        
        assert len(models) == 2
        assert all(m.is_loaded for m in models)
    
    def test_model_cache_efficiency(self):
        """Test that model caching works efficiently."""
        pytest.skip("Requires actual model files")
        
        from indian_stt.core.models import ModelLoader
        from indian_stt.config.settings import ModelConfig
        
        config = ModelConfig(name="ai4bharat/indicwav2vec")
        
        # First load
        import time
        start = time.time()
        model1 = ModelLoader.load_model(config, device="cpu")
        first_load_time = time.time() - start
        
        # Second load (should use cache)
        start = time.time()
        model2 = ModelLoader.load_model(config, device="cpu")
        cached_load_time = time.time() - start
        
        # Cached load should be much faster
        assert cached_load_time < first_load_time * 0.1
        assert model1 is model2


class TestErrorHandling:
    """Integration tests for error handling."""
    
    def test_transcribe_invalid_audio_file(self):
        """Test transcribing invalid audio file."""
        pytest.skip("Requires model setup")
        
        engine = TranscriptionEngine(device="cpu")
        
        with pytest.raises(Exception):  # Should raise appropriate error
            engine.transcribe_file("nonexistent.wav", language="hi")
    
    def test_transcribe_corrupted_audio(self, tmp_path):
        """Test transcribing corrupted audio file."""
        pytest.skip("Requires model setup")
        
        # Create corrupted file
        corrupted_file = tmp_path / "corrupted.wav"
        corrupted_file.write_bytes(b"not a valid audio file")
        
        engine = TranscriptionEngine(device="cpu")
        
        with pytest.raises(Exception):
            engine.transcribe_file(corrupted_file, language="hi")
