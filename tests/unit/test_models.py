"""Unit tests for model loading and management."""

import pytest
import torch
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

from indian_stt.core.models import (
    ASRModel,
    Wav2Vec2Model,
    WhisperModel,
    ModelLoader,
)
from indian_stt.config.settings import ModelConfig


class TestASRModel:
    """Tests for ASRModel base class."""
    
    def test_cannot_instantiate_abstract_class(self):
        """Test that ASRModel cannot be instantiated directly."""
        with pytest.raises(TypeError):
            ASRModel("test/model", "cpu")
    
    def test_is_loaded_property(self):
        """Test is_loaded property."""
        # Create a concrete subclass for testing
        class TestModel(ASRModel):
            def load(self):
                pass
            
            def transcribe(self, audio, sampling_rate, **kwargs):
                return "test"
        
        model = TestModel("test/model", "cpu")
        assert not model.is_loaded
        
        model.model = Mock()
        model.processor = Mock()
        assert model.is_loaded


class TestWav2Vec2Model:
    """Tests for Wav2Vec2Model."""
    
    def test_init(self):
        """Test Wav2Vec2Model initialization."""
        model = Wav2Vec2Model(
            model_name="test/model",
            device="cpu",
            torch_dtype=torch.float32,
        )
        
        assert model.model_name == "test/model"
        assert model.device == "cpu"
        assert model.torch_dtype == torch.float32
        assert not model.is_loaded
    
    @patch('indian_stt.core.models.Wav2Vec2Processor')
    @patch('indian_stt.core.models.Wav2Vec2ForCTC')
    def test_load(self, mock_ctc, mock_processor):
        """Test loading Wav2Vec2 model."""
        # Setup mocks
        mock_processor_instance = Mock()
        mock_processor.from_pretrained = Mock(return_value=mock_processor_instance)
        
        mock_model_instance = Mock()
        mock_model_instance.to = Mock(return_value=mock_model_instance)
        mock_model_instance.eval = Mock()
        mock_ctc.from_pretrained = Mock(return_value=mock_model_instance)
        
        # Create and load model
        model = Wav2Vec2Model("test/model", device="cpu")
        model.load()
        
        # Verify
        assert model.is_loaded
        mock_processor.from_pretrained.assert_called_once()
        mock_ctc.from_pretrained.assert_called_once()
        mock_model_instance.to.assert_called_with("cpu")
        mock_model_instance.eval.assert_called_once()
    
    def test_transcribe_without_loading_raises_error(self):
        """Test that transcribe raises error if model not loaded."""
        model = Wav2Vec2Model("test/model", device="cpu")
        
        audio = torch.randn(16000)
        with pytest.raises(RuntimeError, match="Model not loaded"):
            model.transcribe(audio, sampling_rate=16000)
    
    @patch('indian_stt.core.models.Wav2Vec2Processor')
    @patch('indian_stt.core.models.Wav2Vec2ForCTC')
    def test_transcribe(self, mock_ctc, mock_processor):
        """Test transcription with Wav2Vec2."""
        # Setup mocks
        mock_processor_instance = Mock()
        mock_processor_instance.return_value = Mock(input_values=torch.randn(1, 16000))
        mock_processor_instance.batch_decode = Mock(return_value=["test transcription"])
        mock_processor.from_pretrained = Mock(return_value=mock_processor_instance)
        
        mock_model_instance = Mock()
        mock_model_instance.to = Mock(return_value=mock_model_instance)
        mock_model_instance.eval = Mock()
        mock_logits = Mock(logits=torch.randn(1, 100, 32))
        mock_model_instance.return_value = mock_logits
        mock_ctc.from_pretrained = Mock(return_value=mock_model_instance)
        
        # Create model
        model = Wav2Vec2Model("test/model", device="cpu")
        model.load()
        
        # Transcribe
        audio = torch.randn(16000)
        result = model.transcribe(audio, sampling_rate=16000)
        
        assert result == "test transcription"


class TestWhisperModel:
    """Tests for WhisperModel."""
    
    def test_init(self):
        """Test WhisperModel initialization."""
        model = WhisperModel(
            model_name="openai/whisper-small",
            device="cpu",
            torch_dtype=torch.float32,
            language="hi",
        )
        
        assert model.model_name == "openai/whisper-small"
        assert model.device == "cpu"
        assert model.language == "hi"
        assert not model.is_loaded
    
    @patch('indian_stt.core.models.WhisperProcessor')
    @patch('indian_stt.core.models.WhisperForConditionalGeneration')
    def test_load(self, mock_model_class, mock_processor_class):
        """Test loading Whisper model."""
        # Setup mocks
        mock_processor = Mock()
        mock_processor_class.from_pretrained = Mock(return_value=mock_processor)
        
        mock_model = Mock()
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock()
        mock_model_class.from_pretrained = Mock(return_value=mock_model)
        
        # Create and load
        model = WhisperModel("openai/whisper-small", device="cpu")
        model.load()
        
        # Verify
        assert model.is_loaded
        mock_processor_class.from_pretrained.assert_called_once()
        mock_model_class.from_pretrained.assert_called_once()
        mock_model.to.assert_called_with("cpu")
        mock_model.eval.assert_called_once()
    
    def test_transcribe_without_loading_raises_error(self):
        """Test that transcribe raises error if model not loaded."""
        model = WhisperModel("openai/whisper-small", device="cpu")
        
        audio = torch.randn(16000)
        with pytest.raises(RuntimeError, match="Model not loaded"):
            model.transcribe(audio, sampling_rate=16000)


class TestModelLoader:
    """Tests for ModelLoader."""
    
    def teardown_method(self):
        """Clear cache after each test."""
        ModelLoader.clear_cache()
    
    def test_detect_model_type_wav2vec2(self):
        """Test detecting Wav2Vec2 model type."""
        assert ModelLoader._detect_model_type("ai4bharat/indicwav2vec") == "wav2vec2"
        assert ModelLoader._detect_model_type("facebook/wav2vec2-base") == "wav2vec2"
    
    def test_detect_model_type_whisper(self):
        """Test detecting Whisper model type."""
        assert ModelLoader._detect_model_type("openai/whisper-small") == "whisper"
        assert ModelLoader._detect_model_type("vasista22/whisper-hindi-large") == "whisper"
    
    def test_detect_model_type_conformer(self):
        """Test detecting Conformer model type."""
        model_type = ModelLoader._detect_model_type("conformer-ctc-model")
        assert model_type == "wav2vec2"  # Conformer uses CTC
    
    def test_detect_model_type_unknown(self):
        """Test detecting unknown model type defaults to wav2vec2."""
        model_type = ModelLoader._detect_model_type("unknown/model")
        assert model_type == "wav2vec2"
    
    @patch('indian_stt.core.models.Wav2Vec2Model')
    def test_load_wav2vec2_model(self, mock_wav2vec2_class):
        """Test loading Wav2Vec2 model."""
        mock_model = Mock()
        mock_model.load = Mock()
        mock_wav2vec2_class.return_value = mock_model
        
        config = ModelConfig(
            name="ai4bharat/indicwav2vec",
            torch_dtype="float32",
        )
        
        model = ModelLoader.load_model(config, device="cpu", model_type="wav2vec2")
        
        assert model is mock_model
        mock_model.load.assert_called_once()
    
    @patch('indian_stt.core.models.WhisperModel')
    def test_load_whisper_model(self, mock_whisper_class):
        """Test loading Whisper model."""
        mock_model = Mock()
        mock_model.load = Mock()
        mock_whisper_class.return_value = mock_model
        
        config = ModelConfig(
            name="openai/whisper-small",
            torch_dtype="float32",
        )
        
        model = ModelLoader.load_model(config, device="cpu", model_type="whisper")
        
        assert model is mock_model
        mock_model.load.assert_called_once()
    
    def test_unsupported_model_type_raises_error(self):
        """Test that unsupported model type raises error."""
        config = ModelConfig(name="test/model")
        
        with pytest.raises(ValueError, match="Unsupported model type"):
            ModelLoader.load_model(config, device="cpu", model_type="unsupported")
    
    @patch('indian_stt.core.models.Wav2Vec2Model')
    def test_model_caching(self, mock_wav2vec2_class):
        """Test that models are cached."""
        mock_model = Mock()
        mock_model.load = Mock()
        mock_wav2vec2_class.return_value = mock_model
        
        config = ModelConfig(name="test/model")
        
        # First load
        model1 = ModelLoader.load_model(config, device="cpu", model_type="wav2vec2")
        
        # Second load - should use cache
        model2 = ModelLoader.load_model(config, device="cpu", model_type="wav2vec2")
        
        assert model1 is model2
        # load() should only be called once (first time)
        assert mock_model.load.call_count == 1
    
    @patch('indian_stt.core.models.Wav2Vec2Model')
    def test_different_devices_cached_separately(self, mock_wav2vec2_class):
        """Test that models on different devices are cached separately."""
        mock_model1 = Mock()
        mock_model1.load = Mock()
        mock_model2 = Mock()
        mock_model2.load = Mock()
        
        mock_wav2vec2_class.side_effect = [mock_model1, mock_model2]
        
        config = ModelConfig(name="test/model")
        
        # Load on CPU
        model_cpu = ModelLoader.load_model(config, device="cpu", model_type="wav2vec2")
        
        # Load on CUDA
        model_cuda = ModelLoader.load_model(config, device="cuda", model_type="wav2vec2")
        
        assert model_cpu is not model_cuda
    
    def test_clear_cache(self):
        """Test clearing model cache."""
        ModelLoader._cache[("test", "cpu")] = Mock()
        assert len(ModelLoader._cache) > 0
        
        ModelLoader.clear_cache()
        assert len(ModelLoader._cache) == 0
    
    def test_torch_dtype_mapping(self):
        """Test torch dtype string to torch.dtype mapping."""
        config_fp32 = ModelConfig(name="test", torch_dtype="float32")
        config_fp16 = ModelConfig(name="test", torch_dtype="float16")
        config_bf16 = ModelConfig(name="test", torch_dtype="bfloat16")
        
        # Just verify no errors - actual dtype conversion happens in load_model
        assert config_fp32.torch_dtype == "float32"
        assert config_fp16.torch_dtype == "float16"
        assert config_bf16.torch_dtype == "bfloat16"
