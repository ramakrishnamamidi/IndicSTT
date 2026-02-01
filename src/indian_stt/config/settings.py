"""
Settings and configuration management using Pydantic.

This module provides typed configuration objects that can be loaded from:
- YAML files
- Environment variables
- Command-line arguments (via override)

The Settings class is a singleton that provides global access to configuration.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseModel):
    """Model configuration."""

    name: str = Field(
        default="ai4bharat/indicwav2vec",
        description="Hugging Face model identifier or local path",
    )
    cache_dir: Path = Field(
        default=Path("./models"), description="Directory to cache downloaded models"
    )
    revision: Optional[str] = Field(default=None, description="Model revision/version")
    torch_dtype: Literal["float32", "float16", "bfloat16"] = Field(
        default="float32", description="Model precision"
    )
    use_flash_attention: bool = Field(
        default=False, description="Use flash attention if available"
    )


class LanguageConfig(BaseModel):
    """Language-specific configuration."""

    code: str = Field(description="ISO 639-1 language code (e.g., 'hi', 'ta')")
    name: str = Field(description="Full language name")
    model: str = Field(description="Default model for this language")
    tokenizer: Optional[str] = Field(default=None, description="Tokenizer name if different")
    normalization_rules: Dict[str, Any] = Field(
        default_factory=dict, description="Text normalization rules"
    )
    punctuation_model: Optional[str] = Field(
        default=None, description="Punctuation restoration model"
    )


class InferenceConfig(BaseModel):
    """Inference configuration."""

    device: Literal["cuda", "cpu", "mps", "auto"] = Field(
        default="auto", description="Device for inference"
    )
    batch_size: int = Field(default=1, description="Batch size for inference", ge=1)
    beam_size: int = Field(default=5, description="Beam size for beam search", ge=1)
    max_length: int = Field(default=448, description="Maximum sequence length", ge=1)
    use_vad: bool = Field(default=True, description="Use Voice Activity Detection")
    vad_threshold: float = Field(
        default=0.5, description="VAD threshold", ge=0.0, le=1.0
    )
    vad_frame_length: int = Field(
        default=30, description="VAD frame length in ms", ge=10, le=100
    )
    chunk_length_s: float = Field(
        default=30.0, description="Audio chunk length in seconds", gt=0.0
    )
    stride_length_s: float = Field(
        default=5.0, description="Stride between chunks in seconds", gt=0.0
    )
    num_workers: int = Field(default=4, description="Number of data loading workers", ge=0)


class TrainingConfig(BaseModel):
    """Training configuration."""

    output_dir: Path = Field(default=Path("./checkpoints"), description="Output directory")
    num_epochs: int = Field(default=10, description="Number of training epochs", ge=1)
    batch_size: int = Field(default=16, description="Training batch size", ge=1)
    eval_batch_size: int = Field(default=32, description="Evaluation batch size", ge=1)
    learning_rate: float = Field(default=3e-4, description="Learning rate", gt=0.0)
    warmup_steps: int = Field(default=500, description="Warmup steps", ge=0)
    weight_decay: float = Field(default=0.01, description="Weight decay", ge=0.0)
    gradient_accumulation_steps: int = Field(
        default=1, description="Gradient accumulation steps", ge=1
    )
    max_grad_norm: float = Field(default=1.0, description="Max gradient norm", gt=0.0)
    mixed_precision: Literal["no", "fp16", "bf16"] = Field(
        default="fp16", description="Mixed precision training"
    )
    use_wandb: bool = Field(default=False, description="Use Weights & Biases logging")
    save_steps: int = Field(default=500, description="Save checkpoint every N steps", ge=1)
    eval_steps: int = Field(default=500, description="Evaluate every N steps", ge=1)
    logging_steps: int = Field(default=10, description="Log every N steps", ge=1)
    resume_from_checkpoint: Optional[Path] = Field(
        default=None, description="Resume from checkpoint"
    )


class ServerConfig(BaseModel):
    """Server configuration."""

    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port", ge=1, le=65535)
    max_upload_size: int = Field(
        default=100 * 1024 * 1024, description="Max upload size in bytes", ge=1
    )
    request_timeout: int = Field(
        default=300, description="Request timeout in seconds", ge=1
    )
    cors_origins: List[str] = Field(
        default_factory=lambda: ["*"], description="CORS allowed origins"
    )
    enable_docs: bool = Field(default=True, description="Enable API documentation")
    workers: int = Field(default=1, description="Number of worker processes", ge=1)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format",
    )
    file: Optional[Path] = Field(default=None, description="Log file path")
    json_logs: bool = Field(default=False, description="Use JSON logging format")


class Settings(BaseSettings):
    """
    Main settings class that aggregates all configuration.
    
    Settings can be loaded from:
    1. YAML config files (via load_yaml method)
    2. Environment variables (prefixed with INDIAN_STT_)
    3. Direct instantiation with overrides
    """

    model_config = SettingsConfigDict(
        env_prefix="INDIAN_STT_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="allow",
    )

    # Sub-configurations
    model: ModelConfig = Field(default_factory=ModelConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # Language registry
    languages: Dict[str, LanguageConfig] = Field(
        default_factory=dict, description="Available languages"
    )
    default_language: str = Field(default="hi", description="Default language code")

    @field_validator("default_language")
    @classmethod
    def validate_default_language(cls, v: str, info: Any) -> str:
        """Ensure default language is registered."""
        # Note: This validation happens before languages are fully populated
        # So we just return the value and validate at runtime
        return v

    @classmethod
    def from_yaml(cls, config_path: Path) -> "Settings":
        """Load settings from a YAML file."""
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

    def to_yaml(self, output_path: Path) -> None:
        """Save settings to a YAML file."""
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)


@lru_cache()
def get_settings(config_path: Optional[Path] = None) -> Settings:
    """
    Get or create the global settings instance.
    
    This function is cached to ensure a singleton pattern.
    
    Args:
        config_path: Optional path to YAML config file
        
    Returns:
        Settings instance
    """
    if config_path and config_path.exists():
        return Settings.from_yaml(config_path)
    return Settings()


def override_settings(settings: Settings, **kwargs: Any) -> Settings:
    """
    Create a new Settings instance with overrides.
    
    Args:
        settings: Base settings instance
        **kwargs: Override values
        
    Returns:
        New Settings instance with overrides applied
    """
    config_dict = settings.model_dump()
    config_dict.update(kwargs)
    return Settings(**config_dict)
