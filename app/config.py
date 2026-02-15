"""Configuration management for Nanbeige Chat."""

from pathlib import Path

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_name: str = Field(
        default="Nanbeige/Nanbeige4.1-3B",
        description="HuggingFace model identifier",
    )
    model_path: Path = Field(
        default=Path.home() / ".cache" / "nanbeige" / "Nanbeige4.1-3B",
        description="Local path to store/load the model",
    )
    device: str = Field(
        default="auto",
        description="Device to run inference on (auto, cpu, cuda, mps)",
    )
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    max_new_tokens: int = Field(default=8192, ge=1, le=131072)
    repetition_penalty: float = Field(default=1.0, ge=0.0, le=2.0)
    system_prompt: str = Field(
        default=(
            "You are Nanbeige, a helpful, harmless, and honest AI assistant. "
            "You provide clear, accurate, and well-structured responses. "
            "When writing code, use proper formatting with language-specific code blocks."
        ),
        description="System prompt for the conversation",
    )
    max_history_turns: int = Field(
        default=50,
        description="Maximum number of conversation turns to keep in context",
    )
    torch_dtype: str = Field(
        default="auto",
        description="Torch dtype for model loading (auto, float16, bfloat16)",
    )

    model_config = {"env_prefix": "NANBEIGE_"}


def get_settings() -> Settings:
    """Get application settings."""
    return Settings()
