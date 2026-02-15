"""Model loading, management, and inference for Nanbeige4.1-3B."""

from __future__ import annotations

import re
import threading
from collections.abc import Generator
from typing import TYPE_CHECKING

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
)

if TYPE_CHECKING:
    from app.config import Settings


class ModelManager:
    """Handles model loading and text generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.tokenizer = None
        self._device = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def _resolve_device(self) -> str:
        """Determine the best available device."""
        if self.settings.device != "auto":
            return self.settings.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self) -> torch.dtype:
        """Resolve torch dtype from settings."""
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if self.settings.torch_dtype in dtype_map:
            return dtype_map[self.settings.torch_dtype]

        # Auto: prefer bfloat16 on cuda/mps, float32 on cpu
        device = self._resolve_device()
        if device == "cpu":
            return torch.float32
        return torch.bfloat16

    def load(self, progress_callback=None) -> None:
        """Load the model and tokenizer.

        Args:
            progress_callback: Optional callable(status: str) for progress updates.
        """
        model_path = str(self.settings.model_path)

        # Check if model exists locally, otherwise use HF identifier
        if not self.settings.model_path.exists():
            model_path = self.settings.model_name

        if progress_callback:
            progress_callback("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,
            trust_remote_code=True,
        )

        if progress_callback:
            progress_callback("Loading model weights...")

        self._device = self._resolve_device()
        dtype = self._resolve_dtype()

        device_map = "auto"
        if self._device == "mps":
            device_map = {"": "mps"}

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()

        if progress_callback:
            device_name = self._device.upper()
            dtype_name = str(dtype).replace("torch.", "")
            progress_callback(
                f"Model loaded on {device_name} ({dtype_name})"
            )

    def generate_stream(
        self, messages: list[dict[str, str]]
    ) -> Generator[str, None, None]:
        """Generate a streaming response from the model.

        Args:
            messages: Chat messages in OpenAI format.

        Yields:
            Token strings as they are generated.
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        input_ids = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_kwargs = {
            "input_ids": input_ids,
            "streamer": streamer,
            "max_new_tokens": self.settings.max_new_tokens,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "top_k": self.settings.top_k,
            "repetition_penalty": self.settings.repetition_penalty,
            "do_sample": self.settings.temperature > 0,
            "eos_token_id": 166101,
        }

        # Run generation in a separate thread for streaming
        thread = threading.Thread(
            target=self.model.generate, kwargs=generation_kwargs
        )
        thread.start()

        for text in streamer:
            yield text

        thread.join()

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a complete response (non-streaming).

        Args:
            messages: Chat messages in OpenAI format.

        Returns:
            The complete generated response text.
        """
        chunks = list(self.generate_stream(messages))
        return "".join(chunks)

    @staticmethod
    def parse_thinking(response: str) -> tuple[str | None, str]:
        """Parse thinking/reasoning tags from the response.

        Returns:
            Tuple of (thinking_content, final_answer).
        """
        think_pattern = r"<think>(.*?)</think>"
        match = re.search(think_pattern, response, re.DOTALL)

        if match:
            thinking = match.group(1).strip()
            answer = re.sub(think_pattern, "", response, flags=re.DOTALL).strip()
            return thinking, answer

        return None, response

    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        if not self.is_loaded:
            return {"status": "not loaded"}

        num_params = sum(p.numel() for p in self.model.parameters())
        return {
            "name": self.settings.model_name,
            "parameters": f"{num_params / 1e9:.1f}B",
            "device": self._device,
            "dtype": str(next(self.model.parameters()).dtype).replace("torch.", ""),
            "max_tokens": self.settings.max_new_tokens,
        }
