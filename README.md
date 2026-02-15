# 🔮 Nanbeige Chat

A terminal-based chat application powered by **Nanbeige4.1-3B** — a compact 3B-parameter reasoning model with strong capabilities in code, math, and agentic tasks.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

## Features

- **Streaming generation** — tokens appear in real-time as the model thinks
- **OpenCode-inspired TUI** — clean terminal interface built with Textual
- **Thinking/reasoning display** — see the model's chain-of-thought
- **Conversation management** — save/load chat sessions
- **Configurable** — temperature, top-p, max tokens, system prompts
- **Multi-device** — auto-detects CUDA, MPS (Apple Silicon), or CPU

## Quick Start

### 1. Install

```bash
cd nanbeige
pip install -e .
```

### 2. Download the Model

```bash
python -m app.download
# or
nanbeige --download
```

### 3. Run

```bash
python -m app.main
# or
nanbeige
```

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Enter` | Send message |
| `Shift+Enter` | New line in input |
| `Ctrl+N` | New chat |
| `Ctrl+S` | Save chat |
| `Ctrl+T` | Toggle thinking display |
| `Ctrl+Q` | Quit |

## Configuration

Settings can be configured via CLI flags or environment variables:

```bash
# CLI flags
nanbeige --device mps --temperature 0.7 --max-tokens 4096

# Environment variables
export NANBEIGE_DEVICE=mps
export NANBEIGE_TEMPERATURE=0.7
export NANBEIGE_MAX_NEW_TOKENS=4096
nanbeige
```

### All Options

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--device` | `NANBEIGE_DEVICE` | `auto` | Device (auto/cpu/cuda/mps) |
| `--temperature` | `NANBEIGE_TEMPERATURE` | `0.6` | Sampling temperature |
| `--max-tokens` | `NANBEIGE_MAX_NEW_TOKENS` | `8192` | Max generation tokens |
| `--dtype` | `NANBEIGE_TORCH_DTYPE` | `auto` | Model precision |
| `--model-path` | `NANBEIGE_MODEL_PATH` | `~/.cache/nanbeige/...` | Model directory |
| `--system-prompt` | `NANBEIGE_SYSTEM_PROMPT` | *(built-in)* | System prompt |

## Requirements

- Python 3.10+
- ~8GB disk space for model weights
- GPU with ≥6GB VRAM recommended (runs on CPU too, but slower)

## Model Info

**Nanbeige4.1-3B** by [Nanbeige LLM Lab](https://huggingface.co/Nanbeige):

- Built on LLaMA architecture, 3B parameters
- Strong reasoning: AIME 2026 I score of 81.46
- Preference alignment surpassing much larger models
- Native deep-search and agentic capabilities (500+ tool rounds)
- Apache 2.0 license
