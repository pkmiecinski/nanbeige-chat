"""Main entry point for Nanbeige Chat application."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn


console = Console()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="nanbeige",
        description="Nanbeige4.1-3B Terminal Chat",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the model from HuggingFace before starting",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Custom path to the model directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to run inference on",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum new tokens to generate (default: 8192)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model precision (default: auto)",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Custom system prompt",
    )
    return parser.parse_args()


def show_banner() -> None:
    """Display the startup banner."""
    banner = (
        "[bold bright_magenta]"
        "  ╔══════════════════════════════════════╗\n"
        "  ║                                      ║\n"
        "  ║    🔮  Nanbeige4.1-3B  Chat          ║\n"
        "  ║                                      ║\n"
        "  ╚══════════════════════════════════════╝"
        "[/]"
    )
    console.print(banner)
    console.print()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    show_banner()

    # ── Configure settings ──────────────────────────────────────────────
    from app.config import get_settings

    settings = get_settings()

    if args.model_path:
        from pathlib import Path
        settings.model_path = Path(args.model_path)

    settings.device = args.device
    settings.temperature = args.temperature
    settings.max_new_tokens = args.max_tokens
    settings.torch_dtype = args.dtype

    if args.system_prompt:
        settings.system_prompt = args.system_prompt

    # ── Download model if requested ─────────────────────────────────────
    if args.download:
        from app.download import download_model
        download_model()
        console.print()

    # ── Load model ──────────────────────────────────────────────────────
    from app.model import ModelManager

    model_manager = ModelManager(settings)

    with Progress(
        SpinnerColumn(style="bright_magenta"),
        TextColumn("[bold]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Initializing...", total=None)

        def update_status(msg: str) -> None:
            progress.update(task, description=msg)

        try:
            model_manager.load(progress_callback=update_status)
        except Exception as e:
            console.print(f"\n[bold red]✗  Failed to load model:[/] {e}")
            console.print(
                "\n[dim]Tip: Run with --download to fetch the model first:[/]"
            )
            console.print("[dim]  nanbeige --download[/]")
            console.print(
                "[dim]  or: python -m app.main --download[/]"
            )
            sys.exit(1)

    # Show model info
    info = model_manager.get_model_info()
    console.print(
        f"  [dim]Model:[/]   [bold]{info['name']}[/] ({info['parameters']})"
    )
    console.print(
        f"  [dim]Device:[/]  [bold]{info['device'].upper()}[/] ({info['dtype']})"
    )
    console.print(
        f"  [dim]Tokens:[/]  [bold]{info['max_tokens']}[/] max"
    )
    console.print()
    console.print("  [dim]Starting chat interface...[/]")

    # ── Launch TUI ──────────────────────────────────────────────────────
    from app.ui import NanbeigeChat

    app = NanbeigeChat(settings=settings, model_manager=model_manager)
    app.run()


if __name__ == "__main__":
    main()
