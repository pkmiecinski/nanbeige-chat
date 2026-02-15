"""Model download utility for Nanbeige4.1-3B."""

from __future__ import annotations

import sys

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from app.config import get_settings


console = Console()


def download_model() -> None:
    """Download the Nanbeige4.1-3B model from HuggingFace."""
    settings = get_settings()

    console.print()
    console.print("[bold cyan]╭─────────────────────────────────────────╮[/]")
    console.print("[bold cyan]│[/]   [bold white]Nanbeige4.1-3B Model Downloader[/]       [bold cyan]│[/]")
    console.print("[bold cyan]╰─────────────────────────────────────────╯[/]")
    console.print()
    console.print(f"  [dim]Model:[/]  [bold]{settings.model_name}[/]")
    console.print(f"  [dim]Path:[/]   [bold]{settings.model_path}[/]")
    console.print()

    if settings.model_path.exists():
        console.print("[yellow]⚠  Model directory already exists.[/]")
        response = console.input("[dim]Re-download? (y/N): [/]")
        if response.lower() != "y":
            console.print("[green]✓  Using existing model.[/]")
            return

    try:
        from huggingface_hub import snapshot_download

        console.print("[cyan]⟳  Downloading model from HuggingFace...[/]")
        console.print("[dim]   This may take a while (~8GB)...[/]")
        console.print()

        snapshot_download(
            repo_id=settings.model_name,
            local_dir=str(settings.model_path),
            local_dir_use_symlinks=False,
        )

        console.print()
        console.print("[bold green]✓  Model downloaded successfully![/]")
        console.print(f"  [dim]Location:[/] {settings.model_path}")

    except Exception as e:
        console.print(f"\n[bold red]✗  Download failed:[/] {e}")
        sys.exit(1)


def main() -> None:
    """Entry point for model download."""
    download_model()


if __name__ == "__main__":
    main()
